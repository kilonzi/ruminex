use std::collections::BTreeMap;

use regex::Regex;
use serde_json::Value;

use crate::error::{Result, RuminexError};
use crate::types::{SchemaDefinition, SchemaFieldSpec};

/// Computes deterministic `blake3` hash over a schema's fields & version.
pub fn compute_schema_hash(name: &str, version: &str, fields: &[SchemaFieldSpec]) -> Result<String> {
    let canonical = serde_json::json!({
        "name": name,
        "version": version,
        "fields": fields,
    });
    let bytes = serde_json::to_vec(&canonical)?;
    Ok(blake3::hash(&bytes).to_hex().to_string())
}

/// Validates schema field specs (e.g., regex compilation) at registration time.
pub fn validate_schema_fields(fields: &[SchemaFieldSpec]) -> Result<()> {
    if fields.is_empty() {
        return Err(RuminexError::InvalidInput(
            "schema must define at least one field".to_string(),
        ));
    }
    for f in fields {
        if f.name.trim().is_empty() {
            return Err(RuminexError::InvalidInput(
                "schema field name cannot be empty".to_string(),
            ));
        }
        if let Some(ref pat) = f.regex {
            Regex::new(pat).map_err(|e| {
                RuminexError::InvalidInput(format!(
                    "invalid regex for field '{}': {e}",
                    f.name
                ))
            })?;
        }
    }
    Ok(())
}

/// Applies late-binding schema projection & validation over an immutable span's text.
pub fn project_span_text(
    text: &str,
    schema: &SchemaDefinition,
) -> (BTreeMap<String, Value>, bool, Vec<String>) {
    let parsed_json: Option<Value> = serde_json::from_str(text.trim()).ok();
    let mut fields = BTreeMap::new();
    let mut errors = Vec::new();

    for spec in &schema.fields {
        let extracted = extract_field(text, parsed_json.as_ref(), spec);
        let value = match extracted {
            Some(v) => Some(v),
            None => spec.default.clone(),
        };

        match value {
            None => {
                if spec.required {
                    errors.push(format!("missing required field '{}'", spec.name));
                } else {
                    fields.insert(spec.name.clone(), Value::Null);
                }
            }
            Some(raw_val) => match coerce_and_validate(raw_val, &spec.field_type) {
                Ok(v) => {
                    fields.insert(spec.name.clone(), v);
                }
                Err(msg) => {
                    errors.push(format!("field '{}': {msg}", spec.name));
                }
            },
        }
    }

    let valid = errors.is_empty();
    (fields, valid, errors)
}

fn extract_field(text: &str, parsed_json: Option<&Value>, spec: &SchemaFieldSpec) -> Option<Value> {
    // 1. Explicit JSON path
    if let (Some(json), Some(ref jp)) = (parsed_json, &spec.json_path) {
        if let Some(v) = lookup_json_path(json, jp) {
            return Some(v.clone());
        }
    }

    // 2. Explicit regex (prefers capture group 1 if present, otherwise full match)
    if let Some(ref pat) = spec.regex {
        if let Ok(re) = Regex::new(pat) {
            if let Some(caps) = re.captures(text) {
                let m = caps.get(1).or_else(|| caps.get(0));
                if let Some(mat) = m {
                    return Some(Value::String(mat.as_str().trim().to_string()));
                }
            }
        }
    }

    // 3. Markdown section heading extraction
    if let Some(ref heading) = spec.section_heading {
        if let Some(sec) = extract_markdown_section(text, heading) {
            return Some(Value::String(sec));
        }
    }

    // 4. Key prefix extraction (e.g. "Severity:" or "severity=")
    if let Some(ref prefix) = spec.key_prefix {
        if let Some(val) = extract_key_prefix(text, prefix) {
            return Some(Value::String(val));
        }
    }

    // 5. Fallback: direct JSON key match or `field_name: value` / `field_name=value` line match
    if let Some(json) = parsed_json {
        if let Some(v) = lookup_json_path(json, &spec.name) {
            return Some(v.clone());
        }
    }

    if let Some(val) = extract_key_prefix(text, &format!("{}:", spec.name))
        .or_else(|| extract_key_prefix(text, &format!("{}=", spec.name)))
    {
        return Some(Value::String(val));
    }

    None
}

fn lookup_json_path<'a>(root: &'a Value, path: &str) -> Option<&'a Value> {
    let trimmed = path.trim_start_matches("$.").trim_start_matches('$');
    let mut cur = root;
    for part in trimmed.split('.').filter(|p| !p.is_empty()) {
        match cur {
            Value::Object(map) => {
                cur = map.get(part)?;
            }
            Value::Array(arr) => {
                let idx: usize = part.parse().ok()?;
                cur = arr.get(idx)?;
            }
            _ => return None,
        }
    }
    Some(cur)
}

fn extract_key_prefix(text: &str, prefix: &str) -> Option<String> {
    let prefix_lc = prefix.to_ascii_lowercase();
    for line in text.lines() {
        let trimmed = line.trim().trim_start_matches(['-', '*', ' ']);
        let trimmed_lc = trimmed.to_ascii_lowercase();
        if let Some(rest_idx) = trimmed_lc.strip_prefix(&prefix_lc).map(|r| trimmed.len() - r.len()) {
            let val = trimmed[rest_idx..].trim().trim_matches(['"', '\'', '`']);
            if !val.is_empty() {
                return Some(val.to_string());
            }
        }
    }
    None
}

fn extract_markdown_section(text: &str, target_heading: &str) -> Option<String> {
    let target_lc = target_heading.trim().to_ascii_lowercase();
    let mut capturing = false;
    let mut captured = Vec::new();

    for line in text.lines() {
        let trimmed = line.trim();
        let hashes = trimmed.bytes().take_while(|&b| b == b'#').count();
        if (1..=6).contains(&hashes) && trimmed.as_bytes().get(hashes) == Some(&b' ') {
            let heading_text = trimmed[hashes + 1..].trim().to_ascii_lowercase();
            if capturing {
                break;
            }
            if heading_text == target_lc || heading_text.contains(&target_lc) {
                capturing = true;
                continue;
            }
        } else if capturing {
            captured.push(line);
        }
    }

    let joined = captured.join("\n").trim().to_string();
    if joined.is_empty() {
        None
    } else {
        Some(joined)
    }
}

fn coerce_and_validate(val: Value, expected_type: &str) -> std::result::Result<Value, String> {
    match expected_type.to_ascii_lowercase().as_str() {
        "string" | "str" => match val {
            Value::String(s) => Ok(Value::String(s)),
            other => Ok(Value::String(other.to_string())),
        },
        "integer" | "int" => match val {
            Value::Number(n) if n.is_i64() => Ok(Value::Number(n)),
            Value::String(s) => s
                .trim()
                .parse::<i64>()
                .map(|i| Value::Number(i.into()))
                .map_err(|_| format!("expected integer, got '{s}'")),
            other => Err(format!("expected integer, got {other}")),
        },
        "number" | "float" => match val {
            Value::Number(n) => Ok(Value::Number(n)),
            Value::String(s) => s
                .trim()
                .parse::<f64>()
                .ok()
                .and_then(serde_json::Number::from_f64)
                .map(Value::Number)
                .ok_or_else(|| format!("expected number, got '{s}'")),
            other => Err(format!("expected number, got {other}")),
        },
        "boolean" | "bool" => match val {
            Value::Bool(b) => Ok(Value::Bool(b)),
            Value::String(s) => match s.trim().to_ascii_lowercase().as_str() {
                "true" | "yes" | "1" => Ok(Value::Bool(true)),
                "false" | "no" | "0" => Ok(Value::Bool(false)),
                _ => Err(format!("expected boolean, got '{s}'")),
            },
            other => Err(format!("expected boolean, got {other}")),
        },
        "array" => match val {
            Value::Array(a) => Ok(Value::Array(a)),
            Value::String(s) => {
                if let Ok(Value::Array(a)) = serde_json::from_str::<Value>(&s) {
                    Ok(Value::Array(a))
                } else {
                    let parts: Vec<Value> = s
                        .split(',')
                        .map(|p| Value::String(p.trim().to_string()))
                        .filter(|v| v.as_str().map(|x| !x.is_empty()).unwrap_or(false))
                        .collect();
                    Ok(Value::Array(parts))
                }
            }
            other => Err(format!("expected array, got {other}")),
        },
        "object" => match val {
            Value::Object(o) => Ok(Value::Object(o)),
            Value::String(s) => match serde_json::from_str::<Value>(&s) {
                Ok(Value::Object(o)) => Ok(Value::Object(o)),
                _ => Err(format!("expected object, got '{s}'")),
            },
            other => Err(format!("expected object, got {other}")),
        },
        _ => Ok(val),
    }
}

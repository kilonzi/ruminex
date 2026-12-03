use std::collections::{BTreeMap, HashMap, HashSet};

use regex::Regex;
use serde::Deserialize;

use crate::embedder::{l2_normalize, tokenize, Embedder};
use crate::error::{Result, RuminexError};
use crate::types::{
    AtomicStatementCandidate, ExtractedKnowledge, ExtractorConfig, Metadata, RoutingCluster,
    SpanHitStat, SpanRecord,
};

/// Computes a deterministic canonical hash for an atomic statement so identical claims across
/// multiple Core chunks deduplicate and reinforce instead of duplicating in Derived memory.
pub fn canonical_statement_hash(statement: &str) -> String {
    let norm: String = tokenize(statement).join(" ");
    format!("st_{}", &blake3::hash(norm.as_bytes()).to_hex()[..20])
}

/// Pluggable synthesizer for background rumination consolidation.
/// Default is deterministic offline extractive synthesis; custom LLM hooks can implement this trait.
pub trait Synthesizer: Send + Sync {
    fn name(&self) -> &str;
    fn synthesize(&self, queries: &[String], span_texts: &[String]) -> Result<String>;
}

/// Pluggable structured knowledge extractor used during Distill passes to turn high-value Core hits
/// into first-class Atomic Statements with titles, kinds, entities, and Core chunk indices.
pub trait KnowledgeExtractor: Send + Sync {
    fn name(&self) -> &str;
    fn extract(
        &self,
        queries: &[String],
        span_texts: &[String],
        keys: &[String],
    ) -> Result<ExtractedKnowledge>;
    fn extract_statements(
        &self,
        queries: &[String],
        span_texts: &[String],
        keys: &[String],
        existing_statements: &[(String, String, String)],
    ) -> Result<Vec<AtomicStatementCandidate>>;
}

#[derive(Debug, Default)]
pub struct LocalKnowledgeExtractor;

impl LocalKnowledgeExtractor {
    pub fn extract_local(
        queries: &[String],
        span_texts: &[String],
        keys: &[String],
    ) -> ExtractedKnowledge {
        let query_tokens: HashSet<String> = queries
            .iter()
            .flat_map(|q| tokenize(q))
            .filter(|t| t.len() >= 3 && !is_stop_word(t))
            .collect();

        // 1. Extract clean title from Markdown headings or filename/query fallback
        let mut title = String::new();
        for text in span_texts {
            for line in text.lines() {
                let trimmed = line.trim();
                if let Some(rest) = trimmed.strip_prefix('#') {
                    let clean = rest.trim_start_matches('#').trim();
                    if clean.len() >= 3 && clean.len() <= 96 {
                        title = clean.to_string();
                        break;
                    }
                }
            }
            if !title.is_empty() {
                break;
            }
        }
        if title.is_empty() {
            if let Some(k) = keys.first() {
                let base = k.rsplit('/').next().unwrap_or(k);
                let stem = base.split('.').next().unwrap_or(base);
                title = stem
                    .replace(['-', '_'], " ")
                    .split_whitespace()
                    .map(|w| {
                        let mut c = w.chars();
                        match c.next() {
                            Some(first) => first.to_uppercase().collect::<String>() + c.as_str(),
                            None => String::new(),
                        }
                    })
                    .collect::<Vec<_>>()
                    .join(" ");
            } else {
                title = "Distilled Knowledge".to_string();
            }
        }

        // 2. Collect candidate sentences / key-value facts (excluding bare markdown headers)
        let mut candidates: Vec<(f32, usize, String)> = Vec::new();
        let mut seen_norm: HashSet<String> = HashSet::new();
        let mut ord = 0usize;

        for text in span_texts {
            for raw_line in text.lines() {
                let line = raw_line.trim();
                if line.is_empty() || line.starts_with('#') {
                    continue;
                }
                let cleaned_line = line
                    .trim_start_matches(|c: char| matches!(c, '-' | '*' | '•'))
                    .trim();
                if cleaned_line.len() < 12 {
                    continue;
                }
                // Split multi-sentence paragraphs while preserving key: value lines intact
                let pieces: Vec<String> = if cleaned_line.contains(':') && cleaned_line.len() <= 110
                {
                    vec![cleaned_line.to_string()]
                } else {
                    split_sentences(cleaned_line)
                };

                for piece in pieces {
                    let p = piece.trim();
                    if p.len() < 14 {
                        continue;
                    }
                    let norm = p.to_ascii_lowercase();
                    if !seen_norm.insert(norm) {
                        continue;
                    }
                    let toks = tokenize(p);
                    let overlap = toks
                        .iter()
                        .filter(|t| query_tokens.contains(t.as_str()))
                        .count() as f32;
                    let has_metric = p.chars().any(|c| c.is_ascii_digit());
                    let has_kv = p.contains(':') && p.len() < 90;
                    let len_bonus = if (35..=200).contains(&p.len()) {
                        0.4
                    } else {
                        0.0
                    };
                    let score = overlap * 1.6
                        + if has_metric { 0.45 } else { 0.0 }
                        + if has_kv { 0.35 } else { 0.0 }
                        + len_bonus
                        - (ord as f32) * 0.02;
                    candidates.push((score, ord, p.to_string()));
                    ord += 1;
                }
            }
        }

        candidates.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

        let facts: Vec<String> = candidates
            .iter()
            .take(4)
            .map(|(_, _, s)| truncate_clean(s, 220))
            .collect();

        // 3. Build a crisp, readable 1-2 sentence summary (zero ugly [Consolidated:] prefixes!)
        let mut summary = if !facts.is_empty() {
            facts.iter().take(2).cloned().collect::<Vec<_>>().join(" ")
        } else {
            span_texts
                .iter()
                .map(|t| t.trim())
                .filter(|t| !t.is_empty())
                .take(2)
                .collect::<Vec<_>>()
                .join(" ")
        };
        summary = truncate_clean(&summary, 360);

        // 4. Extract structured entities (ticket IDs, hyphenated services, technical terms, KV targets)
        let entities = extract_entities(span_texts);

        ExtractedKnowledge {
            title,
            summary,
            facts,
            entities,
            extractor: "local-knowledge-v1".to_string(),
        }
    }

    /// Extracts 1–3 crisp, self-contained Atomic Statements from a hot cluster of Core chunks,
    /// binding each statement to the exact Core chunk index(es) that ground it.
    pub fn extract_statements_local(
        queries: &[String],
        span_texts: &[String],
        keys: &[String],
    ) -> Vec<AtomicStatementCandidate> {
        let query_tokens: HashSet<String> = queries
            .iter()
            .flat_map(|q| tokenize(q))
            .filter(|t| t.len() >= 3 && !is_stop_word(t))
            .collect();

        // Scored candidates: (score, ord, span_idx, heading, statement)
        let mut raw_cands: Vec<(f32, usize, usize, String, String)> = Vec::new();
        let mut seen_hashes: HashSet<String> = HashSet::new();
        let mut ord = 0usize;

        for (span_idx, text) in span_texts.iter().enumerate() {
            let mut heading = String::new();
            let mut kv_pairs: Vec<(String, String)> = Vec::new();
            let mut prose_lines: Vec<String> = Vec::new();

            for raw_line in text.lines() {
                let line = raw_line.trim();
                if line.is_empty() {
                    continue;
                }
                if let Some(rest) = line.strip_prefix('#') {
                    let clean = rest.trim_start_matches('#').trim();
                    if heading.is_empty() && clean.len() >= 3 && clean.len() <= 80 {
                        heading = clean.to_string();
                    }
                    continue;
                }
                let cleaned = line
                    .trim_start_matches(|c: char| matches!(c, '-' | '*' | '•'))
                    .trim();
                if cleaned.is_empty() {
                    continue;
                }
                if let Some((k, v)) = cleaned.split_once(':') {
                    let kt = k.trim();
                    let vt = v.trim();
                    if !kt.is_empty()
                        && !kt.contains(' ')
                        && kt.len() <= 24
                        && !vt.is_empty()
                        && vt.len() <= 64
                        && !kt.starts_with("http")
                    {
                        kv_pairs.push((kt.to_string(), vt.to_string()));
                        continue;
                    }
                }
                prose_lines.push(cleaned.to_string());
            }

            // Coalesce key-value metadata block (e.g., Severity/Service/DurationMinutes) into 1 crisp statement
            if !kv_pairs.is_empty() {
                let prefix = if !heading.is_empty() {
                    format!("{heading}: ")
                } else {
                    String::new()
                };
                let joined = kv_pairs
                    .iter()
                    .map(|(k, v)| format!("{k} is {v}"))
                    .collect::<Vec<_>>()
                    .join(", ");
                let stmt = format!("{prefix}{joined}.");
                let h = canonical_statement_hash(&stmt);
                if seen_hashes.insert(h) {
                    let toks = tokenize(&stmt);
                    let ov = toks
                        .iter()
                        .filter(|t| query_tokens.contains(t.as_str()))
                        .count() as f32;
                    raw_cands.push((
                        ov * 1.6 + 1.1,
                        ord,
                        span_idx,
                        heading.clone(),
                        truncate_clean(&stmt, 260),
                    ));
                    ord += 1;
                }
            }

            // Extract self-contained atomic prose sentences
            let joined_prose = prose_lines.join(" ");
            for piece in split_sentences(&joined_prose) {
                let p = piece.trim();
                if p.len() < 20 {
                    continue;
                }
                let h = canonical_statement_hash(p);
                if !seen_hashes.insert(h) {
                    continue;
                }
                let toks = tokenize(p);
                let ov = toks
                    .iter()
                    .filter(|t| query_tokens.contains(t.as_str()))
                    .count() as f32;
                let has_metric = p.chars().any(|c| c.is_ascii_digit());
                let len_bonus = if (40..=220).contains(&p.len()) { 0.45 } else { 0.0 };
                let score = ov * 1.7 + if has_metric { 0.4 } else { 0.0 } + len_bonus
                    - (ord as f32) * 0.03;
                raw_cands.push((
                    score,
                    ord,
                    span_idx,
                    heading.clone(),
                    truncate_clean(p, 260),
                ));
                ord += 1;
            }
        }

        raw_cands.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

        // Pick up to 3 distinct atomic statements per cluster (avoiding near-duplicate wording)
        let mut chosen: Vec<AtomicStatementCandidate> = Vec::new();
        let mut used_titles: HashSet<String> = HashSet::new();

        for (_, _, span_idx, heading, stmt) in raw_cands {
            if chosen.len() >= 3 {
                break;
            }
            // Skip near-duplicates (>80% token overlap with an already chosen statement)
            let stmt_toks: HashSet<String> = tokenize(&stmt).into_iter().collect();
            let too_similar = chosen.iter().any(|c| {
                let ct: HashSet<String> = tokenize(&c.statement).into_iter().collect();
                let inter = stmt_toks.intersection(&ct).count();
                let denom = stmt_toks.len().min(ct.len()).max(1);
                (inter as f32 / denom as f32) >= 0.80
            });
            if too_similar {
                continue;
            }

            let key_str = keys.get(span_idx).map(|s| s.as_str()).unwrap_or("");
            let kind = infer_statement_kind(&stmt, &heading, key_str);
            let mut title = if !heading.is_empty() && used_titles.insert(heading.to_ascii_lowercase()) {
                heading
            } else {
                derive_short_title(&stmt, &heading, key_str)
            };
            if title.len() > 48 {
                title = truncate_clean(&title, 46);
            }

            let entities = extract_entities(&[stmt.clone()]);
            let topics = extract_topics(&stmt, key_str);

            chosen.push(AtomicStatementCandidate {
                title,
                statement: stmt,
                kind,
                entities,
                topics,
                source_indices: vec![span_idx],
                supersedes_ids: Vec::new(),
                relates_to_ids: Vec::new(),
                extractor: "local-knowledge-v1".to_string(),
            });
        }

        // Fallback if spans were tiny / non-standard text
        if chosen.is_empty() && !span_texts.is_empty() {
            let kb = Self::extract_local(queries, span_texts, keys);
            let key_str = keys.first().map(|s| s.as_str()).unwrap_or("");
            chosen.push(AtomicStatementCandidate {
                title: kb.title.clone(),
                statement: kb.summary,
                kind: infer_statement_kind(&kb.title, "", key_str),
                entities: kb.entities,
                topics: extract_topics(&kb.title, key_str),
                source_indices: (0..span_texts.len()).collect(),
                supersedes_ids: Vec::new(),
                relates_to_ids: Vec::new(),
                extractor: "local-knowledge-v1".to_string(),
            });
        }

        chosen
    }
}

impl KnowledgeExtractor for LocalKnowledgeExtractor {
    fn name(&self) -> &str {
        "local-knowledge-v1"
    }

    fn extract(
        &self,
        queries: &[String],
        span_texts: &[String],
        keys: &[String],
    ) -> Result<ExtractedKnowledge> {
        Ok(Self::extract_local(queries, span_texts, keys))
    }

    fn extract_statements(
        &self,
        queries: &[String],
        span_texts: &[String],
        keys: &[String],
        _existing_statements: &[(String, String, String)],
    ) -> Result<Vec<AtomicStatementCandidate>> {
        Ok(Self::extract_statements_local(queries, span_texts, keys))
    }
}

/// Multi-provider AI Knowledge Extractor supporting Ollama, OpenAI, Anthropic (Claude),
/// Google Gemini, and any OpenAI-compatible HTTP endpoint (vLLM, OpenRouter, Groq, LM Studio).
#[derive(Debug, Clone)]
pub struct HttpLlmKnowledgeExtractor {
    provider: String, // "ollama" | "openai" | "anthropic" | "gemini" | "openai_compatible"
    endpoint: String,
    model: String,
    api_key: Option<String>,
    display_name: String,
}

#[derive(Deserialize)]
struct ChatCompletionResp {
    choices: Vec<ChatChoice>,
}

#[derive(Deserialize)]
struct ChatChoice {
    message: ChatMessage,
}

#[derive(Deserialize)]
struct ChatMessage {
    content: Option<String>,
}

#[derive(Deserialize)]
struct AnthropicMessagesResp {
    #[serde(default)]
    content: Vec<AnthropicContentBlock>,
}

#[derive(Deserialize)]
struct AnthropicContentBlock {
    #[serde(default)]
    text: Option<String>,
}

#[derive(Deserialize)]
struct LlmKnowledgeJson {
    title: Option<String>,
    summary: Option<String>,
    #[serde(default)]
    facts: Vec<String>,
    #[serde(default)]
    entities: Vec<String>,
}

impl HttpLlmKnowledgeExtractor {
    pub fn from_config(cfg: &ExtractorConfig) -> Result<Self> {
        let provider = cfg.normalized_provider().to_string();
        if provider == "local" {
            return Err(RuminexError::InvalidInput(
                "cannot build HTTP LLM extractor for local provider".to_string(),
            ));
        }
        let raw_base = cfg
            .resolved_base_url()
            .ok_or_else(|| {
                RuminexError::InvalidInput("LLM extractor base_url must not be empty".to_string())
            })?;
        let model = cfg
            .resolved_model()
            .ok_or_else(|| {
                RuminexError::InvalidInput("LLM extractor model must not be empty".to_string())
            })?;

        let endpoint = if provider == "anthropic" {
            if raw_base.ends_with("/messages") {
                raw_base
            } else {
                format!("{raw_base}/messages")
            }
        } else if raw_base.ends_with("/chat/completions") {
            raw_base
        } else {
            format!("{raw_base}/chat/completions")
        };

        let display_name = if provider == "openai_compatible" {
            format!("llm:{model}")
        } else {
            format!("{provider}:{model}")
        };

        Ok(Self {
            provider,
            endpoint,
            display_name,
            model,
            api_key: cfg.api_key.clone(),
        })
    }

    fn invoke_json_prompt(&self, system_prompt: &str, user_prompt: &str) -> Result<String> {
        let max_chars: usize = std::env::var("RUMINEX_EXTRACTOR_MAX_INPUT_CHARS")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|&n| n >= 500)
            .unwrap_or(6000);
        let bounded_user = truncate_clean(user_prompt, max_chars);
        let timeout = std::time::Duration::from_secs(60);

        let mut last_err: Option<RuminexError> = None;
        for attempt in 0..3u32 {
            if attempt > 0 {
                std::thread::sleep(std::time::Duration::from_millis(250 * (1u64 << attempt)));
            }
            let res = if self.provider == "anthropic" {
                let mut req = ureq::post(&self.endpoint)
                    .set("Content-Type", "application/json")
                    .set("anthropic-version", "2023-06-01")
                    .timeout(timeout);
                if let Some(ref k) = self.api_key {
                    if !k.trim().is_empty() {
                        req = req.set("x-api-key", k.trim());
                    }
                }
                let payload = serde_json::json!({
                    "model": self.model,
                    "max_tokens": 1024,
                    "temperature": 0.1,
                    "system": system_prompt,
                    "messages": [
                        { "role": "user", "content": bounded_user }
                    ]
                });
                match req.send_json(payload) {
                    Ok(resp) => resp
                        .into_json::<AnthropicMessagesResp>()
                        .map(|parsed| {
                            parsed
                                .content
                                .into_iter()
                                .filter_map(|b| b.text)
                                .collect::<Vec<_>>()
                                .join("\n")
                                .trim()
                                .to_string()
                        })
                        .map_err(|e| RuminexError::Internal(format!("invalid Anthropic JSON: {e}"))),
                    Err(e) => Err(RuminexError::Internal(format!("Anthropic HTTP error: {e}"))),
                }
            } else {
                let mut req = ureq::post(&self.endpoint)
                    .set("Content-Type", "application/json")
                    .timeout(timeout);
                if let Some(ref k) = self.api_key {
                    if !k.trim().is_empty() {
                        req = req.set("Authorization", &format!("Bearer {}", k.trim()));
                    }
                }
                let payload = serde_json::json!({
                    "model": self.model,
                    "temperature": 0.1,
                    "response_format": { "type": "json_object" },
                    "messages": [
                        { "role": "system", "content": system_prompt },
                        { "role": "user", "content": bounded_user }
                    ]
                });
                match req.send_json(payload) {
                    Ok(resp) => resp
                        .into_json::<ChatCompletionResp>()
                        .map(|parsed| {
                            parsed
                                .choices
                                .first()
                                .and_then(|c| c.message.content.as_deref())
                                .unwrap_or("")
                                .trim()
                                .to_string()
                        })
                        .map_err(|e| {
                            RuminexError::Internal(format!("invalid LLM JSON envelope: {e}"))
                        }),
                    Err(e) => Err(RuminexError::Internal(format!("LLM HTTP error: {e}"))),
                }
            };

            match res {
                Ok(text) => return Ok(text),
                Err(err) => {
                    let msg = err.to_string();
                    let retryable = msg.contains("429")
                        || msg.contains("500")
                        || msg.contains("502")
                        || msg.contains("503")
                        || msg.contains("504")
                        || msg.contains("timed out");
                    last_err = Some(err);
                    if !retryable {
                        break;
                    }
                }
            }
        }
        Err(last_err.unwrap_or_else(|| RuminexError::Internal("LLM call failed".to_string())))
    }

    fn call_llm(
        &self,
        queries: &[String],
        span_texts: &[String],
        keys: &[String],
    ) -> Result<ExtractedKnowledge> {
        let source_block = span_texts
            .iter()
            .enumerate()
            .map(|(i, s)| {
                format!(
                    "--- Source {} ({}) ---\n{}",
                    i + 1,
                    keys.get(i).map(|x| x.as_str()).unwrap_or("core"),
                    truncate_clean(s, 800)
                )
            })
            .collect::<Vec<_>>()
            .join("\n\n");
        let query_block = queries.iter().take(4).cloned().collect::<Vec<_>>().join(" | ");

        let raw_content = self.invoke_json_prompt(
            "You distill immutable Core chunks into structured Derived agent memory. Respond ONLY with strict JSON: {\"title\": \"3-7 word crisp title\", \"summary\": \"1-2 concise grounded sentences\", \"facts\": [\"atomic fact 1\", \"atomic fact 2\"], \"entities\": [\"key entity 1\"]}. Never invent facts not in the sources.",
            &format!("Recent agent queries: {query_block}\n\nSources:\n{source_block}"),
        )?;

        let json_slice = extract_json_object(&raw_content).unwrap_or(&raw_content);
        let kb: LlmKnowledgeJson = serde_json::from_str(json_slice)
            .map_err(|e| RuminexError::Internal(format!("LLM JSON parse failed: {e}")))?;

        let local_fallback = LocalKnowledgeExtractor::extract_local(queries, span_texts, keys);
        let title = kb
            .title
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or(local_fallback.title);
        let summary = kb
            .summary
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or(local_fallback.summary);
        let facts: Vec<String> = kb
            .facts
            .into_iter()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .take(5)
            .collect();
        let entities: Vec<String> = kb
            .entities
            .into_iter()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .take(8)
            .collect();

        Ok(ExtractedKnowledge {
            title,
            summary: truncate_clean(&summary, 420),
            facts: if facts.is_empty() {
                local_fallback.facts
            } else {
                facts
            },
            entities: if entities.is_empty() {
                local_fallback.entities
            } else {
                entities
            },
            extractor: self.display_name.clone(),
        })
    }
}

fn value_to_string_vec(v: Option<&serde_json::Value>) -> Vec<String> {
    match v {
        Some(serde_json::Value::Array(arr)) => arr
            .iter()
            .filter_map(|item| match item {
                serde_json::Value::String(s) => {
                    let t = s.trim();
                    if t.is_empty() { None } else { Some(t.to_string()) }
                }
                serde_json::Value::Object(map) => map
                    .get("name")
                    .or_else(|| map.get("id"))
                    .or_else(|| map.get("value"))
                    .and_then(|x| x.as_str())
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty()),
                _ => None,
            })
            .collect(),
        Some(serde_json::Value::String(s)) => s
            .split(',')
            .map(|p| p.trim().to_string())
            .filter(|p| !p.is_empty())
            .collect(),
        _ => Vec::new(),
    }
}

fn value_to_usize(v: Option<&serde_json::Value>) -> Option<usize> {
    match v {
        Some(serde_json::Value::Number(n)) => n.as_u64().map(|u| u as usize),
        Some(serde_json::Value::String(s)) => s.trim().parse::<usize>().ok(),
        _ => None,
    }
}

fn parse_llm_statement_items(raw: &str) -> Result<Vec<serde_json::Value>> {
    let trimmed = raw.trim();
    let stripped = trimmed
        .strip_prefix("```json")
        .or_else(|| trimmed.strip_prefix("```"))
        .map(|s| s.trim_end_matches("```").trim())
        .unwrap_or(trimmed);

    let val: serde_json::Value = serde_json::from_str(stripped)
        .or_else(|_| {
            let slice = extract_json_object(stripped).unwrap_or(stripped);
            serde_json::from_str(slice)
        })
        .map_err(|e| RuminexError::Internal(format!("LLM statement JSON parse failed: {e}")))?;

    match val {
        serde_json::Value::Array(arr) => Ok(arr),
        serde_json::Value::Object(mut map) => {
            for key in ["statements", "atomic_statements", "items", "facts", "results"] {
                if let Some(serde_json::Value::Array(arr)) = map.remove(key) {
                    return Ok(arr);
                }
            }
            if map.contains_key("statement") || map.contains_key("text") || map.contains_key("claim") {
                return Ok(vec![serde_json::Value::Object(map)]);
            }
            Ok(Vec::new())
        }
        _ => Ok(Vec::new()),
    }
}

impl HttpLlmKnowledgeExtractor {
    fn call_llm_statements(
        &self,
        queries: &[String],
        span_texts: &[String],
        keys: &[String],
        existing_statements: &[(String, String, String)],
    ) -> Result<Vec<AtomicStatementCandidate>> {
        let source_block = span_texts
            .iter()
            .enumerate()
            .map(|(i, s)| {
                format!(
                    "--- Source [{}] ({}) ---\n{}",
                    i,
                    keys.get(i).map(|x| x.as_str()).unwrap_or("core"),
                    truncate_clean(s, 900)
                )
            })
            .collect::<Vec<_>>()
            .join("\n\n");
        let query_block = queries.iter().take(4).cloned().collect::<Vec<_>>().join(" | ");
        let existing_block = if existing_statements.is_empty() {
            "None".to_string()
        } else {
            existing_statements
                .iter()
                .take(12)
                .map(|(id, title, txt)| format!("- {id} ({title}): {}", truncate_clean(txt, 140)))
                .collect::<Vec<_>>()
                .join("\n")
        };

        let system_prompt = "You are a memory distillation engine for an AI agent. Extract 1 to 3 crisp, self-contained Atomic Knowledge Statements from the provided Core chunks. Rewrite each statement into clear, standalone canonical prose while strictly preserving exact numbers, thresholds, dates, names, and conditions from the source. Never invent facts. Give each statement a short 2 to 5 word noun-phrase title (NOT the full sentence). Pick the most accurate kind: policy (rules/billing/refunds/SLAs), incident (INC-xxx outages/root causes/mitigations), procedure (runbooks/escalation steps), architecture (system/storage/server design), or fact. ONLY include an existing statement ID in supersedes_ids if the new statement directly contradicts or updates a number, rule, or fact in that existing statement (never supersede a statement that says the same thing). List meaningfully related existing IDs in relates_to_ids. Respond ONLY with strict JSON: {\"statements\": [{\"title\": \"2-5 word noun title\", \"statement\": \"One standalone factual sentence.\", \"kind\": \"fact|policy|procedure|incident|architecture\", \"entities\": [\"entity\"], \"topics\": [\"topic\"], \"source_index\": 0, \"supersedes_ids\": [], \"relates_to_ids\": []}]}";

        let user_prompt = format!(
            "Recent agent queries: {query_block}\n\nExisting Derived statements:\n{existing_block}\n\nCore chunks to distill:\n{source_block}"
        );

        let raw_content = self.invoke_json_prompt(system_prompt, &user_prompt)?;
        let items = parse_llm_statement_items(&raw_content)?;

        let valid_existing: HashSet<&str> =
            existing_statements.iter().map(|(id, _, _)| id.as_str()).collect();

        let mut out = Vec::new();
        for item in items.into_iter().take(4) {
            let Some(obj) = item.as_object() else {
                continue;
            };
            let Some(stmt) = obj
                .get("statement")
                .or_else(|| obj.get("text"))
                .or_else(|| obj.get("claim"))
                .and_then(|v| v.as_str())
                .map(|s| s.trim().to_string())
                .filter(|s| s.len() >= 12)
            else {
                continue;
            };
            let idx = value_to_usize(obj.get("source_index"))
                .filter(|&i| i < span_texts.len())
                .unwrap_or(0);
            let key_str = keys.get(idx).map(|s| s.as_str()).unwrap_or("");
            let llm_kind = obj
                .get("kind")
                .and_then(|v| v.as_str())
                .map(|k| k.trim().to_ascii_lowercase())
                .filter(|k| {
                    matches!(
                        k.as_str(),
                        "fact" | "policy" | "procedure" | "incident" | "architecture"
                    )
                });
            let kind = match llm_kind.as_deref() {
                Some("fact") | None => infer_statement_kind(&stmt, "", key_str),
                Some(k) => k.to_string(),
            };
            let raw_title = obj
                .get("title")
                .and_then(|v| v.as_str())
                .map(|t| t.trim().to_string())
                .filter(|t| !t.is_empty() && t.len() <= 44 && t.split_whitespace().count() <= 6);
            let title = raw_title.unwrap_or_else(|| derive_short_title(&stmt, "", key_str));

            let raw_entities = value_to_string_vec(obj.get("entities"));
            let entities: Vec<String> = if raw_entities.is_empty() {
                extract_entities(&[stmt.clone()])
            } else {
                raw_entities.into_iter().take(8).collect()
            };
            let raw_topics = value_to_string_vec(obj.get("topics"));
            let topics: Vec<String> = if raw_topics.is_empty() {
                extract_topics(&stmt, key_str)
            } else {
                raw_topics.into_iter().take(6).collect()
            };
            let supersedes_ids: Vec<String> = value_to_string_vec(obj.get("supersedes_ids"))
                .into_iter()
                .filter(|id| valid_existing.contains(id.as_str()))
                .collect();
            let relates_to_ids: Vec<String> = value_to_string_vec(obj.get("relates_to_ids"))
                .into_iter()
                .filter(|id| valid_existing.contains(id.as_str()))
                .collect();

            out.push(AtomicStatementCandidate {
                title: truncate_clean(&title, 48),
                statement: truncate_clean(&stmt, 320),
                kind,
                entities,
                topics,
                source_indices: vec![idx],
                supersedes_ids,
                relates_to_ids,
                extractor: self.display_name.clone(),
            });
        }
        if out.is_empty() {
            return Err(RuminexError::Internal(
                "LLM returned 0 statements".to_string(),
            ));
        }
        Ok(out)
    }
}

impl KnowledgeExtractor for HttpLlmKnowledgeExtractor {
    fn name(&self) -> &str {
        &self.display_name
    }

    fn extract(
        &self,
        queries: &[String],
        span_texts: &[String],
        keys: &[String],
    ) -> Result<ExtractedKnowledge> {
        match self.call_llm(queries, span_texts, keys) {
            Ok(kb) => Ok(kb),
            Err(err) => {
                eprintln!("ruminex extractor '{}' fallback to local: {err}", self.display_name);
                let mut fb = LocalKnowledgeExtractor::extract_local(queries, span_texts, keys);
                fb.extractor = format!("{} (local fallback)", self.display_name);
                Ok(fb)
            }
        }
    }

    fn extract_statements(
        &self,
        queries: &[String],
        span_texts: &[String],
        keys: &[String],
        existing_statements: &[(String, String, String)],
    ) -> Result<Vec<AtomicStatementCandidate>> {
        match self.call_llm_statements(queries, span_texts, keys, existing_statements) {
            Ok(stmts) => Ok(stmts),
            Err(err) => {
                eprintln!(
                    "ruminex statement extractor '{}' fallback to local: {err}",
                    self.display_name
                );
                let mut fb =
                    LocalKnowledgeExtractor::extract_statements_local(queries, span_texts, keys);
                for s in &mut fb {
                    s.extractor = format!("{} (local fallback)", self.display_name);
                }
                Ok(fb)
            }
        }
    }
}

fn infer_statement_kind(statement: &str, heading: &str, key: &str) -> String {
    let lc = format!("{statement} {heading} {key}").to_ascii_lowercase();
    if lc.contains("incident")
        || lc.contains("inc-")
        || lc.contains("outage")
        || lc.contains("root cause")
        || lc.contains("mitigation")
        || lc.contains("severity")
    {
        "incident".to_string()
    } else if lc.contains("policy")
        || lc.contains("refund")
        || lc.contains("billing")
        || lc.contains("compliance")
        || lc.contains("sla")
    {
        "policy".to_string()
    } else if lc.contains("runbook")
        || lc.contains("escalat")
        || lc.contains("should ")
        || lc.contains("when ")
        || lc.contains("audit")
    {
        "procedure".to_string()
    } else if lc.contains("architecture")
        || lc.contains("blake3")
        || lc.contains("redb")
        || lc.contains("writer actor")
        || lc.contains("pack segment")
        || lc.contains("tantivy")
        || lc.contains("sigkill")
    {
        "architecture".to_string()
    } else {
        "fact".to_string()
    }
}

fn derive_short_title(statement: &str, heading: &str, key: &str) -> String {
    let words: Vec<&str> = statement
        .split_whitespace()
        .map(|w| w.trim_matches(|c: char| !c.is_alphanumeric() && c != '-' && c != '/'))
        .filter(|w| w.len() >= 3 && !is_stop_word(&w.to_ascii_lowercase()))
        .take(4)
        .collect();
    if words.len() >= 2 {
        return words.join(" ");
    }
    if !heading.is_empty() {
        return heading.to_string();
    }
    key.rsplit('/').next().unwrap_or("Statement").to_string()
}

fn extract_topics(statement: &str, key: &str) -> Vec<String> {
    let mut topics = Vec::new();
    let mut seen = HashSet::new();
    if let Some((dir, _)) = key.split_once('/') {
        let d = dir.trim().to_ascii_lowercase();
        if !d.is_empty() && seen.insert(d.clone()) {
            topics.push(d);
        }
    }
    for tok in tokenize(statement) {
        if tok.len() >= 4 && !is_stop_word(&tok) && seen.insert(tok.clone()) {
            topics.push(tok);
            if topics.len() >= 5 {
                break;
            }
        }
    }
    topics
}

pub fn build_knowledge_extractor(cfg: &ExtractorConfig) -> Result<Box<dyn KnowledgeExtractor>> {
    if cfg.normalized_provider() == "local" {
        Ok(Box::new(LocalKnowledgeExtractor))
    } else {
        Ok(Box::new(HttpLlmKnowledgeExtractor::from_config(cfg)?))
    }
}

fn extract_json_object(raw: &str) -> Option<&str> {
    let start = raw.find('{')?;
    let end = raw.rfind('}')?;
    if end > start {
        Some(&raw[start..=end])
    } else {
        None
    }
}

fn split_sentences(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let chars: Vec<char> = text.chars().collect();
    for i in 0..chars.len() {
        let ch = chars[i];
        cur.push(ch);
        if matches!(ch, '.' | '!' | '?') {
            let next_is_space = chars.get(i + 1).map(|c| c.is_whitespace()).unwrap_or(true);
            if next_is_space && cur.trim().len() >= 14 {
                out.push(cur.trim().to_string());
                cur.clear();
            }
        }
    }
    if !cur.trim().is_empty() {
        out.push(cur.trim().to_string());
    }
    out
}

fn truncate_clean(s: &str, max_bytes: usize) -> String {
    let trimmed = s.trim();
    if trimmed.len() <= max_bytes {
        return trimmed.to_string();
    }
    let mut end = max_bytes;
    while end > 0 && !trimmed.is_char_boundary(end) {
        end -= 1;
    }
    let slice = trimmed[..end].trim_end();
    format!("{slice}…")
}

fn extract_entities(span_texts: &[String]) -> Vec<String> {
    let joined = span_texts.join("\n");
    let mut seen: HashSet<String> = HashSet::new();
    let mut entities: Vec<String> = Vec::new();
    let mut push_entity = |raw: &str| {
        let clean = raw.trim().trim_matches(|c: char| matches!(c, '.' | ',' | ';' | ':' | '(' | ')' | '`' | '"' | '\''));
        if clean.len() < 2 || clean.len() > 36 {
            return;
        }
        let lc = clean.to_ascii_lowercase();
        if is_stop_word(&lc) || matches!(lc.as_str(), "the" | "this" | "that" | "when" | "after" | "before" | "every" | "all" | "any" | "none" | "false" | "true") {
            return;
        }
        if seen.insert(lc) {
            entities.push(clean.to_string());
        }
    };

    // 1. Structured identifiers: INC-402, P1, v2, SIGKILL, BLAKE3, BM25, HTTP, WAL, CAS
    if let Ok(re_code) = Regex::new(r"\b([A-Z]{2,}-\d+|P[0-4]|[A-Z]{3,8}|[a-z]+-[a-z0-9-]+)\b") {
        for cap in re_code.captures_iter(&joined) {
            if let Some(m) = cap.get(1) {
                push_entity(m.as_str());
            }
        }
    }
    // 2. CamelCase or known infrastructure / system nouns
    if let Ok(re_tech) = Regex::new(r"\b(SourceRef|blake3|redb|Tantivy|axum|tokio|mmap|Ruminex|Python|Rust|OpenAI|Ollama|vLLM|JSON|Markdown)\b") {
        for cap in re_tech.captures_iter(&joined) {
            if let Some(m) = cap.get(1) {
                push_entity(m.as_str());
            }
        }
    }
    // 3. Key-value field values like "Service: payments-api" or "RefundWindow: 60 days"
    for line in joined.lines() {
        let t = line.trim();
        if let Some((k, v)) = t.split_once(':') {
            let kt = k.trim();
            let vt = v.trim();
            if !kt.is_empty()
                && !kt.contains(' ')
                && kt.len() <= 24
                && !vt.is_empty()
                && vt.len() <= 32
                && !kt.starts_with("http")
            {
                push_entity(vt);
            }
        }
    }

    entities.truncate(8);
    entities
}

fn is_stop_word(w: &str) -> bool {
    matches!(
        w,
        "the" | "and" | "for" | "with" | "from" | "that" | "this" | "into" | "when" | "what"
            | "does" | "how" | "why" | "are" | "was" | "were" | "have" | "has" | "had" | "not"
            | "but" | "can" | "will" | "may" | "use" | "using" | "used" | "over" | "under"
            | "more" | "less" | "only" | "also" | "each" | "all" | "any" | "our" | "their"
    )
}

#[derive(Debug, Default)]
pub struct ExtractiveSynthesizer;

impl Synthesizer for ExtractiveSynthesizer {
    fn name(&self) -> &str {
        "extractive-deterministic-v1"
    }

    fn synthesize(&self, queries: &[String], span_texts: &[String]) -> Result<String> {
        let mut parts: Vec<String> = Vec::new();
        let mut seen_lines: HashSet<String> = HashSet::new();

        for text in span_texts {
            for line in text.lines() {
                let clean = line.trim();
                if clean.is_empty() {
                    continue;
                }
                let norm = clean.to_ascii_lowercase();
                if seen_lines.insert(norm) {
                    parts.push(clean.to_string());
                }
                if parts.len() >= 8 {
                    break;
                }
            }
            if parts.len() >= 8 {
                break;
            }
        }

        let mut summary = parts.join(" ");
        if summary.len() > 900 {
            let mut end = 900;
            while end > 0 && !summary.is_char_boundary(end) {
                end -= 1;
            }
            summary.truncate(end);
            summary.push_str("...");
        }

        // Preserve up to 3 most recent representative query contexts for clean recall alignment
        let recent_qs: Vec<&str> = queries
            .iter()
            .rev()
            .map(|q| q.trim())
            .filter(|q| !q.is_empty())
            .take(3)
            .collect();
        if !recent_qs.is_empty() {
            let summary_lc = summary.to_ascii_lowercase();
            let missing_qs: Vec<&str> = recent_qs
                .into_iter()
                .filter(|q| !summary_lc.contains(&q.to_ascii_lowercase()))
                .collect();
            if !missing_qs.is_empty() {
                summary = format!("[Consolidated: {}] {}", missing_qs.join(" | "), summary);
            }
        }

        Ok(summary)
    }
}

/// Groups hot Tier 2 span stats into connected co-occurrence clusters for Tier 1 consolidation.
pub fn group_hot_spans(
    stats: &[SpanHitStat],
    min_hits: u64,
    max_candidates: usize,
) -> Vec<Vec<SpanHitStat>> {
    let mut eligible: Vec<SpanHitStat> = stats
        .iter()
        .filter(|s| s.hit_count >= min_hits)
        .cloned()
        .collect();
    eligible.sort_by(|a, b| {
        b.hit_count
            .cmp(&a.hit_count)
            .then_with(|| a.span_id.cmp(&b.span_id))
    });
    eligible.truncate(max_candidates);

    let by_id: HashMap<String, SpanHitStat> = eligible
        .iter()
        .map(|s| (s.span_id.clone(), s.clone()))
        .collect();

    let mut visited: HashSet<String> = HashSet::new();
    let mut groups: Vec<Vec<SpanHitStat>> = Vec::new();

    for seed in &eligible {
        if visited.contains(&seed.span_id) {
            continue;
        }
        let mut group = Vec::new();
        let mut queue = vec![seed.span_id.clone()];
        visited.insert(seed.span_id.clone());

        while let Some(cur_id) = queue.pop() {
            if let Some(st) = by_id.get(&cur_id) {
                group.push(st.clone());
                if group.len() >= 4 {
                    break;
                }
                let mut neighbors: Vec<(&String, &u64)> = st.co_hits.iter().collect();
                neighbors.sort_by(|a, b| b.1.cmp(a.1).then_with(|| a.0.cmp(b.0)));
                for (nb_id, &co_count) in neighbors {
                    if co_count >= 1 && by_id.contains_key(nb_id) && visited.insert(nb_id.clone()) {
                        queue.push(nb_id.clone());
                    }
                }
            }
        }
        if !group.is_empty() {
            groups.push(group);
        }
    }

    groups
}

/// Builds epoch-scoped routing clusters over active spans to prune Tier 2 candidates before exact scoring.
pub fn build_routing_clusters(
    bucket: &str,
    epoch: u64,
    spans: &[(SpanRecord, Vec<f32>)],
    embedder: &dyn Embedder,
) -> Result<Vec<RoutingCluster>> {
    if spans.is_empty() {
        return Ok(Vec::new());
    }

    // Group spans by dominant topic label (domain/tag metadata or section/top lexical token)
    let mut buckets_map: BTreeMap<String, Vec<(&SpanRecord, &Vec<f32>)>> = BTreeMap::new();
    for (span, vec) in spans {
        let label = infer_cluster_label(span);
        buckets_map.entry(label).or_default().push((span, vec));
    }

    let dim = embedder.dim();
    let mut clusters = Vec::with_capacity(buckets_map.len());

    for (label, members) in buckets_map {
        let mut centroid = vec![0.0f32; dim];
        let mut token_freq: HashMap<String, usize> = HashMap::new();
        let mut span_ids = Vec::with_capacity(members.len());

        for (span, vec) in &members {
            span_ids.push(span.span_id.clone());
            if vec.len() == dim {
                for (c, &v) in centroid.iter_mut().zip(vec.iter()) {
                    *c += v;
                }
            }
            for tok in tokenize(&span.preview) {
                if tok.len() >= 3 {
                    *token_freq.entry(tok).or_insert(0) += 1;
                }
            }
            for (k, v) in &span.metadata {
                if !k.starts_with('_') {
                    for tok in tokenize(v) {
                        *token_freq.entry(tok).or_insert(0) += 2;
                    }
                }
            }
        }
        l2_normalize(&mut centroid);

        let mut kw_vec: Vec<(String, usize)> = token_freq.into_iter().collect();
        kw_vec.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let keywords: Vec<String> = kw_vec.into_iter().take(16).map(|(k, _)| k).collect();

        let cluster_id = format!(
            "cl_{}",
            &blake3::hash(format!("{bucket}\0{epoch}\0{label}").as_bytes()).to_hex()[..16]
        );
        clusters.push(RoutingCluster {
            cluster_id,
            bucket: bucket.to_string(),
            epoch,
            label,
            centroid,
            keywords,
            span_ids,
        });
    }

    Ok(clusters)
}

fn infer_cluster_label(span: &SpanRecord) -> String {
    for key in ["domain", "topic", "category", "service", "module"] {
        if let Some(val) = span.metadata.get(key) {
            if !val.trim().is_empty() {
                return format!("{key}:{}", val.trim().to_ascii_lowercase());
            }
        }
    }
    if let Some(ref sec) = span.section {
        let cleaned = sec.trim_start_matches('#').trim().to_ascii_lowercase();
        if !cleaned.is_empty() {
            return format!("sec:{cleaned}");
        }
    }
    // Fall back to first directory prefix of key or dominant preview token
    if let Some((dir, _)) = span.source_ref.key.split_once('/') {
        return format!("path:{}", dir.to_ascii_lowercase());
    }
    let toks = tokenize(&span.preview);
    toks.into_iter()
        .find(|t| t.len() >= 4)
        .map(|t| format!("kw:{t}"))
        .unwrap_or_else(|| "general".to_string())
}

/// Computes common metadata shared across a group of spans.
pub fn intersect_metadata(spans: &[SpanRecord]) -> Metadata {
    let Some(first) = spans.first() else {
        return Metadata::new();
    };
    let mut common = Metadata::new();
    for (k, v) in &first.metadata {
        if k.starts_with('_') {
            continue;
        }
        if spans.iter().all(|s| s.metadata.get(k) == Some(v)) {
            common.insert(k.clone(), v.clone());
        }
    }
    common
}

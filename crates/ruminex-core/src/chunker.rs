use std::path::Path;

use crate::extractor::{extract_rich_document, DocumentExtractResult, ExtractOptions};

pub const DEFAULT_MAX_SPAN_BYTES: usize = 1200;
pub const PREVIEW_MAX_CHARS: usize = 280;

#[derive(Debug, Clone)]
pub struct ExtractedSpan {
    pub ordinal: usize,
    pub byte_start: usize,
    pub byte_end: usize,
    pub char_start: usize,
    pub char_end: usize,
    pub page: Option<u32>,
    pub section: Option<String>,
    pub text: String,
    pub preview: String,
    /// True when `text` was extracted from a binary/rich document container (PDF, DOCX, XLSX,
    /// PPTX, EPUB, ZIP, Image) rather than sliced verbatim from UTF-8 file bytes.
    pub is_extracted: bool,
}

#[derive(Debug, Clone)]
pub enum ExtractOutcome {
    Spans {
        content_type: String,
        spans: Vec<ExtractedSpan>,
    },
    /// Intentionally skipped (non-document binary, image without Vision/OCR, empty archive).
    Skipped {
        content_type: String,
        reason: String,
    },
    Unsupported {
        content_type: String,
        reason: String,
    },
}

pub fn detect_content_type(key: &str, data: &[u8]) -> (String, bool) {
    let ext = Path::new(key)
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase());

    if let Some(ref ext) = ext {
        match ext.as_str() {
            "md" | "markdown" => return ("text/markdown".to_string(), true),
            "json" => return ("application/json".to_string(), true),
            "jsonl" | "ndjson" => return ("application/x-ndjson".to_string(), true),
            "txt" | "log" | "csv" | "tsv" => return ("text/plain".to_string(), true),
            "rs" | "py" | "ts" | "tsx" | "js" | "jsx" | "go" | "java" | "c" | "cpp" | "h"
            | "hpp" | "toml" | "yaml" | "yml" | "xml" | "html" | "css" | "sql" | "sh" => {
                return (format!("text/x-{ext}"), true);
            }
            "png" => return ("image/png".to_string(), false),
            "jpg" | "jpeg" => return ("image/jpeg".to_string(), false),
            "gif" => return ("image/gif".to_string(), false),
            "webp" => return ("image/webp".to_string(), false),
            "pdf" => return ("application/pdf".to_string(), false),
            "zip" => return ("application/zip".to_string(), false),
            "gz" | "tgz" => return ("application/gzip".to_string(), false),
            "tar" => return ("application/x-tar".to_string(), false),
            "parquet" => return ("application/vnd.apache.parquet".to_string(), false),
            "wasm" => return ("application/wasm".to_string(), false),
            "bin" | "exe" | "dll" | "so" | "dylib" | "mp3" | "mp4" | "wav" | "ogg" => {
                return ("application/octet-stream".to_string(), false);
            }
            _ => {}
        }
    }

    // Fallback heuristic: check for NUL bytes and UTF-8 validity
    if data.contains(&0) {
        return ("application/octet-stream".to_string(), false);
    }
    if std::str::from_utf8(data).is_ok() {
        ("text/plain".to_string(), true)
    } else {
        ("application/octet-stream".to_string(), false)
    }
}

pub fn extract_spans(key: &str, data: &[u8]) -> ExtractOutcome {
    extract_spans_with_options(
        key,
        data,
        &ExtractOptions {
            extractor_cfg: None,
            enable_vision_ocr: false,
            extract_archives: true,
        },
    )
}

pub fn extract_spans_with_options(
    key: &str,
    data: &[u8],
    opts: &ExtractOptions<'_>,
) -> ExtractOutcome {
    // 1. Try universal rich-document extractors (PDF, DOCX, PPTX, ODT, EPUB, XLSX/XLS/ODS,
    //    RTF, EML, SRT/VTT, ZIP archives, Images via Vision LLM / tesseract).
    match extract_rich_document(key, data, opts) {
        DocumentExtractResult::Extracted {
            content_type,
            sections,
        } => {
            let mut spans = Vec::new();
            let mut byte_cursor = 0usize;
            let mut char_cursor = 0usize;

            for sec in sections {
                let raw_ranges = split_paragraphs(&sec.text, DEFAULT_MAX_SPAN_BYTES);
                for (b_start, b_end, _) in raw_ranges {
                    let slice = sec.text[b_start..b_end].trim();
                    if slice.is_empty() {
                        continue;
                    }
                    if !spans.is_empty() {
                        // Match "\n\n" separator used by get_object_display_text
                        byte_cursor += 2;
                        char_cursor += 2;
                    }
                    let chunk_bytes = slice.len();
                    let chunk_chars = slice.chars().count();
                    spans.push(ExtractedSpan {
                        ordinal: spans.len(),
                        byte_start: byte_cursor,
                        byte_end: byte_cursor + chunk_bytes,
                        char_start: char_cursor,
                        char_end: char_cursor + chunk_chars,
                        page: sec.page,
                        section: sec.label.clone(),
                        preview: make_preview(slice),
                        text: slice.to_string(),
                        is_extracted: true,
                    });
                    byte_cursor += chunk_bytes;
                    char_cursor += chunk_chars;
                }
            }

            if spans.is_empty() {
                return ExtractOutcome::Skipped {
                    content_type,
                    reason: "no extractable text content found".to_string(),
                };
            }
            return ExtractOutcome::Spans {
                content_type,
                spans,
            };
        }
        DocumentExtractResult::Skipped {
            content_type,
            reason,
        } => {
            return ExtractOutcome::Skipped {
                content_type,
                reason,
            };
        }
        DocumentExtractResult::Failed {
            content_type,
            reason,
        } => {
            return ExtractOutcome::Unsupported {
                content_type,
                reason,
            };
        }
        DocumentExtractResult::UseUtf8Text => {}
    }

    // 2. Standard UTF-8 text / markdown / code / JSON / CSV / HTML pipeline
    let (content_type, is_text_candidate) = detect_content_type(key, data);
    if !is_text_candidate {
        return ExtractOutcome::Skipped {
            content_type,
            reason: "binary or non-UTF-8 file skipped".to_string(),
        };
    }
    if data.contains(&0) {
        return ExtractOutcome::Skipped {
            content_type: "application/octet-stream".to_string(),
            reason: "binary NUL byte detected in payload".to_string(),
        };
    }
    let Ok(text) = std::str::from_utf8(data) else {
        return ExtractOutcome::Skipped {
            content_type: "application/octet-stream".to_string(),
            reason: "payload is not valid UTF-8".to_string(),
        };
    };

    if text.trim().is_empty() {
        return ExtractOutcome::Spans {
            content_type,
            spans: Vec::new(),
        };
    }

    let raw_ranges = match content_type.as_str() {
        "text/markdown" => split_markdown(text, DEFAULT_MAX_SPAN_BYTES),
        "application/x-ndjson" | "application/json" => {
            split_lines_grouped(text, DEFAULT_MAX_SPAN_BYTES)
        }
        "text/x-html" | "text/x-xml" => split_html_sections(text, DEFAULT_MAX_SPAN_BYTES),
        "text/x-rs" | "text/x-py" | "text/x-ts" | "text/x-tsx" | "text/x-js" | "text/x-jsx"
        | "text/x-go" | "text/x-java" => split_code_symbols(text, DEFAULT_MAX_SPAN_BYTES),
        _ if key.to_ascii_lowercase().ends_with(".csv")
            || key.to_ascii_lowercase().ends_with(".tsv") =>
        {
            split_csv_groups(text, DEFAULT_MAX_SPAN_BYTES)
        }
        _ => split_paragraphs(text, DEFAULT_MAX_SPAN_BYTES),
    };

    let char_index = build_char_offset_index(text);
    let mut spans = Vec::with_capacity(raw_ranges.len());

    for (idx, (b_start, b_end, section)) in raw_ranges.into_iter().enumerate() {
        let slice = &text[b_start..b_end];
        if slice.trim().is_empty() {
            continue;
        }
        let c_start = byte_to_char_offset(&char_index, b_start);
        let c_end = byte_to_char_offset(&char_index, b_end);
        spans.push(ExtractedSpan {
            ordinal: idx,
            byte_start: b_start,
            byte_end: b_end,
            char_start: c_start,
            char_end: c_end,
            page: None,
            section,
            preview: make_preview(slice),
            text: slice.to_string(),
            is_extracted: false,
        });
    }

    // Re-number ordinals densely after skipping whitespace-only blocks
    for (i, s) in spans.iter_mut().enumerate() {
        s.ordinal = i;
    }

    ExtractOutcome::Spans {
        content_type,
        spans,
    }
}

fn make_preview(text: &str) -> String {
    let mut out = String::new();
    let mut count = 0usize;
    let mut prev_ws = false;
    for ch in text.trim().chars() {
        if ch.is_whitespace() {
            if !prev_ws {
                out.push(' ');
                count += 1;
                prev_ws = true;
            }
        } else {
            out.push(ch);
            count += 1;
            prev_ws = false;
        }
        if count >= PREVIEW_MAX_CHARS {
            out.push_str("...");
            break;
        }
    }
    out
}

/// Maps every char's starting byte index to its char index (binary-searchable).
fn build_char_offset_index(text: &str) -> Vec<(usize, usize)> {
    let mut idx: Vec<(usize, usize)> = text
        .char_indices()
        .enumerate()
        .map(|(char_pos, (byte_pos, _))| (byte_pos, char_pos))
        .collect();
    idx.push((text.len(), idx.len()));
    idx
}

fn byte_to_char_offset(index: &[(usize, usize)], byte_pos: usize) -> usize {
    match index.binary_search_by_key(&byte_pos, |(b, _)| *b) {
        Ok(i) => index[i].1,
        Err(i) => index.get(i).map(|(_, c)| *c).unwrap_or(0),
    }
}

/// Splits Markdown by ATX headings (`#`..`######`), sub-splitting large sections along paragraphs.
fn split_markdown(text: &str, max_bytes: usize) -> Vec<(usize, usize, Option<String>)> {
    let mut sections: Vec<(usize, usize, Option<String>)> = Vec::new();
    let mut current_start = 0usize;
    let mut current_heading: Option<String> = None;

    let mut pos = 0usize;
    for line in text.split_inclusive('\n') {
        let trimmed = line.trim_start();
        if is_atx_heading(trimmed) {
            if pos > current_start && !text[current_start..pos].trim().is_empty() {
                sections.push((current_start, pos, current_heading.clone()));
            }
            current_start = pos;
            current_heading = Some(trimmed.trim_end().to_string());
        }
        pos += line.len();
    }
    if current_start < text.len() && !text[current_start..].trim().is_empty() {
        sections.push((current_start, text.len(), current_heading));
    }

    let mut out = Vec::new();
    for (s_start, s_end, heading) in sections {
        let (ts, te) = trim_byte_bounds(text, s_start, s_end);
        if te <= ts {
            continue;
        }
        if te - ts <= max_bytes {
            out.push((ts, te, heading));
        } else {
            let sub = split_paragraphs(&text[ts..te], max_bytes);
            for (rel_s, rel_e, _) in sub {
                out.push((ts + rel_s, ts + rel_e, heading.clone()));
            }
        }
    }
    out
}

fn is_atx_heading(trimmed: &str) -> bool {
    let hashes = trimmed.bytes().take_while(|&b| b == b'#').count();
    (1..=6).contains(&hashes) && trimmed.as_bytes().get(hashes) == Some(&b' ')
}

/// Splits text by paragraph boundaries (`\n\n`), grouping small paragraphs up to `max_bytes`.
fn split_paragraphs(text: &str, max_bytes: usize) -> Vec<(usize, usize, Option<String>)> {
    let mut paragraphs: Vec<(usize, usize)> = Vec::new();
    let mut para_start: Option<usize> = None;
    let mut pos = 0usize;

    for line in text.split_inclusive('\n') {
        let is_blank = line.trim().is_empty();
        if is_blank {
            if let Some(ps) = para_start.take() {
                let (ts, te) = trim_byte_bounds(text, ps, pos);
                if te > ts {
                    paragraphs.push((ts, te));
                }
            }
        } else if para_start.is_none() {
            para_start = Some(pos);
        }
        pos += line.len();
    }
    if let Some(ps) = para_start {
        let (ts, te) = trim_byte_bounds(text, ps, text.len());
        if te > ts {
            paragraphs.push((ts, te));
        }
    }

    let mut out = Vec::new();
    let mut group_start: Option<usize> = None;
    let mut group_end: usize = 0;

    for (ps, pe) in paragraphs {
        if pe - ps > max_bytes {
            if let Some(gs) = group_start.take() {
                out.push((gs, group_end, None));
            }
            for (cs, ce) in split_oversized(text, ps, pe, max_bytes) {
                out.push((cs, ce, None));
            }
            continue;
        }

        match group_start {
            None => {
                group_start = Some(ps);
                group_end = pe;
            }
            Some(gs) => {
                if pe - gs <= max_bytes {
                    group_end = pe;
                } else {
                    out.push((gs, group_end, None));
                    group_start = Some(ps);
                    group_end = pe;
                }
            }
        }
    }

    if let Some(gs) = group_start {
        out.push((gs, group_end, None));
    }
    out
}

/// Splits line-oriented data (JSONL/JSON) along line boundaries grouped up to `max_bytes`.
fn split_lines_grouped(text: &str, max_bytes: usize) -> Vec<(usize, usize, Option<String>)> {
    let mut out = Vec::new();
    let mut group_start: Option<usize> = None;
    let mut group_end = 0usize;
    let mut pos = 0usize;

    for line in text.split_inclusive('\n') {
        let line_start = pos;
        let line_end = pos + line.len();
        pos = line_end;

        if line.trim().is_empty() {
            continue;
        }
        let (ls, le) = trim_byte_bounds(text, line_start, line_end);
        if le - ls > max_bytes {
            if let Some(gs) = group_start.take() {
                out.push((gs, group_end, None));
            }
            for (cs, ce) in split_oversized(text, ls, le, max_bytes) {
                out.push((cs, ce, None));
            }
            continue;
        }

        match group_start {
            None => {
                group_start = Some(ls);
                group_end = le;
            }
            Some(gs) => {
                if le - gs <= max_bytes {
                    group_end = le;
                } else {
                    out.push((gs, group_end, None));
                    group_start = Some(ls);
                    group_end = le;
                }
            }
        }
    }
    if let Some(gs) = group_start {
        out.push((gs, group_end, None));
    }
    out
}

fn split_oversized(text: &str, start: usize, end: usize, max_bytes: usize) -> Vec<(usize, usize)> {
    let mut ranges = Vec::new();
    let mut cursor = start;

    while cursor < end {
        let target_end = (cursor + max_bytes).min(end);
        if target_end == end {
            let (ts, te) = trim_byte_bounds(text, cursor, end);
            if te > ts {
                ranges.push((ts, te));
            }
            break;
        }

        // Back up to a valid UTF-8 char boundary
        let mut split_at = target_end;
        while split_at > cursor && !text.is_char_boundary(split_at) {
            split_at -= 1;
        }

        // Prefer breaking at a newline or whitespace within the last quarter
        let search_floor = cursor + (max_bytes / 2);
        let candidate = &text[cursor..split_at];
        if let Some(rel_nl) = candidate.rfind('\n') {
            if cursor + rel_nl > search_floor {
                split_at = cursor + rel_nl + 1;
            }
        } else if let Some(rel_ws) = candidate.rfind(char::is_whitespace) {
            if cursor + rel_ws > search_floor {
                split_at = cursor + rel_ws;
            }
        }

        if split_at == cursor {
            // Advance at least one char to guarantee termination
            if let Some(ch) = text[cursor..end].chars().next() {
                split_at = cursor + ch.len_utf8();
            } else {
                break;
            }
        }

        let (ts, te) = trim_byte_bounds(text, cursor, split_at);
        if te > ts {
            ranges.push((ts, te));
        }
        cursor = split_at;
    }

    ranges
}

fn trim_byte_bounds(text: &str, start: usize, end: usize) -> (usize, usize) {
    let slice = &text[start..end];
    let lead = slice.len() - slice.trim_start().len();
    let trail = slice.len() - slice.trim_end().len();
    let new_start = start + lead;
    let new_end = end.saturating_sub(trail);
    if new_end < new_start {
        (new_start, new_start)
    } else {
        (new_start, new_end)
    }
}

/// Code-aware structural chunker splitting source files along top-level function, class,
/// struct, impl, interface, and export symbol boundaries while preserving exact byte offsets.
fn split_code_symbols(text: &str, max_bytes: usize) -> Vec<(usize, usize, Option<String>)> {
    let mut blocks: Vec<(usize, usize, Option<String>)> = Vec::new();
    let mut cur_start = 0usize;
    let mut cur_sym: Option<String> = None;
    let mut pos = 0usize;

    for line in text.split_inclusive('\n') {
        if let Some(sym) = detect_code_symbol(line) {
            if pos > cur_start && !text[cur_start..pos].trim().is_empty() {
                blocks.push((cur_start, pos, cur_sym.clone()));
            }
            cur_start = pos;
            cur_sym = Some(sym);
        }
        pos += line.len();
    }
    if cur_start < text.len() && !text[cur_start..].trim().is_empty() {
        blocks.push((cur_start, text.len(), cur_sym));
    }

    let mut out = Vec::new();
    for (s, e, sym) in blocks {
        let (ts, te) = trim_byte_bounds(text, s, e);
        if te <= ts {
            continue;
        }
        if te - ts <= max_bytes {
            out.push((ts, te, sym));
        } else {
            for (rel_s, rel_e, _) in split_lines_grouped(&text[ts..te], max_bytes) {
                out.push((ts + rel_s, ts + rel_e, sym.clone()));
            }
        }
    }
    out
}

fn detect_code_symbol(line: &str) -> Option<String> {
    // Only split on top-level or lightly indented declarations (<= 4 spaces)
    let indent = line.bytes().take_while(|&b| b == b' ' || b == b'\t').count();
    if indent > 4 {
        return None;
    }
    let t = line.trim();
    let prefixes = [
        "pub async fn ",
        "pub fn ",
        "async fn ",
        "fn ",
        "pub struct ",
        "struct ",
        "pub enum ",
        "enum ",
        "pub trait ",
        "trait ",
        "impl ",
        "async def ",
        "def ",
        "class ",
        "export async function ",
        "export function ",
        "export default function ",
        "export class ",
        "export interface ",
        "function ",
        "interface ",
        "func ",
    ];
    for p in prefixes {
        if let Some(rest) = t.strip_prefix(p) {
            let ident: String = rest
                .chars()
                .take_while(|c| c.is_alphanumeric() || matches!(c, '_' | '<' | '>'))
                .collect();
            if !ident.is_empty() {
                return Some(format!("{}{}", p.trim(), format!(" {ident}")));
            }
        }
    }
    None
}

/// Splits HTML/XML documents at major structural section/heading tags while keeping exact byte offsets.
fn split_html_sections(text: &str, max_bytes: usize) -> Vec<(usize, usize, Option<String>)> {
    let mut sections: Vec<(usize, usize, Option<String>)> = Vec::new();
    let mut cur_start = 0usize;
    let mut cur_tag: Option<String> = None;
    let mut pos = 0usize;

    for line in text.split_inclusive('\n') {
        let lc = line.trim_start().to_ascii_lowercase();
        let is_break = lc.starts_with("<h1")
            || lc.starts_with("<h2")
            || lc.starts_with("<h3")
            || lc.starts_with("<section")
            || lc.starts_with("<article");
        if is_break {
            if pos > cur_start && !text[cur_start..pos].trim().is_empty() {
                sections.push((cur_start, pos, cur_tag.clone()));
            }
            cur_start = pos;
            let stripped: String = line
                .split('>')
                .nth(1)
                .and_then(|s| s.split('<').next())
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| "HTML Section".to_string());
            cur_tag = Some(stripped);
        }
        pos += line.len();
    }
    if cur_start < text.len() && !text[cur_start..].trim().is_empty() {
        sections.push((cur_start, text.len(), cur_tag));
    }

    let mut out = Vec::new();
    for (s, e, tag) in sections {
        let (ts, te) = trim_byte_bounds(text, s, e);
        if te <= ts {
            continue;
        }
        if te - ts <= max_bytes {
            out.push((ts, te, tag));
        } else {
            for (rel_s, rel_e, _) in split_lines_grouped(&text[ts..te], max_bytes) {
                out.push((ts + rel_s, ts + rel_e, tag.clone()));
            }
        }
    }
    out
}

/// Splits CSV/TSV files into row-group spans labeled with the header columns.
fn split_csv_groups(text: &str, max_bytes: usize) -> Vec<(usize, usize, Option<String>)> {
    let header_label = text
        .lines()
        .next()
        .map(|h| {
            let trimmed = h.trim();
            if trimmed.len() > 64 {
                format!("CSV: {}…", &trimmed[..60])
            } else {
                format!("CSV: {trimmed}")
            }
        })
        .unwrap_or_else(|| "CSV".to_string());
    split_lines_grouped(text, max_bytes)
        .into_iter()
        .map(|(s, e, _)| (s, e, Some(header_label.clone())))
        .collect()
}

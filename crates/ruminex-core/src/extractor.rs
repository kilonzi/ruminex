use std::io::{Cursor, Read, Write};
use std::path::Path;
use std::process::{Command, Stdio};

use base64::Engine;
use calamine::{open_workbook_auto_from_rs, Data, Reader};
use quick_xml::events::Event;
use quick_xml::Reader as XmlReader;

use crate::types::ExtractorConfig;

/// A logical text section extracted from a binary or rich document format (e.g., PDF page,
/// PowerPoint slide, Excel sheet, ZIP entry, or image OCR/vision description).
#[derive(Debug, Clone)]
pub struct ExtractedSection {
    pub label: Option<String>,
    pub page: Option<u32>,
    pub text: String,
}

#[derive(Debug, Clone)]
pub enum DocumentExtractResult {
    /// Successfully extracted structured text sections from a binary/rich document.
    Extracted {
        content_type: String,
        sections: Vec<ExtractedSection>,
    },
    /// Not a binary/rich document — caller should run standard UTF-8 text chunking.
    UseUtf8Text,
    /// Intentionally skipped (e.g., non-document binary, image without Vision/OCR, or binary-only archive).
    Skipped {
        content_type: String,
        reason: String,
    },
    /// Document format was recognized, but extraction failed (e.g. corrupt/encrypted PDF).
    Failed {
        content_type: String,
        reason: String,
    },
}

/// Optional settings passed to rich-document extraction (Vision LLM / OCR / ZIP recursion).
#[derive(Debug, Clone, Default)]
pub struct ExtractOptions<'a> {
    pub extractor_cfg: Option<&'a ExtractorConfig>,
    pub enable_vision_ocr: bool,
    pub extract_archives: bool,
}

pub fn extension_lower(key: &str) -> Option<String> {
    Path::new(key)
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
}

pub fn is_image_ext(ext: &str) -> bool {
    matches!(ext, "png" | "jpg" | "jpeg" | "webp" | "gif")
}

pub fn is_rich_document_ext(ext: &str) -> bool {
    matches!(
        ext,
        "pdf" | "docx" | "pptx" | "odt" | "odp" | "epub" | "xlsx" | "xls" | "xlsb" | "ods" | "rtf"
            | "eml" | "srt" | "vtt" | "zip"
    )
}

/// Attempts to extract readable text sections from PDF, Office, Excel, EPUB, RTF, EML, SRT/VTT,
/// ZIP archives, and Images (via configured Vision LLM or local `tesseract`).
pub fn extract_rich_document(
    key: &str,
    data: &[u8],
    opts: &ExtractOptions<'_>,
) -> DocumentExtractResult {
    let Some(ext) = extension_lower(key) else {
        return DocumentExtractResult::UseUtf8Text;
    };

    match ext.as_str() {
        "pdf" => extract_pdf(key, data),
        "docx" => extract_docx(data),
        "pptx" => extract_pptx(data),
        "odt" | "odp" => extract_opendoc_text(data, &ext),
        "epub" => extract_epub(data),
        "xlsx" | "xls" | "xlsb" | "ods" => extract_spreadsheet(data, &ext),
        "rtf" => extract_rtf(data),
        "eml" => extract_eml(data),
        "srt" | "vtt" => extract_subtitles(data, &ext),
        "zip" => {
            if !opts.extract_archives {
                return DocumentExtractResult::Skipped {
                    content_type: "application/zip".to_string(),
                    reason: "archive skipped (enable archive extraction to inspect inside .zip)"
                        .to_string(),
                };
            }
            extract_zip_archive(data, opts)
        }
        "png" | "jpg" | "jpeg" | "webp" | "gif" => extract_image(key, &ext, data, opts),
        "gz" | "tgz" | "tar" | "bz2" | "xz" | "7z" | "rar" | "parquet" | "wasm" | "bin" | "exe"
        | "dll" | "so" | "dylib" | "class" | "pyc" | "o" | "a" | "mp3" | "mp4" | "mov" | "avi"
        | "mkv" | "wav" | "ogg" | "flac" | "ico" | "icns" | "ttf" | "otf" | "woff" | "woff2"
        | "db" | "sqlite" | "sqlite3" | "redb" | "dmg" | "pkg" | "deb" | "rpm" | "iso" => {
            DocumentExtractResult::Skipped {
                content_type: mime_for_ext(&ext),
                reason: format!("non-document binary (.{ext}) skipped"),
            }
        }
        _ => DocumentExtractResult::UseUtf8Text,
    }
}

fn mime_for_ext(ext: &str) -> String {
    match ext {
        "pdf" => "application/pdf",
        "docx" => "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "pptx" => "application/vnd.openxmlformats-officedocument.presentationml.presentation",
        "xlsx" => "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        "xls" => "application/vnd.ms-excel",
        "ods" => "application/vnd.oasis.opendocument.spreadsheet",
        "odt" => "application/vnd.oasis.opendocument.text",
        "odp" => "application/vnd.oasis.opendocument.presentation",
        "epub" => "application/epub+zip",
        "rtf" => "application/rtf",
        "eml" => "message/rfc822",
        "zip" => "application/zip",
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "webp" => "image/webp",
        "gif" => "image/gif",
        _ => "application/octet-stream",
    }
    .to_string()
}

// ---------------------------------------------------------------------------
// PDF (.pdf)
// ---------------------------------------------------------------------------

fn extract_pdf(key: &str, data: &[u8]) -> DocumentExtractResult {
    let ct = "application/pdf".to_string();

    // 1. Try pure-Rust page-by-page extraction (wrapped in catch_unwind for malformed PDFs)
    let pages_res = std::panic::catch_unwind(|| pdf_extract::extract_text_from_mem_by_pages(data));
    if let Ok(Ok(pages)) = pages_res {
        let mut sections = Vec::new();
        for (idx, raw) in pages.into_iter().enumerate() {
            let cleaned = normalize_extracted_text(&raw);
            if !cleaned.is_empty() {
                let page_no = (idx + 1) as u32;
                sections.push(ExtractedSection {
                    label: Some(format!("Page {page_no}")),
                    page: Some(page_no),
                    text: cleaned,
                });
            }
        }
        if !sections.is_empty() {
            return DocumentExtractResult::Extracted {
                content_type: ct,
                sections,
            };
        }
    }

    // 2. Try single-pass pure-Rust extraction
    let flat_res = std::panic::catch_unwind(|| pdf_extract::extract_text_from_mem(data));
    if let Ok(Ok(raw)) = flat_res {
        let cleaned = normalize_extracted_text(&raw);
        if !cleaned.is_empty() {
            return DocumentExtractResult::Extracted {
                content_type: ct,
                sections: vec![ExtractedSection {
                    label: Some("Page 1".to_string()),
                    page: Some(1),
                    text: cleaned,
                }],
            };
        }
    }

    // 3. Fallback to `pdftotext` CLI if installed on host (handles edge-case encodings)
    if let Some(txt) = try_pdftotext_cli(data) {
        let pages: Vec<&str> = txt.split('\x0c').collect();
        let mut sections = Vec::new();
        for (idx, p) in pages.into_iter().enumerate() {
            let cleaned = normalize_extracted_text(p);
            if !cleaned.is_empty() {
                let page_no = (idx + 1) as u32;
                sections.push(ExtractedSection {
                    label: Some(format!("Page {page_no}")),
                    page: Some(page_no),
                    text: cleaned,
                });
            }
        }
        if !sections.is_empty() {
            return DocumentExtractResult::Extracted {
                content_type: ct,
                sections,
            };
        }
    }

    DocumentExtractResult::Skipped {
        content_type: ct,
        reason: format!(
            "PDF '{}' has no extractable text layer (scanned/image-only or encrypted)",
            Path::new(key)
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or(key)
        ),
    }
}

fn try_pdftotext_cli(data: &[u8]) -> Option<String> {
    let mut child = Command::new("pdftotext")
        .args(["-enc", "UTF-8", "-", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;
    if let Some(mut stdin) = child.stdin.take() {
        let _ = stdin.write_all(data);
    }
    let out = child.wait_with_output().ok()?;
    if !out.status.success() {
        return None;
    }
    String::from_utf8(out.stdout).ok()
}

// ---------------------------------------------------------------------------
// Word (.docx)
// ---------------------------------------------------------------------------

fn extract_docx(data: &[u8]) -> DocumentExtractResult {
    let ct = mime_for_ext("docx");
    let Ok(mut archive) = zip::ZipArchive::new(Cursor::new(data)) else {
        return DocumentExtractResult::Failed {
            content_type: ct,
            reason: "invalid .docx archive".to_string(),
        };
    };

    let mut xml_names: Vec<String> = Vec::new();
    for i in 0..archive.len() {
        if let Ok(f) = archive.by_index(i) {
            let name = f.name().to_string();
            if name == "word/document.xml"
                || (name.starts_with("word/header") && name.ends_with(".xml"))
                || (name.starts_with("word/footer") && name.ends_with(".xml"))
            {
                xml_names.push(name);
            }
        }
    }
    xml_names.sort_by(|a, b| {
        let rank = |s: &str| {
            if s.starts_with("word/header") {
                0
            } else if s == "word/document.xml" {
                1
            } else {
                2
            }
        };
        rank(a).cmp(&rank(b)).then_with(|| a.cmp(b))
    });

    let mut full = String::new();
    for name in xml_names {
        if let Ok(mut entry) = archive.by_name(&name) {
            let mut xml = String::new();
            if entry.read_to_string(&mut xml).is_ok() {
                let text = extract_xml_paragraphs(&xml, &["p"], &["t"], &["br", "cr"], &["tab"]);
                if !text.is_empty() {
                    if !full.is_empty() {
                        full.push_str("\n\n");
                    }
                    full.push_str(&text);
                }
            }
        }
    }

    let cleaned = normalize_extracted_text(&full);
    if cleaned.is_empty() {
        return DocumentExtractResult::Skipped {
            content_type: ct,
            reason: "empty .docx document".to_string(),
        };
    }
    DocumentExtractResult::Extracted {
        content_type: ct,
        sections: vec![ExtractedSection {
            label: Some("Document".to_string()),
            page: Some(1),
            text: cleaned,
        }],
    }
}

// ---------------------------------------------------------------------------
// PowerPoint (.pptx)
// ---------------------------------------------------------------------------

fn extract_pptx(data: &[u8]) -> DocumentExtractResult {
    let ct = mime_for_ext("pptx");
    let Ok(mut archive) = zip::ZipArchive::new(Cursor::new(data)) else {
        return DocumentExtractResult::Failed {
            content_type: ct,
            reason: "invalid .pptx archive".to_string(),
        };
    };

    let mut slides: Vec<(u32, String)> = Vec::new();
    for i in 0..archive.len() {
        if let Ok(f) = archive.by_index(i) {
            let name = f.name().to_string();
            if let Some(rest) = name.strip_prefix("ppt/slides/slide") {
                if let Some(num_str) = rest.strip_suffix(".xml") {
                    if let Ok(num) = num_str.parse::<u32>() {
                        slides.push((num, name));
                    }
                }
            }
        }
    }
    slides.sort_by_key(|(n, _)| *n);

    let mut sections = Vec::new();
    for (num, name) in slides {
        let mut xml = String::new();
        let read_ok = {
            if let Ok(mut entry) = archive.by_name(&name) {
                entry.read_to_string(&mut xml).is_ok()
            } else {
                false
            }
        };
        if read_ok {
            let mut text = extract_xml_paragraphs(&xml, &["p"], &["t"], &["br"], &[]);
            // Also pull speaker notes if present
            let notes_name = format!("ppt/notesSlides/notesSlide{num}.xml");
            if let Ok(mut nf) = archive.by_name(&notes_name) {
                let mut nxml = String::new();
                if nf.read_to_string(&mut nxml).is_ok() {
                    let notes = extract_xml_paragraphs(&nxml, &["p"], &["t"], &["br"], &[]);
                    if !notes.trim().is_empty() {
                        text.push_str("\n\nNotes:\n");
                        text.push_str(&notes);
                    }
                }
            }
            let cleaned = normalize_extracted_text(&text);
            if !cleaned.is_empty() {
                sections.push(ExtractedSection {
                    label: Some(format!("Slide {num}")),
                    page: Some(num),
                    text: cleaned,
                });
            }
        }
    }

    if sections.is_empty() {
        return DocumentExtractResult::Skipped {
            content_type: ct,
            reason: "no text found in .pptx slides".to_string(),
        };
    }
    DocumentExtractResult::Extracted {
        content_type: ct,
        sections,
    }
}

// ---------------------------------------------------------------------------
// OpenDocument Text / Presentation (.odt, .odp)
// ---------------------------------------------------------------------------

fn extract_opendoc_text(data: &[u8], ext: &str) -> DocumentExtractResult {
    let ct = mime_for_ext(ext);
    let Ok(mut archive) = zip::ZipArchive::new(Cursor::new(data)) else {
        return DocumentExtractResult::Failed {
            content_type: ct,
            reason: format!("invalid .{ext} archive"),
        };
    };
    let Ok(mut entry) = archive.by_name("content.xml") else {
        return DocumentExtractResult::Failed {
            content_type: ct,
            reason: "missing content.xml".to_string(),
        };
    };
    let mut xml = String::new();
    if entry.read_to_string(&mut xml).is_err() {
        return DocumentExtractResult::Failed {
            content_type: ct,
            reason: "failed to read content.xml".to_string(),
        };
    }
    let text = extract_xml_paragraphs(&xml, &["p", "h"], &[], &["line-break"], &["tab"]);
    let cleaned = normalize_extracted_text(&text);
    if cleaned.is_empty() {
        return DocumentExtractResult::Skipped {
            content_type: ct,
            reason: format!("empty .{ext} document"),
        };
    }
    DocumentExtractResult::Extracted {
        content_type: ct,
        sections: vec![ExtractedSection {
            label: Some("Document".to_string()),
            page: Some(1),
            text: cleaned,
        }],
    }
}

// ---------------------------------------------------------------------------
// EPUB (.epub)
// ---------------------------------------------------------------------------

fn extract_epub(data: &[u8]) -> DocumentExtractResult {
    let ct = mime_for_ext("epub");
    let Ok(mut archive) = zip::ZipArchive::new(Cursor::new(data)) else {
        return DocumentExtractResult::Failed {
            content_type: ct,
            reason: "invalid .epub archive".to_string(),
        };
    };

    let mut chapters: Vec<String> = Vec::new();
    for i in 0..archive.len() {
        if let Ok(f) = archive.by_index(i) {
            let name = f.name().to_string();
            let lc = name.to_ascii_lowercase();
            if lc.ends_with(".xhtml") || lc.ends_with(".html") || lc.ends_with(".htm") {
                chapters.push(name);
            }
        }
    }
    chapters.sort();

    let mut sections = Vec::new();
    for (idx, name) in chapters.into_iter().enumerate() {
        if let Ok(mut entry) = archive.by_name(&name) {
            let mut html = String::new();
            if entry.read_to_string(&mut html).is_ok() {
                let cleaned = normalize_extracted_text(&strip_html_tags(&html));
                if !cleaned.is_empty() {
                    let ch = (idx + 1) as u32;
                    sections.push(ExtractedSection {
                        label: Some(format!("Chapter {ch}")),
                        page: Some(ch),
                        text: cleaned,
                    });
                }
            }
        }
    }
    if sections.is_empty() {
        return DocumentExtractResult::Skipped {
            content_type: ct,
            reason: "no readable chapters in .epub".to_string(),
        };
    }
    DocumentExtractResult::Extracted {
        content_type: ct,
        sections,
    }
}

// ---------------------------------------------------------------------------
// Spreadsheets (.xlsx, .xls, .xlsb, .ods)
// ---------------------------------------------------------------------------

fn extract_spreadsheet(data: &[u8], ext: &str) -> DocumentExtractResult {
    let ct = mime_for_ext(ext);
    let cursor = Cursor::new(data);
    let Ok(mut workbook) = open_workbook_auto_from_rs(cursor) else {
        return DocumentExtractResult::Failed {
            content_type: ct,
            reason: format!("unable to parse .{ext} spreadsheet"),
        };
    };

    let sheet_names = workbook.sheet_names();
    let mut sections = Vec::new();
    for (idx, name) in sheet_names.into_iter().enumerate() {
        if let Ok(range) = workbook.worksheet_range(&name) {
            let mut lines = Vec::new();
            for row in range.rows() {
                let cells: Vec<String> = row.iter().map(cell_to_string).collect();
                if cells.iter().any(|c| !c.trim().is_empty()) {
                    lines.push(cells.join(" | "));
                }
            }
            if !lines.is_empty() {
                let text = format!("# Sheet: {name}\n\n{}", lines.join("\n"));
                sections.push(ExtractedSection {
                    label: Some(format!("Sheet: {name}")),
                    page: Some((idx + 1) as u32),
                    text,
                });
            }
        }
    }

    if sections.is_empty() {
        return DocumentExtractResult::Skipped {
            content_type: ct,
            reason: format!("spreadsheet .{ext} has no non-empty cells"),
        };
    }
    DocumentExtractResult::Extracted {
        content_type: ct,
        sections,
    }
}

fn cell_to_string(c: &Data) -> String {
    match c {
        Data::Empty => String::new(),
        Data::String(s) => s.trim().replace('\n', " "),
        Data::Float(f) => {
            if (f.fract()).abs() < 1e-9 {
                format!("{}", *f as i64)
            } else {
                format!("{f}")
            }
        }
        Data::Int(i) => i.to_string(),
        Data::Bool(b) => b.to_string(),
        Data::DateTime(dt) => dt.to_string(),
        Data::DateTimeIso(s) | Data::DurationIso(s) => s.clone(),
        Data::Error(e) => format!("{e:?}"),
    }
}

// ---------------------------------------------------------------------------
// RTF (.rtf), Email (.eml), Subtitles (.srt, .vtt)
// ---------------------------------------------------------------------------

fn extract_rtf(data: &[u8]) -> DocumentExtractResult {
    let ct = mime_for_ext("rtf");
    let raw = String::from_utf8_lossy(data);
    let mut out = String::with_capacity(raw.len() / 2);
    let bytes = raw.as_bytes();
    let mut i = 0usize;
    let mut skip_group = 0usize;
    let mut depth = 0usize;
    while i < bytes.len() {
        match bytes[i] {
            b'{' => {
                depth += 1;
                // Skip non-body RTF groups like fonttbl, colortbl, stylesheet, pict
                let look = &raw[i + 1..raw.len().min(i + 24)];
                if look.starts_with("\\fonttbl")
                    || look.starts_with("\\colortbl")
                    || look.starts_with("\\stylesheet")
                    || look.starts_with("\\*\\")
                    || look.starts_with("\\pict")
                {
                    if skip_group == 0 {
                        skip_group = depth;
                    }
                }
                i += 1;
            }
            b'}' => {
                if skip_group == depth {
                    skip_group = 0;
                }
                depth = depth.saturating_sub(1);
                i += 1;
            }
            b'\\' => {
                i += 1;
                if i >= bytes.len() {
                    break;
                }
                let next = bytes[i];
                if matches!(next, b'\\' | b'{' | b'}') {
                    if skip_group == 0 {
                        out.push(next as char);
                    }
                    i += 1;
                } else if next == b'\'' && i + 2 < bytes.len() {
                    if let Ok(val) = u8::from_str_radix(&raw[i + 1..i + 3], 16) {
                        if skip_group == 0 && (val >= 0x20 || val == b'\n') {
                            out.push(val as char);
                        }
                    }
                    i += 3;
                } else {
                    let start = i;
                    while i < bytes.len() && bytes[i].is_ascii_alphabetic() {
                        i += 1;
                    }
                    let word = &raw[start..i];
                    // Optional signed numeric parameter
                    if i < bytes.len() && bytes[i] == b'-' {
                        i += 1;
                    }
                    while i < bytes.len() && bytes[i].is_ascii_digit() {
                        i += 1;
                    }
                    if i < bytes.len() && bytes[i] == b' ' {
                        i += 1;
                    }
                    if skip_group == 0 {
                        match word {
                            "par" | "line" => out.push('\n'),
                            "tab" => out.push('\t'),
                            _ => {}
                        }
                    }
                }
            }
            b'\r' | b'\n' => i += 1,
            c => {
                if skip_group == 0 {
                    out.push(c as char);
                }
                i += 1;
            }
        }
    }
    let cleaned = normalize_extracted_text(&out);
    if cleaned.is_empty() {
        return DocumentExtractResult::Skipped {
            content_type: ct,
            reason: "empty .rtf document".to_string(),
        };
    }
    DocumentExtractResult::Extracted {
        content_type: ct,
        sections: vec![ExtractedSection {
            label: Some("RTF".to_string()),
            page: Some(1),
            text: cleaned,
        }],
    }
}

fn extract_eml(data: &[u8]) -> DocumentExtractResult {
    let ct = mime_for_ext("eml");
    let raw = String::from_utf8_lossy(data);
    let (hdr_part, body_part) = raw
        .split_once("\r\n\r\n")
        .or_else(|| raw.split_once("\n\n"))
        .unwrap_or(("", raw.as_ref()));

    let mut headers_out = Vec::new();
    for line in hdr_part.lines() {
        let lc = line.to_ascii_lowercase();
        if lc.starts_with("subject:")
            || lc.starts_with("from:")
            || lc.starts_with("to:")
            || lc.starts_with("date:")
        {
            headers_out.push(line.trim().to_string());
        }
    }
    let body_clean = if body_part.contains("<html") || body_part.contains("<body") {
        strip_html_tags(body_part)
    } else {
        body_part.to_string()
    };
    let combined = if headers_out.is_empty() {
        body_clean
    } else {
        format!("{}\n\n{}", headers_out.join("\n"), body_clean)
    };
    let cleaned = normalize_extracted_text(&combined);
    if cleaned.is_empty() {
        return DocumentExtractResult::Skipped {
            content_type: ct,
            reason: "empty .eml message".to_string(),
        };
    }
    DocumentExtractResult::Extracted {
        content_type: ct,
        sections: vec![ExtractedSection {
            label: Some("Email".to_string()),
            page: Some(1),
            text: cleaned,
        }],
    }
}

fn extract_subtitles(data: &[u8], ext: &str) -> DocumentExtractResult {
    let ct = format!("text/{ext}");
    let raw = String::from_utf8_lossy(data);
    let mut lines = Vec::new();
    for line in raw.lines() {
        let t = line.trim();
        if t.is_empty() || t == "WEBVTT" || t.chars().all(|c| c.is_ascii_digit()) {
            continue;
        }
        if t.contains("-->") {
            continue;
        }
        lines.push(strip_html_tags(t));
    }
    let cleaned = normalize_extracted_text(&lines.join("\n"));
    if cleaned.is_empty() {
        return DocumentExtractResult::Skipped {
            content_type: ct,
            reason: format!("empty .{ext} subtitle file"),
        };
    }
    DocumentExtractResult::Extracted {
        content_type: ct,
        sections: vec![ExtractedSection {
            label: Some("Transcript".to_string()),
            page: Some(1),
            text: cleaned,
        }],
    }
}

// ---------------------------------------------------------------------------
// ZIP Archives (.zip) — safely extract inner readable documents, skip binaries
// ---------------------------------------------------------------------------

fn extract_zip_archive(data: &[u8], opts: &ExtractOptions<'_>) -> DocumentExtractResult {
    let ct = mime_for_ext("zip");
    let Ok(mut archive) = zip::ZipArchive::new(Cursor::new(data)) else {
        return DocumentExtractResult::Failed {
            content_type: ct,
            reason: "corrupt or unsupported .zip archive".to_string(),
        };
    };

    const MAX_INNER_FILES: usize = 64;
    const MAX_INNER_BYTES: u64 = 2 * 1024 * 1024;
    let inner_opts = ExtractOptions {
        extractor_cfg: opts.extractor_cfg,
        enable_vision_ocr: false,
        extract_archives: false, // prevent zip-in-zip bombs
    };

    let mut sections = Vec::new();
    let count = archive.len().min(MAX_INNER_FILES);
    for i in 0..count {
        let Ok(mut file) = archive.by_index(i) else {
            continue;
        };
        if file.is_dir() || file.size() == 0 || file.size() > MAX_INNER_BYTES {
            continue;
        }
        let inner_name = file.name().to_string();
        if inner_name.starts_with("__MACOSX/")
            || Path::new(&inner_name)
                .file_name()
                .and_then(|n| n.to_str())
                .map(|n| n.starts_with('.'))
                .unwrap_or(false)
        {
            continue;
        }
        let mut buf = Vec::with_capacity(file.size().min(MAX_INNER_BYTES) as usize);
        if file.read_to_end(&mut buf).is_err() {
            continue;
        }

        match extract_rich_document(&inner_name, &buf, &inner_opts) {
            DocumentExtractResult::Extracted { sections: secs, .. } => {
                for mut s in secs {
                    s.label = Some(match s.label {
                        Some(l) => format!("{inner_name} · {l}"),
                        None => inner_name.clone(),
                    });
                    sections.push(s);
                }
            }
            DocumentExtractResult::UseUtf8Text => {
                if !buf.contains(&0) {
                    if let Ok(txt) = std::str::from_utf8(&buf) {
                        let cleaned = normalize_extracted_text(txt);
                        if !cleaned.is_empty() {
                            sections.push(ExtractedSection {
                                label: Some(format!("Archive: {inner_name}")),
                                page: None,
                                text: cleaned,
                            });
                        }
                    }
                }
            }
            _ => {}
        }
    }

    if sections.is_empty() {
        return DocumentExtractResult::Skipped {
            content_type: ct,
            reason: "archive contains no extractable text/documents".to_string(),
        };
    }
    DocumentExtractResult::Extracted {
        content_type: ct,
        sections,
    }
}

// ---------------------------------------------------------------------------
// Images (.png, .jpg, .jpeg, .webp, .gif) — Vision LLM or local `tesseract` OCR
// ---------------------------------------------------------------------------

fn extract_image(
    key: &str,
    ext: &str,
    data: &[u8],
    opts: &ExtractOptions<'_>,
) -> DocumentExtractResult {
    let ct = mime_for_ext(ext);
    if !opts.enable_vision_ocr {
        return DocumentExtractResult::Skipped {
            content_type: ct,
            reason: "image skipped (enable Vision / OCR in Add Source to extract text & captions)"
                .to_string(),
        };
    }

    // 1. Prefer configured Vision LLM (OpenAI / Gemini / Ollama vision / Anthropic-compatible)
    if let Some(cfg) = opts.extractor_cfg {
        if cfg.normalized_provider() != "local" {
            if let Some(text) = try_vision_llm(cfg, key, &ct, data) {
                let cleaned = normalize_extracted_text(&text);
                if !cleaned.is_empty() {
                    return DocumentExtractResult::Extracted {
                        content_type: ct,
                        sections: vec![ExtractedSection {
                            label: Some("Image (Vision)".to_string()),
                            page: Some(1),
                            text: cleaned,
                        }],
                    };
                }
            }
        }
    }

    // 2. Local OCR fallback via `tesseract` if installed on the host
    if let Some(ocr) = try_tesseract_cli(data) {
        let cleaned = normalize_extracted_text(&ocr);
        if !cleaned.is_empty() {
            return DocumentExtractResult::Extracted {
                content_type: ct,
                sections: vec![ExtractedSection {
                    label: Some("Image (OCR)".to_string()),
                    page: Some(1),
                    text: cleaned,
                }],
            };
        }
    }

    DocumentExtractResult::Skipped {
        content_type: ct,
        reason: "image skipped — configure a Vision LLM in Settings → AI & API Keys or install tesseract"
            .to_string(),
    }
}

fn try_vision_llm(cfg: &ExtractorConfig, key: &str, mime: &str, data: &[u8]) -> Option<String> {
    let base = cfg.resolved_base_url()?;
    let model = cfg.resolved_model()?;
    let b64 = base64::engine::general_purpose::STANDARD.encode(data);
    let data_url = format!("data:{mime};base64,{b64}");
    let prompt_base = cfg.effective_vision_prompt();

    let endpoint = if base.ends_with("/chat/completions") {
        base
    } else {
        format!("{base}/chat/completions")
    };
    let body = serde_json::json!({
        "model": model,
        "temperature": 0.0,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": format!("{prompt_base}\n\nImage filename: {key}")
                    },
                    {
                        "type": "image_url",
                        "image_url": { "url": data_url }
                    }
                ]
            }
        ]
    });

    let mut req = ureq::post(&endpoint)
        .set("Content-Type", "application/json")
        .timeout(std::time::Duration::from_secs(cfg.effective_timeout_secs().min(90)));
    if let Some(ref k) = cfg.api_key {
        if !k.trim().is_empty() {
            req = req.set("Authorization", &format!("Bearer {}", k.trim()));
        }
    }

    let resp = req.send_json(body).ok()?;
    let val: serde_json::Value = resp.into_json().ok()?;
    val.pointer("/choices/0/message/content")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string())
}

fn try_tesseract_cli(data: &[u8]) -> Option<String> {
    let mut child = Command::new("tesseract")
        .args(["stdin", "stdout", "--psm", "3"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;
    if let Some(mut stdin) = child.stdin.take() {
        let _ = stdin.write_all(data);
    }
    let out = child.wait_with_output().ok()?;
    if !out.status.success() {
        return None;
    }
    String::from_utf8(out.stdout).ok()
}

// ---------------------------------------------------------------------------
// Shared XML / HTML / Text Normalization Helpers
// ---------------------------------------------------------------------------

fn extract_xml_paragraphs(
    xml: &str,
    para_tags: &[&str],
    text_tags: &[&str],
    break_tags: &[&str],
    tab_tags: &[&str],
) -> String {
    let mut reader = XmlReader::from_str(xml);
    reader.config_mut().trim_text(false);
    let mut buf = Vec::new();
    let mut out = String::new();
    let mut in_text_tag = text_tags.is_empty();

    loop {
        match reader.read_event_into(&mut buf) {
            Ok(Event::Start(e)) => {
                let local = local_name_str(e.local_name().as_ref());
                if !text_tags.is_empty() && text_tags.contains(&local.as_str()) {
                    in_text_tag = true;
                }
            }
            Ok(Event::Empty(e)) => {
                let local = local_name_str(e.local_name().as_ref());
                if break_tags.contains(&local.as_str()) {
                    out.push('\n');
                } else if tab_tags.contains(&local.as_str()) {
                    out.push('\t');
                }
            }
            Ok(Event::End(e)) => {
                let local = local_name_str(e.local_name().as_ref());
                if !text_tags.is_empty() && text_tags.contains(&local.as_str()) {
                    in_text_tag = false;
                }
                if para_tags.contains(&local.as_str()) && !out.ends_with('\n') {
                    out.push('\n');
                }
            }
            Ok(Event::Text(e)) => {
                if in_text_tag {
                    if let Ok(t) = e.unescape() {
                        out.push_str(&t);
                    }
                }
            }
            Ok(Event::CData(e)) => {
                if in_text_tag {
                    out.push_str(&String::from_utf8_lossy(e.as_ref()));
                }
            }
            Ok(Event::Eof) | Err(_) => break,
            _ => {}
        }
        buf.clear();
    }
    out
}

fn local_name_str(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).to_string()
}

fn strip_html_tags(html: &str) -> String {
    let mut out = String::with_capacity(html.len());
    let mut in_tag = false;
    let mut skip_block = false;
    let mut tag_buf = String::new();

    for ch in html.chars() {
        if ch == '<' {
            in_tag = true;
            tag_buf.clear();
            continue;
        }
        if in_tag {
            if ch == '>' {
                in_tag = false;
                let tag_lc = tag_buf
                    .trim()
                    .split_whitespace()
                    .next()
                    .unwrap_or("")
                    .to_ascii_lowercase();
                if tag_lc == "script" || tag_lc == "style" {
                    skip_block = true;
                } else if tag_lc == "/script" || tag_lc == "/style" {
                    skip_block = false;
                } else if matches!(
                    tag_lc.as_str(),
                    "p" | "/p" | "div" | "/div" | "br" | "br/" | "li" | "h1" | "h2" | "h3" | "h4"
                        | "tr" | "/tr"
                ) && !out.ends_with('\n')
                {
                    out.push('\n');
                }
            } else {
                tag_buf.push(ch);
            }
            continue;
        }
        if !skip_block {
            out.push(ch);
        }
    }

    out.replace("&nbsp;", " ")
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
}

pub fn normalize_extracted_text(raw: &str) -> String {
    let mut lines = Vec::new();
    let mut prev_blank = false;
    for line in raw.replace('\r', "").lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            if !prev_blank && !lines.is_empty() {
                lines.push(String::new());
                prev_blank = true;
            }
        } else {
            lines.push(trimmed.to_string());
            prev_blank = false;
        }
    }
    while lines.last().map(|s| s.is_empty()).unwrap_or(false) {
        lines.pop();
    }
    lines.join("\n")
}

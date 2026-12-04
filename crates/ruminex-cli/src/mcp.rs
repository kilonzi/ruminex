use std::io::{self, BufRead, Write};

use ruminex_core::{MemoryStore, Metadata, RecallOptions, TierPolicy};
use serde_json::{json, Value};

const MCP_PROTOCOL_VERSION: &str = "2024-11-05";

/// Runs a thin MCP JSON-RPC 2.0 stdio bridge forwarding each line to a running
/// `ruminex serve` Streamable HTTP `/mcp` endpoint (avoids `redb` file lock contention).
pub fn run_mcp_http_bridge(url: &str, token: Option<&str>) -> Result<(), String> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = io::BufWriter::new(stdout.lock());

    for line_res in stdin.lock().lines() {
        let line = line_res.map_err(|e| format!("stdin read error: {e}"))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let msg: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(e) => {
                let err_resp = json!({
                    "jsonrpc": "2.0",
                    "id": Value::Null,
                    "error": { "code": -32700, "message": format!("Parse error: {e}") }
                });
                let _ = writeln!(out, "{err_resp}");
                let _ = out.flush();
                continue;
            }
        };

        let mut req = ureq::post(url)
            .set("Content-Type", "application/json")
            .timeout(std::time::Duration::from_secs(60));
        if let Some(tok) = token {
            req = req.set("Authorization", &format!("Bearer {tok}"));
        }

        match req.send_json(msg.clone()) {
            Ok(resp) => {
                if resp.status() == 202 {
                    continue; // notification accepted
                }
                if let Ok(body) = resp.into_string() {
                    let t = body.trim();
                    if !t.is_empty() {
                        writeln!(out, "{t}").map_err(|e| format!("stdout write error: {e}"))?;
                        out.flush().map_err(|e| format!("stdout flush error: {e}"))?;
                    }
                }
            }
            Err(err) => {
                if let Some(id) = msg.get("id").cloned().filter(|v| !v.is_null()) {
                    let err_resp = json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "error": { "code": -32000, "message": format!("HTTP MCP bridge error ({url}): {err}") }
                    });
                    writeln!(out, "{err_resp}").map_err(|e| format!("stdout write error: {e}"))?;
                    out.flush().map_err(|e| format!("stdout flush error: {e}"))?;
                }
            }
        }
    }
    Ok(())
}

/// Runs a Model Context Protocol (MCP) JSON-RPC 2.0 server over stdio.
/// Compatible with Claude Code, Cursor, Windsurf, Antigravity, and any MCP client.
pub fn run_mcp_stdio(store: &MemoryStore, default_bucket: &str) -> Result<(), String> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = io::BufWriter::new(stdout.lock());

    for line_res in stdin.lock().lines() {
        let line = line_res.map_err(|e| format!("stdin read error: {e}"))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let msg: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(e) => {
                let err_resp = json!({
                    "jsonrpc": "2.0",
                    "id": Value::Null,
                    "error": { "code": -32700, "message": format!("Parse error: {e}") }
                });
                let _ = writeln!(out, "{err_resp}");
                let _ = out.flush();
                continue;
            }
        };

        if let Some(resp) = handle_mcp_message(store, default_bucket, msg) {
            writeln!(out, "{resp}").map_err(|e| format!("stdout write error: {e}"))?;
            out.flush().map_err(|e| format!("stdout flush error: {e}"))?;
        }
    }
    Ok(())
}

/// Processes a single MCP JSON-RPC 2.0 request/notification against `MemoryStore`.
/// Returns `None` for notifications (requests without `id`).
pub fn handle_mcp_message(
    store: &MemoryStore,
    default_bucket: &str,
    msg: Value,
) -> Option<Value> {
    let id = msg.get("id").cloned();
    let method = msg.get("method").and_then(|m| m.as_str()).unwrap_or("");
    let params = msg.get("params").cloned().unwrap_or_else(|| json!({}));

    // Notifications (no id) require no response
    let id = match id {
        Some(v) if !v.is_null() => v,
        _ => return None,
    };

    match method {
        "initialize" => Some(json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {
                    "tools": { "listChanged": false }
                },
                "serverInfo": {
                    "name": "ruminex",
                    "version": env!("CARGO_PKG_VERSION")
                },
                "instructions": "Ruminex provides local-first Derived + Core agentic memory. Use ruminex_recall (Blended) to retrieve ranked Atomic Statements and raw Core chunks with exact byte citations, ruminex_ingest to persist new facts/documents, ruminex_expand_context for surrounding document context, ruminex_neighbors for +1 hop graph traversal, and ruminex_distill to synthesize hot Core chunks into Derived statements."
            }
        })),
        "ping" => Some(json!({ "jsonrpc": "2.0", "id": id, "result": {} })),
        "tools/list" => Some(json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": { "tools": tool_definitions() }
        })),
        "tools/call" => {
            let tool_name = params.get("name").and_then(|v| v.as_str()).unwrap_or("");
            let args = params.get("arguments").cloned().unwrap_or_else(|| json!({}));
            match dispatch_tool(store, default_bucket, tool_name, &args) {
                Ok(text) => Some(json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "result": {
                        "content": [{ "type": "text", "text": text }],
                        "isError": false
                    }
                })),
                Err(err) => Some(json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "result": {
                        "content": [{ "type": "text", "text": format!("error: {err}") }],
                        "isError": true
                    }
                })),
            }
        }
        other => Some(json!({
            "jsonrpc": "2.0",
            "id": id,
            "error": {
                "code": -32601,
                "message": format!("Method not found: {other}")
            }
        })),
    }
}

fn tool_definitions() -> Value {
    json!([
        {
            "name": "ruminex_recall",
            "description": "Search agent memory across Derived Atomic Statements and Core chunks. Defaults to Blended mode (k=10) ranked by accuracy with automatic Core deduplication for matched statements and exact SourceRef byte grounding.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": { "type": "string", "description": "Natural-language search query" },
                    "bucket": { "type": "string", "description": "Memory bucket (default: server default)" },
                    "tier_policy": {
                        "type": "string",
                        "enum": ["blended", "derived_then_ingested", "derived_only", "ingested_only"],
                        "default": "blended"
                    },
                    "top_k": { "type": "integer", "minimum": 1, "maximum": 50, "default": 10 },
                    "filters": { "type": "object", "additionalProperties": { "type": "string" } },
                    "hydrate_evidence": { "type": "boolean", "default": true }
                },
                "required": ["query"]
            }
        },
        {
            "name": "ruminex_ingest",
            "description": "Persist a document, note, runbook, or fact into immutable BLAKE3-verified Core storage and index its chunks for retrieval.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "key": { "type": "string", "description": "Document key/path (e.g. docs/auth.md)" },
                    "content": { "type": "string", "description": "UTF-8 text, Markdown, or JSON content" },
                    "bucket": { "type": "string" },
                    "metadata": { "type": "object", "additionalProperties": { "type": "string" } }
                },
                "required": ["key", "content"]
            }
        },
        {
            "name": "ruminex_distill",
            "description": "Run a Distill pass: promotes demanded hot Core chunks plus their nearest-neighbor chunks into AI-synthesized Atomic Statements, links RELATES_TO/SUPERSEDES edges, and optionally sheds stale/unpopular leaves.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "bucket": { "type": "string" },
                    "min_core_hits": { "type": "integer", "minimum": 1, "default": 2 },
                    "retire_unused": { "type": "boolean", "default": false }
                }
            }
        },
        {
            "name": "ruminex_expand_context",
            "description": "Fetch surrounding Core chunks (± before/after) around a SourceRef to read deeper document context without guessing.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "bucket": { "type": "string" },
                    "key": { "type": "string" },
                    "version_id": { "type": "string" },
                    "span_id": { "type": "string" },
                    "before": { "type": "integer", "default": 1 },
                    "after": { "type": "integer", "default": 1 }
                },
                "required": ["key", "version_id", "span_id"]
            }
        },
        {
            "name": "ruminex_neighbors",
            "description": "Traverse +1 hop neighbors in the Derived/Core knowledge graph (DERIVED_FROM, RELATES_TO, SUPERSEDES, CO_OCCURS_IN_QUERY).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "node_id": { "type": "string", "description": "Memory ID (mem_...) or Core span ID (sp_...)" },
                    "bucket": { "type": "string" },
                    "limit": { "type": "integer", "default": 12 }
                },
                "required": ["node_id"]
            }
        },
        {
            "name": "ruminex_stats",
            "description": "Return live store statistics, Derived vs Core counts, disk usage, and active AI extractor configuration.",
            "inputSchema": {
                "type": "object",
                "properties": {}
            }
        }
    ])
}

fn json_metadata(val: Option<&Value>) -> Metadata {
    let mut out = Metadata::new();
    if let Some(obj) = val.and_then(|v| v.as_object()) {
        for (k, v) in obj {
            if let Some(s) = v.as_str() {
                out.insert(k.clone(), s.to_string());
            } else {
                out.insert(k.clone(), v.to_string());
            }
        }
    }
    out
}

fn dispatch_tool(
    store: &MemoryStore,
    default_bucket: &str,
    tool_name: &str,
    args: &Value,
) -> Result<String, String> {
    let bucket = args
        .get("bucket")
        .and_then(|v| v.as_str())
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(default_bucket);

    match tool_name {
        "ruminex_recall" | "ruminex_search" => {
            let query = args
                .get("query")
                .and_then(|v| v.as_str())
                .ok_or_else(|| "missing required argument 'query'".to_string())?;
            let policy_str = args
                .get("tier_policy")
                .and_then(|v| v.as_str())
                .unwrap_or("blended");
            let tier_policy: TierPolicy = policy_str.parse().map_err(|e| format!("{e}"))?;
            let top_k = args
                .get("top_k")
                .and_then(|v| v.as_u64())
                .map(|n| n.clamp(1, 50) as usize)
                .unwrap_or(10);
            let hydrate_evidence = args
                .get("hydrate_evidence")
                .and_then(|v| v.as_bool())
                .unwrap_or(true);
            let filters = json_metadata(args.get("filters"));

            let resp = store
                .recall(RecallOptions {
                    query: query.to_string(),
                    bucket: bucket.to_string(),
                    filters,
                    tier_policy,
                    top_k,
                    hydrate_evidence,
                    ..Default::default()
                })
                .map_err(|e| e.to_string())?;
            serde_json::to_string_pretty(&resp).map_err(|e| e.to_string())
        }
        "ruminex_ingest" => {
            let key = args
                .get("key")
                .and_then(|v| v.as_str())
                .ok_or_else(|| "missing required argument 'key'".to_string())?;
            let content = args
                .get("content")
                .and_then(|v| v.as_str())
                .ok_or_else(|| "missing required argument 'content'".to_string())?;
            let metadata = json_metadata(args.get("metadata"));
            let ver = store
                .put_object(bucket, key, content.as_bytes(), metadata, true)
                .map_err(|e| e.to_string())?;
            serde_json::to_string_pretty(&ver).map_err(|e| e.to_string())
        }
        "ruminex_distill" => {
            let min_hits = args.get("min_core_hits").and_then(|v| v.as_u64());
            let retire_unused = args
                .get("retire_unused")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let run = store
                .distill(bucket, "mcp", min_hits, None, None, retire_unused)
                .map_err(|e| e.to_string())?;
            serde_json::to_string_pretty(&run).map_err(|e| e.to_string())
        }
        "ruminex_expand_context" => {
            let key = args
                .get("key")
                .and_then(|v| v.as_str())
                .ok_or_else(|| "missing required argument 'key'".to_string())?;
            let version_id = args
                .get("version_id")
                .and_then(|v| v.as_str())
                .ok_or_else(|| "missing required argument 'version_id'".to_string())?;
            let span_id = args
                .get("span_id")
                .and_then(|v| v.as_str())
                .ok_or_else(|| "missing required argument 'span_id'".to_string())?;
            let before = args.get("before").and_then(|v| v.as_u64()).unwrap_or(1) as usize;
            let after = args.get("after").and_then(|v| v.as_u64()).unwrap_or(1) as usize;
            let win = store
                .expand_span(bucket, key, version_id, span_id, before, after)
                .map_err(|e| e.to_string())?;
            serde_json::to_string_pretty(&win).map_err(|e| e.to_string())
        }
        "ruminex_neighbors" => {
            let node_id = args
                .get("node_id")
                .and_then(|v| v.as_str())
                .ok_or_else(|| "missing required argument 'node_id'".to_string())?;
            let limit = args.get("limit").and_then(|v| v.as_u64()).unwrap_or(12) as usize;
            let nb = store
                .neighbors(bucket, node_id, limit)
                .map_err(|e| e.to_string())?;
            serde_json::to_string_pretty(&nb).map_err(|e| e.to_string())
        }
        "ruminex_stats" => {
            let stats = store.stats().map_err(|e| e.to_string())?;
            let ext = store.extractor_info().map_err(|e| e.to_string())?;
            let out = json!({ "stats": stats, "extractor": ext });
            serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
        }
        other => Err(format!("unknown tool '{other}'")),
    }
}

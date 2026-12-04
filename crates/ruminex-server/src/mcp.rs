use std::sync::Arc;

use axum::extract::{Query, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use ruminex_core::{Metadata, RecallOptions, TierPolicy};
use serde::Deserialize;
use serde_json::{json, Value};
use tokio::sync::oneshot;

use crate::{AppState, WriteCmd};

const MCP_PROTOCOL_VERSION: &str = "2024-11-05";

#[derive(Deserialize)]
pub struct McpQuery {
    #[serde(default = "default_bucket")]
    pub bucket: String,
}

fn default_bucket() -> String {
    "default".to_string()
}

pub fn tool_definitions() -> Value {
    json!([
        {
            "name": "ruminex_recall",
            "description": "Search agent memory across Derived Atomic Statements and Core chunks. Defaults to Blended mode (k=10) ranked by accuracy with automatic Core deduplication and exact SourceRef citations (also accepts ruminex_search).",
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
            "description": "Run a Distill pass: promotes demanded hot Core chunks plus their nearest-neighbor chunks into AI-synthesized Atomic Statements and optionally sheds stale/unpopular leaves.",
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

/// GET /mcp — discovery & capability summary for Streamable HTTP MCP clients.
pub async fn handle_mcp_info(Query(q): Query<McpQuery>) -> Response {
    Json(json!({
        "protocol": "mcp",
        "transport": "streamable-http",
        "protocolVersion": MCP_PROTOCOL_VERSION,
        "serverInfo": {
            "name": "ruminex",
            "version": env!("CARGO_PKG_VERSION")
        },
        "defaultBucket": q.bucket,
        "endpoint": "/mcp",
        "tools": tool_definitions()
    }))
    .into_response()
}

/// POST /mcp — Streamable HTTP JSON-RPC 2.0 MCP endpoint sharing `AppState`'s writer actor.
/// Accepts either a single JSON-RPC request object or a JSON-RPC batch array.
pub async fn handle_mcp_post(
    State(state): State<AppState>,
    Query(q): Query<McpQuery>,
    Json(payload): Json<Value>,
) -> Response {
    if let Some(batch) = payload.as_array() {
        let mut responses = Vec::new();
        for msg in batch {
            if let Some(resp) = handle_single_mcp(&state, &q.bucket, msg.clone()).await {
                responses.push(resp);
            }
        }
        if responses.is_empty() {
            return StatusCode::ACCEPTED.into_response();
        }
        return Json(Value::Array(responses)).into_response();
    }

    match handle_single_mcp(&state, &q.bucket, payload).await {
        Some(resp) => Json(resp).into_response(),
        None => StatusCode::ACCEPTED.into_response(),
    }
}

async fn handle_single_mcp(state: &AppState, default_bucket: &str, msg: Value) -> Option<Value> {
    let id = match msg.get("id").cloned() {
        Some(v) if !v.is_null() => v,
        _ => return None, // JSON-RPC notification
    };
    let method = msg.get("method").and_then(|m| m.as_str()).unwrap_or("");
    let params = msg.get("params").cloned().unwrap_or_else(|| json!({}));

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
                "instructions": "Ruminex provides local-first Derived + Core agentic memory over Streamable HTTP MCP. Use ruminex_recall (or ruminex_search) to retrieve ranked Atomic Statements and Core chunks with exact citations, ruminex_ingest to persist documents/facts, ruminex_expand_context for surrounding context, ruminex_neighbors for +1 hop graph traversal, and ruminex_distill to synthesize hot Core chunks into Derived statements."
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
            match dispatch_tool_async(state, default_bucket, tool_name, &args).await {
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

async fn dispatch_tool_async(
    state: &AppState,
    default_bucket: &str,
    tool_name: &str,
    args: &Value,
) -> Result<String, String> {
    let bucket = args
        .get("bucket")
        .and_then(|v| v.as_str())
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(default_bucket)
        .to_string();

    match tool_name {
        "ruminex_recall" | "ruminex_search" => {
            let query = args
                .get("query")
                .and_then(|v| v.as_str())
                .ok_or_else(|| "missing required argument 'query'".to_string())?
                .to_string();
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

            let store = Arc::clone(&state.store);
            let q_clone = query.clone();
            let b_clone = bucket.clone();
            let resp = tokio::task::spawn_blocking(move || {
                store.recall(RecallOptions {
                    query: q_clone,
                    bucket: b_clone,
                    filters,
                    tier_policy,
                    top_k,
                    hydrate_evidence,
                    ..Default::default()
                })
            })
            .await
            .map_err(|e| e.to_string())?
            .map_err(|e| e.to_string())?;

            let derived_hits = resp.hits.iter().filter(|h| matches!(h.tier, ruminex_core::MemoryTier::Derived)).count();
            let core_hits = resp.hits.len().saturating_sub(derived_hits);
            state.emit_event(
                "recall",
                &bucket,
                format!("MCP search \"{}\" -> {} hits", query, resp.hits.len()),
                json!({
                    "source": "mcp",
                    "query": query,
                    "policy": policy_str,
                    "derived_hits": derived_hits,
                    "core_hits": core_hits,
                    "latency_ms": resp.latency_ms
                }),
            );
            serde_json::to_string_pretty(&resp).map_err(|e| e.to_string())
        }
        "ruminex_ingest" => {
            let key = args
                .get("key")
                .and_then(|v| v.as_str())
                .ok_or_else(|| "missing required argument 'key'".to_string())?
                .to_string();
            let content = args
                .get("content")
                .and_then(|v| v.as_str())
                .ok_or_else(|| "missing required argument 'content'".to_string())?
                .to_string();
            let metadata = json_metadata(args.get("metadata"));

            let (reply, rx) = oneshot::channel();
            state
                .writer_tx
                .send(WriteCmd::PutObject {
                    bucket: bucket.clone(),
                    key: key.clone(),
                    data: content.into_bytes(),
                    metadata,
                    index_now: true,
                    reply,
                })
                .await
                .map_err(|_| "writer actor closed".to_string())?;
            let ver = rx
                .await
                .map_err(|_| "writer actor dropped reply".to_string())?
                .map_err(|e| e.to_string())?;

            state.emit_event(
                "ingest",
                &bucket,
                format!("MCP ingested {key} ({} spans)", ver.span_count),
                json!({ "source": "mcp", "key": key, "version_id": ver.version_id }),
            );
            serde_json::to_string_pretty(&ver).map_err(|e| e.to_string())
        }
        "ruminex_distill" => {
            let min_hits = args.get("min_core_hits").and_then(|v| v.as_u64());
            let retire_unused = args
                .get("retire_unused")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let (reply, rx) = oneshot::channel();
            state
                .writer_tx
                .send(WriteCmd::Distill {
                    bucket: bucket.clone(),
                    trigger: "mcp".to_string(),
                    min_core_hits: min_hits,
                    shed_after_misses: None,
                    max_candidates: None,
                    retire_unused,
                    reply,
                })
                .await
                .map_err(|_| "writer actor closed".to_string())?;
            let run = rx
                .await
                .map_err(|_| "writer actor dropped reply".to_string())?
                .map_err(|e| e.to_string())?;

            state.emit_event(
                "distill_done",
                &bucket,
                format!(
                    "MCP Distill: +{} promoted, -{} shed",
                    run.promoted_count, run.shed_count
                ),
                serde_json::to_value(&run).unwrap_or_default(),
            );
            serde_json::to_string_pretty(&run).map_err(|e| e.to_string())
        }
        "ruminex_expand_context" => {
            let key = args
                .get("key")
                .and_then(|v| v.as_str())
                .ok_or_else(|| "missing required argument 'key'".to_string())?
                .to_string();
            let version_id = args
                .get("version_id")
                .and_then(|v| v.as_str())
                .ok_or_else(|| "missing required argument 'version_id'".to_string())?
                .to_string();
            let span_id = args
                .get("span_id")
                .and_then(|v| v.as_str())
                .ok_or_else(|| "missing required argument 'span_id'".to_string())?
                .to_string();
            let before = args.get("before").and_then(|v| v.as_u64()).unwrap_or(1) as usize;
            let after = args.get("after").and_then(|v| v.as_u64()).unwrap_or(1) as usize;
            let store = Arc::clone(&state.store);
            let win = tokio::task::spawn_blocking(move || {
                store.expand_span(&bucket, &key, &version_id, &span_id, before, after)
            })
            .await
            .map_err(|e| e.to_string())?
            .map_err(|e| e.to_string())?;
            serde_json::to_string_pretty(&win).map_err(|e| e.to_string())
        }
        "ruminex_neighbors" => {
            let node_id = args
                .get("node_id")
                .and_then(|v| v.as_str())
                .ok_or_else(|| "missing required argument 'node_id'".to_string())?
                .to_string();
            let limit = args.get("limit").and_then(|v| v.as_u64()).unwrap_or(12) as usize;
            let store = Arc::clone(&state.store);
            let nb = tokio::task::spawn_blocking(move || store.neighbors(&bucket, &node_id, limit))
                .await
                .map_err(|e| e.to_string())?
                .map_err(|e| e.to_string())?;
            serde_json::to_string_pretty(&nb).map_err(|e| e.to_string())
        }
        "ruminex_stats" => {
            let store = Arc::clone(&state.store);
            let out = tokio::task::spawn_blocking(move || -> Result<Value, String> {
                let stats = store.stats().map_err(|e| e.to_string())?;
                let ext = store.extractor_info().map_err(|e| e.to_string())?;
                Ok(json!({ "stats": stats, "extractor": ext }))
            })
            .await
            .map_err(|e| e.to_string())??;
            serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
        }
        other => Err(format!("unknown tool '{other}'")),
    }
}

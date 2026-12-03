use std::net::SocketAddr;
use std::sync::Arc;

use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use axum::{Json, Router};
use ruminex_core::{
    EpisodeTurn, MemoryStore, PutEpisodeRequest, RecallOptions, TierPolicy,
};
use serde_json::{json, Value};

#[derive(Debug, Clone)]
pub struct ProxyConfig {
    pub bind: SocketAddr,
    pub upstream: String,
    pub bucket: String,
    pub top_k: usize,
    pub auto_ingest: bool,
}

#[derive(Clone)]
struct ProxyState {
    store: Arc<MemoryStore>,
    upstream: String,
    bucket: String,
    top_k: usize,
    auto_ingest: bool,
}

/// Runs a local OpenAI-compatible HTTP memory proxy (`POST /v1/chat/completions`):
/// 1. Recalls Blended (Derived + Core) memories for the latest user message.
/// 2. Injects grounded memory statements as a compact system context block.
/// 3. Forwards the request to `upstream` (Ollama, OpenAI, vLLM, Groq, OpenRouter).
/// 4. Passively records the conversation turn into `episodes/` for future Distill passes.
pub fn run_proxy_blocking(
    store: Arc<MemoryStore>,
    config: ProxyConfig,
) -> std::result::Result<(), String> {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .map_err(|e| format!("failed to create tokio runtime: {e}"))?;

    rt.block_on(async move {
        let listener = tokio::net::TcpListener::bind(config.bind)
            .await
            .map_err(|e| format!("failed to bind proxy {}: {e}", config.bind))?;
        let local_addr = listener.local_addr().unwrap_or(config.bind);
        eprintln!(
            "ruminex memory proxy listening on http://{local_addr} -> {} (bucket={}, top_k={})",
            config.upstream, config.bucket, config.top_k
        );

        let state = ProxyState {
            store,
            upstream: config.upstream.trim_end_matches('/').to_string(),
            bucket: config.bucket,
            top_k: config.top_k.clamp(1, 30),
            auto_ingest: config.auto_ingest,
        };
        let app = Router::new()
            .route("/v1/chat/completions", post(handle_chat_completions))
            .with_state(state);

        axum::serve(listener, app)
            .with_graceful_shutdown(async {
                let _ = tokio::signal::ctrl_c().await;
            })
            .await
            .map_err(|e| format!("proxy server error: {e}"))?;
        Ok(())
    })
}

async fn handle_chat_completions(
    State(state): State<ProxyState>,
    headers: HeaderMap,
    Json(mut body): Json<Value>,
) -> Response {
    // 1. Extract latest user message
    let user_msg = body
        .get("messages")
        .and_then(|m| m.as_array())
        .and_then(|arr| {
            arr.iter().rev().find_map(|msg| {
                if msg.get("role").and_then(|r| r.as_str()) == Some("user") {
                    msg.get("content").and_then(|c| c.as_str()).map(str::to_string)
                } else {
                    None
                }
            })
        })
        .unwrap_or_default();

    let session_id = headers
        .get("x-ruminex-session")
        .and_then(|v| v.to_str().ok())
        .map(|s| s.to_string())
        .unwrap_or_else(|| "proxy-default".to_string());
    let agent_id = headers
        .get("x-ruminex-agent")
        .and_then(|v| v.to_str().ok())
        .map(|s| s.to_string());

    // 2. Blended recall and inject memory context
    if !user_msg.trim().is_empty() {
        let store = Arc::clone(&state.store);
        let q = user_msg.clone();
        let bucket = state.bucket.clone();
        let top_k = state.top_k;
        if let Ok(Ok(resp)) = tokio::task::spawn_blocking(move || {
            store.recall(RecallOptions {
                query: q,
                bucket,
                tier_policy: TierPolicy::Blended,
                top_k,
                hydrate_evidence: false,
                ..Default::default()
            })
        })
        .await
        {
            if !resp.hits.is_empty() {
                let mut ctx = String::from(
                    "Relevant grounded memory from Ruminex (cite when relevant):\n",
                );
                for h in resp.hits.iter().take(6) {
                    let src = h
                        .source_refs
                        .first()
                        .map(|sr| format!(" [{}:{}..{}]", sr.key, sr.byte_start, sr.byte_end))
                        .unwrap_or_default();
                    ctx.push_str(&format!("- ({}) {}{}\n", h.tier.as_str(), h.text, src));
                }
                if let Some(arr) = body.get_mut("messages").and_then(|m| m.as_array_mut()) {
                    arr.insert(0, json!({ "role": "system", "content": ctx }));
                }
            }
        }
    }

    // 3. Forward to upstream OpenAI-compatible endpoint
    let endpoint = if state.upstream.ends_with("/chat/completions") {
        state.upstream.clone()
    } else {
        format!("{}/chat/completions", state.upstream)
    };
    let auth_header = headers
        .get("authorization")
        .and_then(|v| v.to_str().ok())
        .map(|s| s.to_string());
    let forward_body = body.clone();

    let upstream_res = tokio::task::spawn_blocking(move || -> std::result::Result<Value, String> {
        let mut req = ureq::post(&endpoint)
            .set("Content-Type", "application/json")
            .timeout(std::time::Duration::from_secs(90));
        if let Some(ref auth) = auth_header {
            req = req.set("Authorization", auth);
        }
        let resp = req
            .send_json(forward_body)
            .map_err(|e| format!("upstream error: {e}"))?;
        resp.into_json::<Value>()
            .map_err(|e| format!("upstream invalid json: {e}"))
    })
    .await;

    let resp_json = match upstream_res {
        Ok(Ok(v)) => v,
        Ok(Err(e)) => return (StatusCode::BAD_GATEWAY, Json(json!({ "error": e }))).into_response(),
        Err(e) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "error": e.to_string() })),
            )
                .into_response()
        }
    };

    // 4. Passively ingest conversation turn into episodes/
    if state.auto_ingest && !user_msg.trim().is_empty() {
        let assistant_reply = resp_json
            .get("choices")
            .and_then(|c| c.as_array())
            .and_then(|arr| arr.first())
            .and_then(|c| c.get("message"))
            .and_then(|m| m.get("content"))
            .and_then(|s| s.as_str())
            .unwrap_or("")
            .to_string();
        let store = Arc::clone(&state.store);
        let bucket = state.bucket.clone();
        tokio::task::spawn_blocking(move || {
            let mut turns = vec![EpisodeTurn {
                role: "user".to_string(),
                content: user_msg,
                ts_ms: None,
            }];
            if !assistant_reply.trim().is_empty() {
                turns.push(EpisodeTurn {
                    role: "assistant".to_string(),
                    content: assistant_reply,
                    ts_ms: None,
                });
            }
            let _ = store.put_episode(PutEpisodeRequest {
                bucket,
                session_id,
                agent_id,
                user_id: None,
                turns,
                auto_distill: false,
            });
        });
    }

    Json(resp_json).into_response()
}

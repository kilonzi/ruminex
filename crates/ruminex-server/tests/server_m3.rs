use std::sync::Arc;

use ruminex_core::MemoryStore;
use ruminex_server::{build_router, AppState};
use serde_json::{json, Value};
use tempfile::TempDir;

#[tokio::test]
async fn server_multi_writer_and_full_api_with_nordic_ui() {
    let dir = TempDir::new().unwrap();
    let store = Arc::new(MemoryStore::init(dir.path()).unwrap());
    let token = "secret-test-token".to_string();
    let app = build_router(AppState::new(
        Arc::clone(&store),
        Some(token.clone()),
        true,
    ));

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });

    let base = format!("http://{addr}");
    let client = reqwest::Client::new();
    let auth = format!("Bearer {token}");

    // 1. Health & Nordic minimalist UI check
    let health: Value = client
        .get(format!("{base}/health"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(health["status"], "ok");
    assert_eq!(health["current_epoch"], 1);
    assert_eq!(health["ui_enabled"], true);

    let ui_html = client
        .get(format!("{base}/"))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(ui_html.contains("#F8FAFC"));
    assert!(ui_html.contains("#E2E8F0"));
    assert!(ui_html.contains("#0F172A"));
    assert!(ui_html.contains("Replay Diff Inspector"));

    // 2. Bearer token auth enforcement on /v1/*
    let unauth = client
        .get(format!("{base}/v1/stats"))
        .send()
        .await
        .unwrap();
    assert_eq!(unauth.status(), reqwest::StatusCode::UNAUTHORIZED);

    // 3. Concurrent multi-writer stress test (12 simultaneous writers + concurrent readers)
    let mut handles = Vec::new();
    for i in 0..12 {
        let c = client.clone();
        let b = base.clone();
        let a = auth.clone();
        handles.push(tokio::spawn(async move {
            let resp = c
                .post(format!("{b}/v1/objects"))
                .header("Authorization", &a)
                .json(&json!({
                    "bucket": "default",
                    "key": format!("concurrent/doc_{i}.md"),
                    "data_utf8": format!("# Doc {i}\n\nSeverity: P2\nEscalation policy detail for concurrent writer {i}.\n"),
                    "metadata": { "domain": "memory", "writer": format!("{i}") },
                    "index_now": true
                }))
                .send()
                .await
                .unwrap();
            assert_eq!(resp.status(), reqwest::StatusCode::CREATED);
            let body: Value = resp.json().await.unwrap();
            assert_eq!(body["index_status"], "indexed");
            body["version_id"].as_str().unwrap().to_string()
        }));
    }

    let mut version_ids = Vec::new();
    for h in handles {
        version_ids.push(h.await.unwrap());
    }
    assert_eq!(version_ids.len(), 12);

    // Verify object fetch & nested key status endpoint
    let status: Value = client
        .get(format!(
            "{base}/v1/objects/default/concurrent/doc_0.md/versions/{}/status",
            version_ids[0]
        ))
        .header("Authorization", &auth)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(status["index_status"], "indexed");

    let raw_text = client
        .get(format!("{base}/v1/objects/default/concurrent/doc_0.md"))
        .header("Authorization", &auth)
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(raw_text.contains("concurrent writer 0"));

    // 4. Schema-on-read over HTTP
    let schema_res = client
        .post(format!("{base}/v1/schemas"))
        .header("Authorization", &auth)
        .json(&json!({
            "bucket": "default",
            "name": "doc_sev",
            "version": "v1",
            "fields": [
                { "name": "severity", "field_type": "string", "required": true, "key_prefix": "Severity:" }
            ]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(schema_res.status(), reqwest::StatusCode::CREATED);

    let proj: Value = client
        .post(format!("{base}/v1/schema/query"))
        .header("Authorization", &auth)
        .json(&json!({
            "query": "Escalation policy concurrent writer 0",
            "bucket": "default",
            "schema_name": "doc_sev",
            "schema_version": "v1",
            "strict": true,
            "top_k": 3
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(!proj["rows"].as_array().unwrap().is_empty());
    assert_eq!(proj["rows"][0]["fields"]["severity"], "P2");

    // 5. Repeated recall + ruminate + lineage + replay diff over HTTP
    for _ in 0..2 {
        let rec: Value = client
            .post(format!("{base}/v1/recall"))
            .header("Authorization", &auth)
            .json(&json!({
                "query": "Escalation policy detail for concurrent writer 0",
                "bucket": "default",
                "filters": { "domain": "memory" },
                "tier_policy": "derived_then_ingested",
                "log_replay": true,
                "top_k": 3
            }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(rec["escalated"], true);
    }

    let rum: Value = client
        .post(format!("{base}/v1/ruminate"))
        .header("Authorization", &auth)
        .json(&json!({
            "bucket": "default",
            "mode": "consolidate_and_prune",
            "max_candidates": 50
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(rum["parent_epoch"], 1);
    assert_eq!(rum["epoch"], 2);
    let mem_id = rum["created_memory_ids"][0].as_str().unwrap();

    let lineage: Value = client
        .get(format!("{base}/v1/lineage/{mem_id}?bucket=default"))
        .header("Authorization", &auth)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(lineage["memory_id"], mem_id);
    assert!(!lineage["derived_from"].as_array().unwrap().is_empty());

    let diff: Value = client
        .post(format!("{base}/v1/replay/diff"))
        .header("Authorization", &auth)
        .json(&json!({
            "baseline_epoch": 1,
            "target_epoch": 2,
            "bucket": "default"
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(diff["baseline_escalation_rate"], 1.0);
    assert_eq!(diff["target_escalation_rate"], 0.0);
    assert_eq!(diff["all_citations_preserved"], true);

    // 6. Verify new catalog listing, span expansion, graph, neighbors, and epoch snapshot endpoints
    let objs: Value = client
        .get(format!("{base}/v1/objects/default"))
        .header("Authorization", &auth)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(objs.as_array().unwrap().len(), 12);

    let chunks: Value = client
        .get(format!("{base}/v1/chunks/default?limit=100"))
        .header("Authorization", &auth)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(chunks.as_array().unwrap().len() >= 12);

    let schemas: Value = client
        .get(format!("{base}/v1/schemas/default"))
        .header("Authorization", &auth)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(schemas.as_array().unwrap().len(), 1);

    let graph: Value = client
        .get(format!("{base}/v1/graph/default"))
        .header("Authorization", &auth)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(!graph["nodes"].as_array().unwrap().is_empty());
    assert!(!graph["edges"].as_array().unwrap().is_empty());

    let nb: Value = client
        .get(format!("{base}/v1/neighbors/default/{mem_id}?limit=10"))
        .header("Authorization", &auth)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(nb["node_id"], mem_id);
    assert!(!nb["neighbors"].as_array().unwrap().is_empty());

    let first_ref = &lineage["source_refs"][0];
    let expanded: Value = client
        .post(format!("{base}/v1/spans/expand"))
        .header("Authorization", &auth)
        .json(&json!({
            "bucket": "default",
            "key": first_ref["key"],
            "version_id": first_ref["version_id"],
            "span_id": first_ref["span_id"],
            "before": 1,
            "after": 1
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(!expanded["spans"].as_array().unwrap().is_empty());

    let snap2: Value = client
        .get(format!("{base}/v1/epochs/2/snapshot?bucket=default"))
        .header("Authorization", &auth)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(snap2["epoch"], 2);
    assert!(snap2["tier1_active"].as_u64().unwrap() >= 1);

    // 6b. Verify Distill schedule, run history, extractor config, and leaf restore endpoints
    let sched: Value = client
        .get(format!("{base}/v1/distill/schedule"))
        .header("Authorization", &auth)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(sched["cadence"], "nightly");

    let saved_sched: Value = client
        .put(format!("{base}/v1/distill/schedule"))
        .header("Authorization", &auth)
        .json(&json!({
            "enabled": true,
            "cadence": "nightly",
            "run_at_hour_utc": 3,
            "run_at_minute": 30,
            "bucket": "default",
            "min_core_hits": 2,
            "shed_after_misses": 3,
            "min_vitality": 0.25,
            "max_candidates": 100
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(saved_sched["run_at_hour_utc"], 3);

    let ext: Value = client
        .get(format!("{base}/v1/extractor"))
        .header("Authorization", &auth)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(ext["name"], "local-knowledge-v1");

    let run_rec: Value = client
        .post(format!("{base}/v1/distill/run"))
        .header("Authorization", &auth)
        .json(&json!({ "bucket": "default", "retire_unused": false }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(run_rec["trigger"], "manual");

    let runs: Value = client
        .get(format!("{base}/v1/distill/runs?limit=10"))
        .header("Authorization", &auth)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(runs.as_array().unwrap().len(), 1);

    // Retire then restore a Derived leaf
    let retired: Value = client
        .post(format!("{base}/v1/memories/default/{mem_id}/retire"))
        .header("Authorization", &auth)
        .json(&json!({}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(retired["retired"], true);

    let restored: Value = client
        .post(format!("{base}/v1/memories/default/{mem_id}/restore"))
        .header("Authorization", &auth)
        .json(&json!({}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(restored["retired"], false);

    // 6c. Multi-schedule CRUD (list, create, pause, play, delete)
    let created_sch: Value = client
        .post(format!("{base}/v1/distill/schedules"))
        .header("Authorization", &auth)
        .json(&json!({
            "name": "Hourly Fast Distill",
            "enabled": true,
            "cadence": "hourly",
            "run_at_hour_utc": 0,
            "run_at_minute": 0,
            "bucket": "default",
            "min_core_hits": 2,
            "shed_after_misses": 3,
            "min_vitality": 0.25,
            "max_candidates": 50
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let sch_id = created_sch["schedule_id"].as_str().unwrap().to_string();
    assert_eq!(created_sch["name"], "Hourly Fast Distill");

    let sch_list: Value = client
        .get(format!("{base}/v1/distill/schedules"))
        .header("Authorization", &auth)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(sch_list.as_array().unwrap().len() >= 2);

    let paused_sch: Value = client
        .put(format!("{base}/v1/distill/schedules/{sch_id}"))
        .header("Authorization", &auth)
        .json(&json!({
            "schedule_id": sch_id,
            "name": "Hourly Fast Distill",
            "enabled": false,
            "cadence": "hourly",
            "run_at_hour_utc": 0,
            "run_at_minute": 0,
            "bucket": "default",
            "min_core_hits": 2,
            "shed_after_misses": 3,
            "min_vitality": 0.25,
            "max_candidates": 50
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(paused_sch["enabled"], false);

    let played: Value = client
        .post(format!("{base}/v1/distill/schedules/{sch_id}/run"))
        .header("Authorization", &auth)
        .json(&json!({}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(played["trigger"], "manual");

    let deleted: Value = client
        .delete(format!("{base}/v1/distill/schedules/{sch_id}"))
        .header("Authorization", &auth)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(deleted["deleted"], true);

    // 7. Verify live SSE recent events ring buffer and 1-click demo seed endpoint
    let evs: Value = client
        .get(format!("{base}/v1/events/recent"))
        .header("Authorization", &auth)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(!evs.as_array().unwrap().is_empty());

    let demo_res: Value = client
        .post(format!("{base}/v1/demo/seed"))
        .header("Authorization", &auth)
        .json(&json!({ "bucket": "demo_bucket" }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(demo_res["promoted"].as_u64().unwrap() >= 1);

    // 8. Verify Prometheus /metrics, dry-run Distill preview, episodes, PATCH memory lock, and compact
    let metrics_txt = client
        .get(format!("{base}/metrics"))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(metrics_txt.contains("ruminex_objects_total"));
    assert!(metrics_txt.contains("ruminex_derived_active"));

    let preview: Value = client
        .post(format!("{base}/v1/distill/preview"))
        .header("Authorization", &auth)
        .json(&json!({ "bucket": "default" }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(preview["bucket"], "default");

    let ep_res: Value = client
        .post(format!("{base}/v1/episodes"))
        .header("Authorization", &auth)
        .json(&json!({
            "bucket": "default",
            "session_id": "srv-ep-1",
            "agent_id": "test-bot",
            "turns": [{"role": "user", "content": "Remember our API rate limit is 500 req/min."}],
            "auto_distill": true
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(ep_res["version"]["version_id"].as_str().is_some());

    let patched: Value = client
        .patch(format!("{base}/v1/memories/default/{mem_id}"))
        .header("Authorization", &auth)
        .json(&json!({ "pinned": true, "title": "Pinned Test Statement" }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(patched["pinned"], true);
    assert_eq!(patched["title"], "Pinned Test Statement");

    let compact: Value = client
        .post(format!("{base}/v1/compact"))
        .header("Authorization", &auth)
        .json(&json!({}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(compact["live_chunks"].as_u64().unwrap() >= 1);

    // 9. Verify Streamable HTTP MCP (/mcp), OpenAPI 3.1 (/openapi.json), /docs, and Ollama discover
    let openapi: Value = client
        .get(format!("{base}/openapi.json"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(openapi["openapi"], "3.1.0");
    assert!(openapi["paths"]["/mcp"].is_object());
    assert!(openapi["paths"]["/v1/recall"].is_object());

    let docs_html = client
        .get(format!("{base}/docs"))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(docs_html.contains("tab-docs"));

    // Unauthenticated POST /mcp must return 401 when server has --token
    let mcp_unauth = client
        .post(format!("{base}/mcp"))
        .json(&json!({ "jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {} }))
        .send()
        .await
        .unwrap();
    assert_eq!(mcp_unauth.status(), 401);

    let mcp_list: Value = client
        .post(format!("{base}/mcp"))
        .header("Authorization", &auth)
        .json(&json!({ "jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {} }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(mcp_list["result"]["tools"].as_array().unwrap().len(), 6);

    let mcp_ing: Value = client
        .post(format!("{base}/mcp"))
        .header("Authorization", &auth)
        .json(&json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "ruminex_ingest",
                "arguments": {
                    "key": "mcp/http-note.md",
                    "content": "Streamable HTTP MCP runs concurrently with the Web UI."
                }
            }
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(mcp_ing["result"]["isError"], false);

    let mcp_search: Value = client
        .post(format!("{base}/mcp"))
        .header("Authorization", &auth)
        .json(&json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "ruminex_search",
                "arguments": { "query": "Streamable HTTP MCP concurrently" }
            }
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(mcp_search["result"]["isError"], false);
    assert!(mcp_search["result"]["content"][0]["text"]
        .as_str()
        .unwrap()
        .contains("mcp/http-note.md"));

    let discover: Value = client
        .get(format!("{base}/v1/embedder/discover"))
        .header("Authorization", &auth)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(discover["ollama_running"].is_boolean());

    // 10. Store stats confirm all writes committed intact
    let stats: Value = client
        .get(format!("{base}/v1/stats"))
        .header("Authorization", &auth)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(stats["object_count"].as_u64().unwrap() >= 13);
    assert!(store.verify().unwrap().ok);
}

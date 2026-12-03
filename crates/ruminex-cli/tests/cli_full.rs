use std::fs;
use std::process::Command;

use serde_json::Value;
use tempfile::TempDir;

fn ruminex_bin() -> &'static str {
    env!("CARGO_BIN_EXE_ruminex")
}

#[test]
fn cli_full_schema_rumination_lineage_and_replay_diff() {
    let tmp = TempDir::new().unwrap();
    let store_dir = tmp.path().join("store");
    let doc_path = tmp.path().join("incident.md");
    let schema_path = tmp.path().join("schema.json");
    let suite_path = tmp.path().join("suite.jsonl");

    fs::write(
        &doc_path,
        "# Incident INC-900\n\nSeverity: P0\nService: checkout-engine\n\nTier 1 derived memory escalates to Tier 2 when confidence is low.\n",
    )
    .unwrap();
    fs::write(
        &schema_path,
        r#"[
            {"name":"incident_id","field_type":"string","required":true,"regex":"(INC-\\d+)"},
            {"name":"severity","field_type":"string","required":true,"key_prefix":"Severity:"},
            {"name":"service","field_type":"string","required":true,"key_prefix":"Service:"}
        ]"#,
    )
    .unwrap();

    // 1. init & put
    let run = |args: &[&str]| -> Value {
        let out = Command::new(ruminex_bin()).args(args).output().unwrap();
        assert!(
            out.status.success(),
            "cmd {:?} failed: stderr={}",
            args,
            String::from_utf8_lossy(&out.stderr)
        );
        serde_json::from_slice(&out.stdout).unwrap()
    };

    let sp = store_dir.to_str().unwrap();
    run(&["init", "--path", sp, "--json"]);
    run(&[
        "put",
        "--path",
        sp,
        "--bucket",
        "default",
        "--input",
        doc_path.to_str().unwrap(),
        "--key",
        "incidents/inc-900.md",
        "--meta",
        "domain=ops",
        "--json",
    ]);

    // 2. schema register & project (cache miss -> cache hit)
    let reg = run(&[
        "schema",
        "register",
        "--path",
        sp,
        "--bucket",
        "default",
        "--name",
        "incident_v1",
        "--schema-version",
        "2026-12",
        "--file",
        schema_path.to_str().unwrap(),
        "--json",
    ]);
    assert_eq!(reg["name"], "incident_v1");

    let proj1 = run(&[
        "project",
        "--path",
        sp,
        "--bucket",
        "default",
        "--schema",
        "incident_v1",
        "--schema-version",
        "2026-12",
        "checkout-engine incident",
        "--strict",
        "--json",
    ]);
    assert_eq!(proj1["cache_misses"], 1);
    assert_eq!(proj1["rows"][0]["fields"]["incident_id"], "INC-900");
    assert_eq!(proj1["rows"][0]["fields"]["severity"], "P0");

    let proj2 = run(&[
        "project",
        "--path",
        sp,
        "--bucket",
        "default",
        "--schema",
        "incident_v1",
        "--schema-version",
        "2026-12",
        "checkout-engine incident",
        "--strict",
        "--json",
    ]);
    assert_eq!(proj2["cache_hits"], 1);

    // 3. Repeated recall with --log-replay at epoch 1
    for _ in 0..2 {
        let rec = run(&[
            "recall",
            "--path",
            sp,
            "--bucket",
            "default",
            "how does tier 1 escalate to tier 2 checkout-engine",
            "--tier",
            "derived_then_ingested",
            "--log-replay",
            "--json",
        ]);
        assert_eq!(rec["escalated"], true);
    }

    // 4. candidates & replay record
    let cands = run(&["candidates", "--path", sp, "--bucket", "default", "--json"]);
    assert!(!cands.as_array().unwrap().is_empty());

    let rec_suite = run(&[
        "replay",
        "record",
        "--path",
        sp,
        "--bucket",
        "default",
        "--suite",
        suite_path.to_str().unwrap(),
        "--json",
    ]);
    assert_eq!(rec_suite["recorded"], 1);

    // 5. ruminate -> epoch 2
    let rum = run(&[
        "ruminate",
        "--path",
        sp,
        "--bucket",
        "default",
        "--consolidate",
        "--prune",
        "--json",
    ]);
    assert_eq!(rum["parent_epoch"], 1);
    assert_eq!(rum["epoch"], 2);
    let mem_id = rum["created_memory_ids"][0].as_str().unwrap().to_string();

    // 6. lineage
    let lin = run(&[
        "lineage",
        "--path",
        sp,
        "--bucket",
        "default",
        "--memory-id",
        &mem_id,
        "--json",
    ]);
    assert_eq!(lin["memory_id"], mem_id);
    assert!(!lin["derived_from"].as_array().unwrap().is_empty());

    // 7. replay run & replay diff
    let run_e1 = run(&[
        "replay",
        "run",
        "--path",
        sp,
        "--suite",
        suite_path.to_str().unwrap(),
        "--epoch",
        "1",
        "--json",
    ]);
    assert_eq!(run_e1["escalation_rate"], 1.0);

    let diff = run(&[
        "replay",
        "diff",
        "--path",
        sp,
        "--suite",
        suite_path.to_str().unwrap(),
        "--from-epoch",
        "1",
        "--to-epoch",
        "2",
        "--json",
    ]);
    assert_eq!(diff["baseline_escalation_rate"], 1.0);
    assert_eq!(diff["target_escalation_rate"], 0.0);
    assert_eq!(diff["all_citations_preserved"], true);

    // 8. retire & delete
    let retired = run(&[
        "retire",
        "--path",
        sp,
        "--bucket",
        "default",
        "--memory-id",
        &mem_id,
        "--json",
    ]);
    assert_eq!(retired["retired"], true);

    let del = run(&[
        "delete",
        "--path",
        sp,
        "--bucket",
        "default",
        "--key",
        "incidents/inc-900.md",
        "--json",
    ]);
    assert!(del["deleted_version_id"].as_str().is_some());
}

#[test]
fn mcp_stdio_protocol_end_to_end() {
    use ruminex_cli::mcp::handle_mcp_message;
    use ruminex_core::MemoryStore;
    use serde_json::json;

    let dir = TempDir::new().unwrap();
    let store = MemoryStore::init(dir.path()).unwrap();

    // 1. initialize
    let init = handle_mcp_message(&store, "default", json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {}
    }))
    .unwrap();
    assert_eq!(init["result"]["serverInfo"]["name"], "ruminex");

    // Notification returns None
    assert!(handle_mcp_message(&store, "default", json!({
        "jsonrpc": "2.0",
        "method": "notifications/initialized"
    })).is_none());

    // 2. tools/list
    let tools = handle_mcp_message(&store, "default", json!({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/list"
    }))
    .unwrap();
    assert_eq!(tools["result"]["tools"].as_array().unwrap().len(), 6);

    // 3. ruminex_ingest
    let ing = handle_mcp_message(&store, "default", json!({
        "jsonrpc": "2.0",
        "id": 3,
        "method": "tools/call",
        "params": {
            "name": "ruminex_ingest",
            "arguments": {
                "key": "docs/mcp.md",
                "content": "# MCP Memory\n\nRuminex exposes native MCP tools over stdio for Claude Code and Cursor.",
                "metadata": { "domain": "agents" }
            }
        }
    }))
    .unwrap();
    assert_eq!(ing["result"]["isError"], false);

    // 4. ruminex_recall (Blended default k=10) twice to heat up
    for req_id in [4, 5] {
        let rec = handle_mcp_message(&store, "default", json!({
            "jsonrpc": "2.0",
            "id": req_id,
            "method": "tools/call",
            "params": {
                "name": "ruminex_recall",
                "arguments": { "query": "MCP tools stdio Claude Code Cursor" }
            }
        }))
        .unwrap();
        assert_eq!(rec["result"]["isError"], false);
        let text = rec["result"]["content"][0]["text"].as_str().unwrap();
        assert!(text.contains("docs/mcp.md"));
    }

    // 5. ruminex_distill & ruminex_stats
    let dist = handle_mcp_message(&store, "default", json!({
        "jsonrpc": "2.0",
        "id": 6,
        "method": "tools/call",
        "params": { "name": "ruminex_distill", "arguments": { "min_core_hits": 2 } }
    }))
    .unwrap();
    assert_eq!(dist["result"]["isError"], false);

    let st = handle_mcp_message(&store, "default", json!({
        "jsonrpc": "2.0",
        "id": 7,
        "method": "tools/call",
        "params": { "name": "ruminex_stats", "arguments": {} }
    }))
    .unwrap();
    assert_eq!(st["result"]["isError"], false);
    assert!(st["result"]["content"][0]["text"].as_str().unwrap().contains("tier1_active_count"));
}

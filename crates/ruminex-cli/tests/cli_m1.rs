use std::fs;
use std::process::Command;

use serde_json::Value;
use tempfile::TempDir;

fn ruminex_bin() -> &'static str {
    env!("CARGO_BIN_EXE_ruminex")
}

#[test]
fn cli_end_to_end_m1_workflow() {
    let tmp = TempDir::new().unwrap();
    let store_dir = tmp.path().join("store");
    let docs_dir = tmp.path().join("docs");
    fs::create_dir_all(&docs_dir).unwrap();

    fs::write(
        docs_dir.join("architecture.md"),
        "# Tiered Recall\n\nTier 1 derived memory escalates to Tier 2 spans when confidence is low.\n\n## Exact Grounding\n\nEvery span keeps exact blake3 CAS byte offsets.\n",
    )
    .unwrap();
    fs::write(docs_dir.join("ignore.txt"), "should not match markdown glob").unwrap();

    // 1. init
    let out = Command::new(ruminex_bin())
        .args(["init", "--path", store_dir.to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert!(out.status.success(), "stderr: {}", String::from_utf8_lossy(&out.stderr));
    let init_json: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(init_json["format_version"], 1);

    // 2. put directory with --glob
    let out = Command::new(ruminex_bin())
        .args([
            "put",
            "--path",
            store_dir.to_str().unwrap(),
            "--bucket",
            "default",
            "--input",
            docs_dir.to_str().unwrap(),
            "--glob",
            "*.md",
            "--meta",
            "domain=memory",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(out.status.success(), "stderr: {}", String::from_utf8_lossy(&out.stderr));
    let put_json: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(put_json.as_array().unwrap().len(), 1);
    let version_id = put_json[0]["version_id"].as_str().unwrap().to_string();
    assert_eq!(put_json[0]["key"], "architecture.md");
    assert_eq!(put_json[0]["index_status"], "indexed");

    // 3. status
    let out = Command::new(ruminex_bin())
        .args([
            "status",
            "--path",
            store_dir.to_str().unwrap(),
            "--bucket",
            "default",
            "--key",
            "architecture.md",
            "--version",
            &version_id,
            "--json",
        ])
        .output()
        .unwrap();
    assert!(out.status.success());
    let status_json: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(status_json["index_status"], "indexed");
    assert_eq!(status_json["span_count"], 2);

    // 4. spans
    let out = Command::new(ruminex_bin())
        .args([
            "spans",
            "--path",
            store_dir.to_str().unwrap(),
            "--bucket",
            "default",
            "--key",
            "architecture.md",
            "--version",
            &version_id,
            "--json",
        ])
        .output()
        .unwrap();
    assert!(out.status.success());
    let spans_json: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(spans_json.as_array().unwrap().len(), 2);

    // 5. get raw bytes
    let out = Command::new(ruminex_bin())
        .args([
            "get",
            "--path",
            store_dir.to_str().unwrap(),
            "--bucket",
            "default",
            "--key",
            "architecture.md",
            "--version",
            &version_id,
        ])
        .output()
        .unwrap();
    assert!(out.status.success());
    assert!(String::from_utf8(out.stdout).unwrap().contains("Exact Grounding"));

    // 6. recall with --hydrate --exact --json
    let out = Command::new(ruminex_bin())
        .args([
            "recall",
            "--path",
            store_dir.to_str().unwrap(),
            "--bucket",
            "default",
            "how does tier 1 escalate to tier 2?",
            "--tier",
            "derived_then_ingested",
            "--filter",
            "domain=memory",
            "--hydrate",
            "--exact",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(out.status.success(), "stderr: {}", String::from_utf8_lossy(&out.stderr));
    let recall_json: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(recall_json["escalated"], true);
    assert_eq!(recall_json["served_tier"], "ingested");
    let hits = recall_json["hits"].as_array().unwrap();
    assert!(!hits.is_empty());
    assert!(hits[0]["evidence"].as_str().unwrap().contains("Tier 1 derived memory"));

    // 7. stats & verify
    let out = Command::new(ruminex_bin())
        .args(["stats", "--path", store_dir.to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert!(out.status.success());
    let stats_json: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(stats_json["object_count"], 1);
    assert_eq!(stats_json["span_count"], 2);

    let out = Command::new(ruminex_bin())
        .args(["verify", "--path", store_dir.to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert!(out.status.success());
    let verify_json: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(verify_json["ok"], true);

    // 8. Error goes strictly to stderr, stdout remains empty
    let out = Command::new(ruminex_bin())
        .args([
            "get",
            "--path",
            store_dir.to_str().unwrap(),
            "--bucket",
            "default",
            "--key",
            "does_not_exist.md",
        ])
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(out.stdout.is_empty());
    assert!(!out.stderr.is_empty());
}

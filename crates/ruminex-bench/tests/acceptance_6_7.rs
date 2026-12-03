use std::process::Command;

use serde_json::Value;
use tempfile::TempDir;

fn bench_bin() -> &'static str {
    env!("CARGO_BIN_EXE_ruminex-bench")
}

#[test]
fn acceptance_6_sigkill_fault_injection() {
    let out = Command::new(bench_bin())
        .args(["fault-test", "--rounds", "4", "--json"])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "fault-test failed: stdout={} stderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let report: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(report["ok"], true);
    assert_eq!(report["rounds"].as_array().unwrap().len(), 4);
    for r in report["rounds"].as_array().unwrap() {
        assert_eq!(r["verify_ok"], true);
        assert_eq!(r["all_committed_intact"], true);
    }
}

#[test]
fn acceptance_7_accuracy_parity_and_bounded_scale_harness() {
    // 1. Exact candidate scoring parity & pruned Recall@k
    let out = Command::new(bench_bin())
        .args([
            "accuracy",
            "--docs",
            "120",
            "--queries",
            "20",
            "--top-k",
            "8",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "accuracy failed: stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    let acc: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(acc["exact_parity_recall_at_k"].as_f64().unwrap(), 1.0);
    assert!(acc["pruned_recall_at_k"].as_f64().unwrap() >= 0.75);
    assert!(acc["avg_pruned_ratio"].as_f64().unwrap() > 0.0);

    // 2. Streaming tiered scale harness (fast 16MB -> 32MB progression verifying bounded RAM & disk metrics)
    let tmp = TempDir::new().unwrap();
    let out = Command::new(bench_bin())
        .args([
            "scale",
            "--path",
            tmp.path().to_str().unwrap(),
            "--tiers",
            "16MB,32MB",
            "--doc-kb",
            "256",
            "--index-every",
            "16",
            "--probe-queries",
            "10",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "scale failed: stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    let scale: Value = serde_json::from_slice(&out.stdout).unwrap();
    let tiers = scale["tiers"].as_array().unwrap();
    assert_eq!(tiers.len(), 2);
    assert_eq!(tiers[0]["verify_ok"], true);
    assert_eq!(tiers[1]["verify_ok"], true);
    assert!(tiers[1]["ingested_bytes"].as_u64().unwrap() >= 32 * 1024 * 1024);
    assert!(tiers[1]["throughput_mb_s"].as_f64().unwrap() > 0.0);
}

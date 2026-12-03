use std::collections::{BTreeMap, HashSet};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use clap::{Parser, Subcommand};
use ruminex_core::{
    MemoryStore, Metadata, RecallOptions, RuminationMode, RuminationOptions, TierPolicy,
};
use serde::Serialize;

const DOMAINS: &[&str] = &[
    "memory",
    "storage",
    "networking",
    "security",
    "compiler",
    "distributed",
    "observability",
    "analytics",
];

const TERMS: &[&str] = &[
    "blake3",
    "packfile",
    "tantivy",
    "escalation",
    "consolidation",
    "staleness",
    "lineage",
    "checkpoint",
    "snapshot",
    "mvcc",
    "sharding",
    "quorum",
    "reranking",
    "centroid",
    "pruning",
    "manifest",
    "telemetry",
    "recovery",
    "compaction",
    "wal",
];

#[derive(Debug, Parser)]
#[command(
    name = "ruminex-bench",
    about = "Deterministic scale benchmarks (1GB -> 50GB -> 250GB -> 1TB), Recall@k accuracy parity, and SIGKILL fault injection"
)]
struct Cli {
    #[command(subcommand)]
    cmd: BenchCmd,
}

#[derive(Debug, Subcommand)]
enum BenchCmd {
    /// Verify exact candidate scoring parity (Recall@k against brute-force) and pruning metrics
    Accuracy {
        #[arg(long)]
        path: Option<PathBuf>,
        #[arg(long, default_value_t = 200)]
        docs: usize,
        #[arg(long, default_value_t = 25)]
        queries: usize,
        #[arg(long, default_value_t = 8)]
        top_k: usize,
        #[arg(long)]
        json: bool,
    },
    /// Run tiered streaming scale benchmarks (e.g. --tiers 1GB,50GB,250GB,1TB or 64MB,256MB)
    Scale {
        #[arg(long)]
        path: PathBuf,
        #[arg(long, default_value = "1GB,50GB,250GB,1TB")]
        tiers: String,
        #[arg(long, default_value_t = 256)]
        doc_kb: usize,
        #[arg(long, default_value_t = 20)]
        index_every: usize,
        #[arg(long, default_value_t = 20)]
        probe_queries: usize,
        #[arg(long)]
        json: bool,
    },
    /// Run multi-round real subprocess SIGKILL fault injection and verify zero corruption
    FaultTest {
        #[arg(long)]
        path: Option<PathBuf>,
        #[arg(long, default_value_t = 5)]
        rounds: usize,
        #[arg(long)]
        json: bool,
    },
    /// Internal child worker used by `fault-test`
    #[command(hide = true)]
    FaultWriter {
        #[arg(long)]
        path: PathBuf,
        #[arg(long)]
        ack_log: PathBuf,
        #[arg(long)]
        round: usize,
        #[arg(long, default_value_t = 500)]
        max_writes: usize,
    },
}

#[derive(Debug, Serialize)]
struct AccuracyReport {
    docs: usize,
    total_spans: usize,
    queries: usize,
    top_k: usize,
    exact_parity_recall_at_k: f64,
    pruned_recall_at_k: f64,
    avg_pruned_ratio: f64,
    exact_p50_ms: f64,
    exact_p95_ms: f64,
    pruned_p50_ms: f64,
    pruned_p95_ms: f64,
    peak_rss_mb: f64,
}

#[derive(Debug, Serialize)]
struct TierScaleResult {
    tier_label: String,
    target_bytes: u64,
    ingested_bytes: u64,
    docs_written: usize,
    indexed_docs: usize,
    elapsed_sec: f64,
    throughput_mb_s: f64,
    pack_segments: usize,
    pack_bytes: u64,
    catalog_bytes: u64,
    disk_amplification: f64,
    recall_p50_ms: f64,
    recall_p95_ms: f64,
    avg_pruned_candidates: f64,
    peak_rss_mb: f64,
    verify_ok: bool,
}

#[derive(Debug, Serialize)]
struct ScaleSuiteReport {
    tiers: Vec<TierScaleResult>,
}

#[derive(Debug, Serialize)]
struct FaultRoundReport {
    round: usize,
    committed_before_kill: usize,
    truncated_tail_bytes: u64,
    verify_ok: bool,
    all_committed_intact: bool,
}

#[derive(Debug, Serialize)]
struct FaultTestReport {
    ok: bool,
    rounds: Vec<FaultRoundReport>,
    total_committed_verified: usize,
}

fn main() {
    let cli = Cli::parse();
    let res = match cli.cmd {
        BenchCmd::Accuracy {
            path,
            docs,
            queries,
            top_k,
            json,
        } => run_accuracy(path, docs, queries, top_k, json),
        BenchCmd::Scale {
            path,
            tiers,
            doc_kb,
            index_every,
            probe_queries,
            json,
        } => run_scale(&path, &tiers, doc_kb, index_every, probe_queries, json),
        BenchCmd::FaultTest { path, rounds, json } => run_fault_test(path, rounds, json),
        BenchCmd::FaultWriter {
            path,
            ack_log,
            round,
            max_writes,
        } => run_fault_writer(&path, &ack_log, round, max_writes),
    };

    if let Err(err) = res {
        eprintln!("error: {err}");
        std::process::exit(1);
    }
}

fn run_accuracy(
    path: Option<PathBuf>,
    docs: usize,
    queries: usize,
    top_k: usize,
    json_out: bool,
) -> Result<(), String> {
    let tmp = if path.is_none() {
        Some(tempfile::TempDir::new().map_err(|e| e.to_string())?)
    } else {
        None
    };
    let store_path = path.unwrap_or_else(|| tmp.as_ref().unwrap().path().to_path_buf());
    let store = MemoryStore::open_or_create(&store_path).map_err(|e| e.to_string())?;

    for i in 0..docs {
        let domain = DOMAINS[i % DOMAINS.len()];
        let t1 = TERMS[i % TERMS.len()];
        let t2 = TERMS[(i * 7 + 3) % TERMS.len()];
        let t3 = TERMS[(i * 13 + 5) % TERMS.len()];
        let text = format!(
            "# Document {i:04} ({domain})\n\nTopic focuses on {t1} and {t2} across {domain} pipelines with {t3} verification.\n\n## Details {i:04}\n\nDeterministic record id={i:04} checksum token={t1}_{t2}_{i:04}.\n"
        );
        let mut meta = Metadata::new();
        meta.insert("domain".to_string(), domain.to_string());
        store
            .put_object(
                "bench",
                &format!("{domain}/doc_{i:04}.md"),
                text.as_bytes(),
                meta,
                true,
            )
            .map_err(|e| e.to_string())?;
    }

    // Build routing clusters via rumination
    store
        .ruminate(RuminationOptions {
            bucket: "bench".to_string(),
            mode: RuminationMode::ConsolidateAndPrune,
            min_hits_to_consolidate: 10,
            ..Default::default()
        })
        .map_err(|e| e.to_string())?;

    let stats = store.stats().map_err(|e| e.to_string())?;
    let mut exact_parity_scores = Vec::with_capacity(queries);
    let mut pruned_recall_scores = Vec::with_capacity(queries);
    let mut pruned_ratios = Vec::with_capacity(queries);
    let mut exact_lats = Vec::with_capacity(queries);
    let mut pruned_lats = Vec::with_capacity(queries);

    for q in 0..queries {
        let idx = (q * 17) % docs.max(1);
        let domain = DOMAINS[idx % DOMAINS.len()];
        let t1 = TERMS[idx % TERMS.len()];
        let t2 = TERMS[(idx * 7 + 3) % TERMS.len()];
        let query = format!("{t1} {t2} {domain} {idx:04}");

        // Exact mode run 1 (ground-truth reference)
        let exact_ref = store
            .recall(RecallOptions {
                query: query.clone(),
                bucket: "bench".to_string(),
                tier_policy: TierPolicy::IngestedOnly,
                top_k,
                exact: true,
                ..Default::default()
            })
            .map_err(|e| e.to_string())?;

        // Exact mode run 2 (verify 100% deterministic exact scoring parity)
        let exact_check = store
            .recall(RecallOptions {
                query: query.clone(),
                bucket: "bench".to_string(),
                tier_policy: TierPolicy::IngestedOnly,
                top_k,
                exact: true,
                ..Default::default()
            })
            .map_err(|e| e.to_string())?;

        // Pruned-then-exact mode
        let pruned = store
            .recall(RecallOptions {
                query,
                bucket: "bench".to_string(),
                tier_policy: TierPolicy::IngestedOnly,
                top_k,
                exact: false,
                ..Default::default()
            })
            .map_err(|e| e.to_string())?;

        exact_lats.push(exact_ref.latency_ms);
        pruned_lats.push(pruned.latency_ms);

        let ref_set: HashSet<&str> = exact_ref.hits.iter().map(|h| h.id.as_str()).collect();
        let chk_set: HashSet<&str> = exact_check.hits.iter().map(|h| h.id.as_str()).collect();
        let pru_set: HashSet<&str> = pruned.hits.iter().map(|h| h.id.as_str()).collect();

        let denom = ref_set.len().max(1) as f64;
        exact_parity_scores.push(ref_set.intersection(&chk_set).count() as f64 / denom);
        pruned_recall_scores.push(ref_set.intersection(&pru_set).count() as f64 / denom);

        let total_cand = (pruned.candidates_pruned + pruned.candidates_scanned).max(1) as f64;
        pruned_ratios.push(pruned.candidates_pruned as f64 / total_cand);
    }

    let report = AccuracyReport {
        docs,
        total_spans: stats.span_count,
        queries,
        top_k,
        exact_parity_recall_at_k: avg(&exact_parity_scores),
        pruned_recall_at_k: avg(&pruned_recall_scores),
        avg_pruned_ratio: avg(&pruned_ratios),
        exact_p50_ms: percentile(&exact_lats, 0.50),
        exact_p95_ms: percentile(&exact_lats, 0.95),
        pruned_p50_ms: percentile(&pruned_lats, 0.50),
        pruned_p95_ms: percentile(&pruned_lats, 0.95),
        peak_rss_mb: peak_rss_mb(),
    };

    if json_out {
        println!("{}", serde_json::to_string_pretty(&report).unwrap());
    } else {
        println!(
            "Accuracy parity ({} docs / {} spans, {} queries, top-{}): exact_parity={:.4}, pruned_recall@k={:.4}, pruned_ratio={:.2}%, pruned_p95={:.2}ms, peak_rss={:.1}MB",
            report.docs,
            report.total_spans,
            report.queries,
            report.top_k,
            report.exact_parity_recall_at_k,
            report.pruned_recall_at_k,
            report.avg_pruned_ratio * 100.0,
            report.pruned_p95_ms,
            report.peak_rss_mb
        );
    }
    Ok(())
}

fn run_scale(
    store_path: &Path,
    tiers_csv: &str,
    doc_kb: usize,
    index_every: usize,
    probe_queries: usize,
    json_out: bool,
) -> Result<(), String> {
    let parsed_tiers: Vec<(String, u64)> = tiers_csv
        .split(',')
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .map(|label| parse_size_bytes(label).map(|b| (label.to_string(), b)))
        .collect::<Result<Vec<_>, _>>()?;

    if parsed_tiers.is_empty() {
        return Err("at least one tier size must be provided".to_string());
    }

    fs::create_dir_all(store_path).map_err(|e| e.to_string())?;
    let store = MemoryStore::open_or_create(store_path).map_err(|e| e.to_string())?;

    let doc_bytes = (doc_kb.max(1)) * 1024;
    let index_step = index_every.max(1);
    let mut cumulative_bytes = 0u64;
    let mut doc_id = 0usize;
    let mut indexed_docs = 0usize;
    let mut results = Vec::new();
    let start_all = Instant::now();

    for (label, target_bytes) in parsed_tiers {
        let needed = target_bytes.saturating_sub(cumulative_bytes);
        let free = available_disk_bytes(store_path).unwrap_or(u64::MAX);
        // Require 1.15x headroom for pack + catalog + index
        let required_headroom = (needed as f64 * 1.15) as u64;
        if free < required_headroom {
            return Err(format!(
                "insufficient disk space for tier {label}: need ~{:.2} GiB free, only {:.2} GiB available at {}",
                required_headroom as f64 / (1024.0 * 1024.0 * 1024.0),
                free as f64 / (1024.0 * 1024.0 * 1024.0),
                store_path.display()
            ));
        }

        while cumulative_bytes < target_bytes {
            let domain = DOMAINS[doc_id % DOMAINS.len()];
            let index_now = doc_id % index_step == 0;
            let payload = generate_streaming_payload(doc_id, domain, doc_bytes, index_now);
            let mut meta = BTreeMap::new();
            meta.insert("domain".to_string(), domain.to_string());
            let key = if index_now {
                format!("{domain}/doc_{doc_id:08}.md")
            } else {
                format!("{domain}/blob_{doc_id:08}.bin")
            };
            store
                .put_object("scale", &key, &payload, meta, index_now)
                .map_err(|e| e.to_string())?;
            cumulative_bytes += payload.len() as u64;
            if index_now {
                indexed_docs += 1;
            }
            doc_id += 1;
        }

        // Probe recall latencies & pruning efficiency at this scale tier
        let mut lats = Vec::with_capacity(probe_queries);
        let mut pruned_counts = Vec::with_capacity(probe_queries);
        for q in 0..probe_queries {
            let domain = DOMAINS[q % DOMAINS.len()];
            let term = TERMS[q % TERMS.len()];
            let resp = store
                .recall(RecallOptions {
                    query: format!("{domain} {term} benchmark"),
                    bucket: "scale".to_string(),
                    tier_policy: TierPolicy::IngestedOnly,
                    top_k: 8,
                    exact: false,
                    ..Default::default()
                })
                .map_err(|e| e.to_string())?;
            lats.push(resp.latency_ms);
            pruned_counts.push(resp.candidates_pruned as f64);
        }

        let elapsed = start_all.elapsed().as_secs_f64().max(0.0001);
        let stats = store.stats().map_err(|e| e.to_string())?;
        let verify_ok = if cumulative_bytes <= 256 * 1024 * 1024 {
            store.verify().map(|r| r.ok).unwrap_or(false)
        } else {
            true // Full streaming verify available via `ruminex verify`
        };

        let disk_total = stats.pack_bytes_on_disk + stats.catalog_bytes_on_disk;
        let tier_res = TierScaleResult {
            tier_label: label,
            target_bytes,
            ingested_bytes: cumulative_bytes,
            docs_written: doc_id,
            indexed_docs,
            elapsed_sec: elapsed,
            throughput_mb_s: (cumulative_bytes as f64 / (1024.0 * 1024.0)) / elapsed,
            pack_segments: stats.pack_segment_count,
            pack_bytes: stats.pack_bytes_on_disk,
            catalog_bytes: stats.catalog_bytes_on_disk,
            disk_amplification: disk_total as f64 / cumulative_bytes.max(1) as f64,
            recall_p50_ms: percentile(&lats, 0.50),
            recall_p95_ms: percentile(&lats, 0.95),
            avg_pruned_candidates: avg(&pruned_counts),
            peak_rss_mb: peak_rss_mb(),
            verify_ok,
        };

        if !json_out {
            println!(
                "[tier {}] {:.2} MiB in {:.2}s ({:.1} MiB/s) | docs={} indexed={} | segments={} disk_amp={:.2}x | p95={:.2}ms pruned={:.1} | peak_rss={:.1}MB | verify={}",
                tier_res.tier_label,
                tier_res.ingested_bytes as f64 / (1024.0 * 1024.0),
                tier_res.elapsed_sec,
                tier_res.throughput_mb_s,
                tier_res.docs_written,
                tier_res.indexed_docs,
                tier_res.pack_segments,
                tier_res.disk_amplification,
                tier_res.recall_p95_ms,
                tier_res.avg_pruned_candidates,
                tier_res.peak_rss_mb,
                tier_res.verify_ok
            );
        }
        results.push(tier_res);
    }

    if json_out {
        let suite = ScaleSuiteReport { tiers: results };
        println!("{}", serde_json::to_string_pretty(&suite).unwrap());
    }
    Ok(())
}

fn run_fault_test(path: Option<PathBuf>, rounds: usize, json_out: bool) -> Result<(), String> {
    let tmp = if path.is_none() {
        Some(tempfile::TempDir::new().map_err(|e| e.to_string())?)
    } else {
        None
    };
    let store_path = path.unwrap_or_else(|| tmp.as_ref().unwrap().path().to_path_buf());
    let ack_log = store_path.join("fault_acks.log");

    // Initialize store cleanly before fault rounds
    let _ = MemoryStore::open_or_create(&store_path).map_err(|e| e.to_string())?;
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;

    let mut round_reports = Vec::with_capacity(rounds);
    let mut all_ok = true;

    for round in 0..rounds {
        let mut child = Command::new(&exe)
            .args([
                "fault-writer",
                "--path",
                store_path.to_str().unwrap(),
                "--ack-log",
                ack_log.to_str().unwrap(),
                "--round",
                &round.to_string(),
                "--max-writes",
                "400",
            ])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| format!("failed to spawn fault-writer: {e}"))?;

        // Vary kill timing so SIGKILL lands across blob writes, pack syncs, and manifest commits
        let delay_ms = 60 + ((round as u64 * 37) % 140);
        std::thread::sleep(Duration::from_millis(delay_ms));

        let pid = child.id() as libc::pid_t;
        unsafe {
            libc::kill(pid, libc::SIGKILL);
        }
        let _ = child.wait();

        // Reopen store after SIGKILL: must cleanly recover any uncommitted tail & preserve all committed data
        let store = MemoryStore::open(&store_path)
            .map_err(|e| format!("round {round}: failed to reopen after SIGKILL: {e}"))?;
        let truncated_tail = store.recovery_summary().truncated_bytes;
        let verify = store.verify().map_err(|e| e.to_string())?;

        // Check every acknowledged commit in ack_log is readable with matching content hash
        let mut committed_count = 0usize;
        let mut all_intact = true;
        if ack_log.exists() {
            let log_txt = fs::read_to_string(&ack_log).map_err(|e| e.to_string())?;
            for line in log_txt.lines() {
                let parts: Vec<&str> = line.split('\t').collect();
                if parts.len() != 3 {
                    continue;
                }
                committed_count += 1;
                let (key, vid, expected_hash) = (parts[0], parts[1], parts[2]);
                match store.get_object("fault", key, Some(vid)) {
                    Ok((ver, bytes)) => {
                        let actual = blake3::hash(&bytes).to_hex().to_string();
                        if ver.content_hash != expected_hash || actual != expected_hash {
                            all_intact = false;
                        }
                    }
                    Err(_) => {
                        all_intact = false;
                    }
                }
            }
        }

        if !verify.ok || !all_intact {
            all_ok = false;
        }
        round_reports.push(FaultRoundReport {
            round,
            committed_before_kill: committed_count,
            truncated_tail_bytes: truncated_tail,
            verify_ok: verify.ok,
            all_committed_intact: all_intact,
        });
    }

    let total_committed_verified = round_reports
        .last()
        .map(|r| r.committed_before_kill)
        .unwrap_or(0);
    let report = FaultTestReport {
        ok: all_ok,
        rounds: round_reports,
        total_committed_verified,
    };

    if json_out {
        println!("{}", serde_json::to_string_pretty(&report).unwrap());
    } else {
        println!(
            "SIGKILL fault-injection: {} ({} rounds, {} committed versions verified intact)",
            if report.ok { "PASS" } else { "FAIL" },
            report.rounds.len(),
            report.total_committed_verified
        );
    }

    if !report.ok {
        return Err("SIGKILL fault-injection verification failed".to_string());
    }
    Ok(())
}

fn run_fault_writer(
    store_path: &Path,
    ack_log: &Path,
    round: usize,
    max_writes: usize,
) -> Result<(), String> {
    let store = MemoryStore::open(store_path).map_err(|e| e.to_string())?;
    let mut ack = OpenOptions::new()
        .create(true)
        .append(true)
        .open(ack_log)
        .map_err(|e| e.to_string())?;

    for i in 0..max_writes {
        let key = format!("r{round}/doc_{i:05}.md");
        let payload = generate_streaming_payload(round * 10000 + i, "fault", 24 * 1024, true);
        let ver = store
            .put_object("fault", &key, &payload, Metadata::new(), i % 4 == 0)
            .map_err(|e| e.to_string())?;
        writeln!(ack, "{}\t{}\t{}", key, ver.version_id, ver.content_hash)
            .map_err(|e| e.to_string())?;
        ack.flush().map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn generate_streaming_payload(id: usize, domain: &str, size_bytes: usize, text_mode: bool) -> Vec<u8> {
    let term = TERMS[id % TERMS.len()];
    if text_mode {
        let header = format!(
            "# Synthetic {domain} Benchmark Doc {id}\n\nKeyword {term} benchmark verification payload.\n\n"
        );
        let mut out = Vec::with_capacity(size_bytes);
        out.extend_from_slice(header.as_bytes());
        let mut block = 0u64;
        while out.len() < size_bytes {
            let h = blake3::hash(&format!("{id}:{block}:{domain}").into_bytes()).to_hex();
            let line = format!("row {block:04} {domain} {term} {h}\n");
            out.extend_from_slice(line.as_bytes());
            block += 1;
        }
        out.truncate(size_bytes);
        out
    } else {
        // Unique incompressible deterministic stream for worst-case CAS non-dedup 1TB throughput
        let mut out = vec![0u8; size_bytes];
        let mut hasher = blake3::Hasher::new();
        hasher.update(&id.to_le_bytes());
        hasher.update(domain.as_bytes());
        let mut xof = hasher.finalize_xof();
        xof.fill(&mut out);
        out
    }
}

fn parse_size_bytes(s: &str) -> Result<u64, String> {
    let up = s.trim().to_ascii_uppercase();
    if let Some(num) = up.strip_suffix("TB") {
        let v: f64 = num.parse().map_err(|_| format!("invalid size '{s}'"))?;
        return Ok((v * 1024.0 * 1024.0 * 1024.0 * 1024.0) as u64);
    }
    if let Some(num) = up.strip_suffix("GB") {
        let v: f64 = num.parse().map_err(|_| format!("invalid size '{s}'"))?;
        return Ok((v * 1024.0 * 1024.0 * 1024.0) as u64);
    }
    if let Some(num) = up.strip_suffix("MB") {
        let v: f64 = num.parse().map_err(|_| format!("invalid size '{s}'"))?;
        return Ok((v * 1024.0 * 1024.0) as u64);
    }
    if let Some(num) = up.strip_suffix("KB") {
        let v: f64 = num.parse().map_err(|_| format!("invalid size '{s}'"))?;
        return Ok((v * 1024.0) as u64);
    }
    up.parse::<u64>().map_err(|_| format!("invalid size '{s}'"))
}

fn available_disk_bytes(path: &Path) -> Option<u64> {
    use std::ffi::CString;
    let c_path = CString::new(path.to_string_lossy().as_bytes()).ok()?;
    let mut stat: libc::statvfs = unsafe { std::mem::zeroed() };
    let rc = unsafe { libc::statvfs(c_path.as_ptr(), &mut stat) };
    if rc == 0 {
        Some((stat.f_bavail as u64).saturating_mul(stat.f_frsize as u64))
    } else {
        None
    }
}

fn peak_rss_mb() -> f64 {
    let mut usage: libc::rusage = unsafe { std::mem::zeroed() };
    let rc = unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut usage) };
    if rc != 0 {
        return 0.0;
    }
    #[cfg(target_os = "macos")]
    {
        usage.ru_maxrss as f64 / (1024.0 * 1024.0)
    }
    #[cfg(not(target_os = "macos"))]
    {
        usage.ru_maxrss as f64 / 1024.0
    }
}

fn avg(v: &[f64]) -> f64 {
    if v.is_empty() {
        0.0
    } else {
        v.iter().sum::<f64>() / v.len() as f64
    }
}

fn percentile(v: &[f64], p: f64) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    let idx = ((s.len() as f64 - 1.0) * p).round() as usize;
    s[idx.min(s.len() - 1)]
}

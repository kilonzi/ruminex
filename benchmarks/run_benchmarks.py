#!/usr/bin/env python3
"""Reproducible Ruminex benchmark suite: ingest throughput, Blended & Derived recall latency,
candidate pruning ratio, memory/disk footprint, and SUPERSEDES freshness accuracy."""

from __future__ import annotations

import json
import statistics
import tempfile
import time
from pathlib import Path

from ruminex import MemoryStore


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return s[idx]


def run_benchmark(num_docs: int = 250) -> dict:
    with tempfile.TemporaryDirectory(prefix="ruminex_bench_") as tmp:
        store = MemoryStore.open(Path(tmp) / "store")
        domains = ["memory", "storage", "billing", "ops", "security", "search"]

        # 1. Bulk Ingest Benchmark (250 multi-section docs -> ~1,000+ Core chunks)
        t0 = time.perf_counter()
        for i in range(num_docs):
            dom = domains[i % len(domains)]
            body = (
                f"# Service Spec {i:04d} ({dom})\n\n"
                f"Component svc-{i:04d} in domain {dom} maintains BLAKE3 pack checksums with target p99 latency {15 + (i % 40)}ms.\n\n"
                f"## Scaling & Recovery\n\n"
                f"Failover procedure for svc-{i:04d} raises connection pool limit from 64 to {128 + (i % 4) * 64} sockets.\n\n"
                f"## Policy & SLA\n\n"
                f"Retention window for svc-{i:04d} telemetry snapshots is {30 + (i % 3) * 15} days.\n\n"
                f"## Diagnostics\n\n"
                f"Alert code ERR-{i:04d} indicates shard checkpoint lag requiring queue flush.\n"
            )
            store.put_object(
                bucket="bench",
                key=f"{dom}/svc-{i:04d}.md",
                data=body.encode("utf-8"),
                metadata={"domain": dom, "svc": f"svc-{i:04d}"},
                index_now=True,
            )
        ingest_s = time.perf_counter() - t0
        st_after_ingest = store.stats()

        # 2. Heat up 12 hot topics and Distill into Derived Atomic Statements
        hot_queries = [
            f"svc-{i:04d} connection pool failover sockets retention window"
            for i in range(0, 24, 2)
        ]
        for q in hot_queries:
            for _ in range(2):
                store.recall(query=q, bucket="bench", tier_policy="blended", top_k=10)

        t_dist = time.perf_counter()
        dist_run = store.distill(bucket="bench", trigger="bench", min_core_hits=2, retire_unused=False)
        distill_ms = (time.perf_counter() - t_dist) * 1000.0

        # 3. Latency & Pruning Benchmarks (100 Blended queries + 100 Derived-first queries)
        blended_lats: list[float] = []
        derived_lats: list[float] = []
        pruned_ratios: list[float] = []
        deduped_total = 0

        for idx in range(100):
            q = hot_queries[idx % len(hot_queries)]
            t_q = time.perf_counter()
            r_b = store.recall(query=q, bucket="bench", tier_policy="blended", top_k=10)
            blended_lats.append((time.perf_counter() - t_q) * 1000.0)
            tot_c = r_b.candidates_pruned + r_b.candidates_scanned
            if tot_c > 0:
                pruned_ratios.append((r_b.candidates_pruned / tot_c) * 100.0)
            deduped_total += getattr(r_b, "deduped_core_count", 0)

            t_d = time.perf_counter()
            store.recall(query=q, bucket="bench", tier_policy="derived_only", top_k=10)
            derived_lats.append((time.perf_counter() - t_d) * 1000.0)

        # 4. Policy Update -> SUPERSEDES Freshness Accuracy Check
        store.put_object(
            bucket="bench",
            key="billing/policy-live.md",
            data=b"# Refund Policy\n\nEnterprise storage credit refund window is 30 days.\n",
            metadata={"domain": "billing"},
            index_now=True,
        )
        for _ in range(2):
            store.recall(query="Enterprise storage credit refund window 30 days", bucket="bench", tier_policy="ingested_only", top_k=4)
        store.distill(bucket="bench", trigger="bench", min_core_hits=2, retire_unused=False)

        store.put_object(
            bucket="bench",
            key="billing/policy-live.md",
            data=b"# Refund Policy v2\n\nEnterprise storage credit refund window is now 60 days.\n",
            metadata={"domain": "billing"},
            index_now=True,
        )
        for _ in range(2):
            store.recall(query="Enterprise storage credit refund window 60 days", bucket="bench", tier_policy="ingested_only", top_k=4)
        store.distill(bucket="bench", trigger="bench", min_core_hits=2, retire_unused=False)

        fresh = store.recall(query="Enterprise storage credit refund window", bucket="bench", tier_policy="blended", top_k=5)
        fresh_top = fresh.hits[0].text if fresh.hits else ""
        supersedes_fresh_ok = "60 days" in fresh_top

        final_stats = store.stats()
        verify = store.verify()

        return {
            "docs_ingested": num_docs,
            "core_chunks": st_after_ingest.span_count,
            "ingest_seconds": round(ingest_s, 3),
            "ingest_chunks_per_sec": round(st_after_ingest.span_count / max(ingest_s, 1e-6), 1),
            "derived_statements_promoted": dist_run.promoted_count,
            "distill_ms": round(distill_ms, 1),
            "derived_only_p50_ms": round(percentile(derived_lats, 50), 2),
            "derived_only_p95_ms": round(percentile(derived_lats, 95), 2),
            "blended_k10_p50_ms": round(percentile(blended_lats, 50), 2),
            "blended_k10_p95_ms": round(percentile(blended_lats, 95), 2),
            "avg_pruning_pct": round(statistics.mean(pruned_ratios), 1) if pruned_ratios else 0.0,
            "pack_bytes": final_stats.pack_bytes_on_disk,
            "derived_bytes": final_stats.tier1_bytes,
            "supersedes_fresh_ok": supersedes_fresh_ok,
            "blake3_verify_ok": verify.ok,
        }


if __name__ == "__main__":
    report = run_benchmark(250)
    print(json.dumps(report, indent=2))
    print("\n| Metric | Measured Result |")
    print("| :--- | :--- |")
    print(f"| Corpus size | {report['docs_ingested']} docs / **{report['core_chunks']} Core chunks** |")
    print(f"| Ingest + index throughput | **{report['ingest_chunks_per_sec']} chunks/s** ({report['ingest_seconds']}s total) |")
    print(f"| Derived-only recall (`k=10`) | **{report['derived_only_p50_ms']} ms** p50 · **{report['derived_only_p95_ms']} ms** p95 |")
    print(f"| Blended Derived + Core recall (`k=10`) | **{report['blended_k10_p50_ms']} ms** p50 · **{report['blended_k10_p95_ms']} ms** p95 |")
    print(f"| Core candidates pruned pre-rerank | **{report['avg_pruning_pct']}%** |")
    print(f"| Policy update (`30d → 60d`) freshness | **{'PASS (100%)' if report['supersedes_fresh_ok'] else 'FAIL'}** |")
    print(f"| BLAKE3 CAS integrity verify | **{'PASS (0 errors)' if report['blake3_verify_ok'] else 'FAIL'}** |")

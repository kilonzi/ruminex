use std::collections::BTreeMap;

use ruminex_core::{
    CreateDerivedMemoryRequest, EdgeKind, MemoryStore, MemoryTier, Metadata, RecallOptions,
    RuminationMode, RuminationOptions, SchemaFieldSpec, SchemaQueryOptions, SchemaRegistration,
    TierPolicy,
};
use tempfile::TempDir;

#[test]
fn acceptance_2_tiered_recall_and_escalation() {
    let dir = TempDir::new().unwrap();
    let store = MemoryStore::init(dir.path()).unwrap();

    let mut meta = Metadata::new();
    meta.insert("domain".to_string(), "memory".to_string());

    let v1 = store
        .put_object(
            "default",
            "docs/architecture.md",
            b"# Tiered Recall\n\nTier 1 derived memory serves high-confidence queries fast without touching Tier 2.\n\n## Deep Diagnostics\n\nRare diagnostic code X99-ZETA indicates WAL crc checksum divergence during recovery.\n",
            meta.clone(),
            true,
        )
        .unwrap();
    let spans = store
        .get_spans("default", "docs/architecture.md", Some(&v1.version_id))
        .unwrap();
    assert_eq!(spans.len(), 2);

    // Create a high-confidence Tier 1 memory grounded in span 0
    let mem = store
        .create_derived_memory(CreateDerivedMemoryRequest {
            bucket: "default".to_string(),
            kind: "summary".to_string(),
            text: "Tier 1 derived memory serves high-confidence queries fast without touching Tier 2.".to_string(),
            confidence: 0.94,
            source_refs: vec![spans[0].source_ref.clone()],
            metadata: meta.clone(),
            cluster_tags: vec!["architecture".to_string()],
        })
        .unwrap();

    // 1. High-confidence matching query serves directly from Tier 1 without scanning Tier 2
    let t1_resp = store
        .recall(RecallOptions {
            query: "Tier 1 derived memory high-confidence queries".to_string(),
            bucket: "default".to_string(),
            filters: meta.clone(),
            tier_policy: TierPolicy::DerivedThenIngested,
            min_confidence: 0.75,
            top_k: 4,
            exact: true,
            hydrate_evidence: true,
            ..Default::default()
        })
        .unwrap();

    assert_eq!(t1_resp.served_tier, MemoryTier::Derived);
    assert!(!t1_resp.escalated);
    assert_eq!(t1_resp.hits.len(), 1);
    assert_eq!(t1_resp.hits[0].tier, MemoryTier::Derived);
    assert_eq!(t1_resp.hits[0].id, mem.memory_id);
    assert_eq!(t1_resp.hits[0].source_refs, vec![spans[0].source_ref.clone()]);
    assert!(t1_resp.hits[0].evidence.as_ref().unwrap().contains("Tier 1 derived memory"));

    // 2. Un-ruminated specific query escalates to Tier 2 and records candidate hit stats
    let t2_resp = store
        .recall(RecallOptions {
            query: "X99-ZETA WAL crc checksum divergence".to_string(),
            bucket: "default".to_string(),
            filters: meta,
            tier_policy: TierPolicy::DerivedThenIngested,
            min_confidence: 0.75,
            top_k: 4,
            exact: false,
            hydrate_evidence: true,
            ..Default::default()
        })
        .unwrap();

    assert_eq!(t2_resp.served_tier, MemoryTier::Ingested);
    assert!(t2_resp.escalated);
    assert!(!t2_resp.hits.is_empty());
    assert_eq!(t2_resp.hits[0].tier, MemoryTier::Ingested);
    assert!(t2_resp.hits[0].evidence.as_ref().unwrap().contains("X99-ZETA"));

    let candidates = store.list_candidates("default", 10).unwrap();
    assert!(!candidates.is_empty());
    assert!(candidates[0].hit_count >= 1);

    let tel = store.bucket_telemetry("default").unwrap();
    assert_eq!(tel.tier1_hits, 1);
    assert_eq!(tel.tier2_hits, 1);
    assert_eq!(tel.escalations, 1);
}

#[test]
fn acceptance_3_staleness_on_update_or_delete_and_retirement() {
    let dir = TempDir::new().unwrap();
    let store = MemoryStore::init(dir.path()).unwrap();

    let v1 = store
        .put_object(
            "default",
            "doc_update.md",
            b"# Billing Policy\n\nInvoices are settled within 30 days via ACH.",
            Metadata::new(),
            true,
        )
        .unwrap();
    let v_del = store
        .put_object(
            "default",
            "doc_delete.md",
            b"# Legacy Endpoint\n\nDeprecated endpoint /v0/legacy will be removed.",
            Metadata::new(),
            true,
        )
        .unwrap();
    let v_unused = store
        .put_object(
            "default",
            "doc_unused.md",
            b"# Obscure Note\n\nQuantum flamingo telemetry calibration constant 42.",
            Metadata::new(),
            true,
        )
        .unwrap();

    let sp_upd = store.get_spans("default", "doc_update.md", Some(&v1.version_id)).unwrap();
    let sp_del = store.get_spans("default", "doc_delete.md", Some(&v_del.version_id)).unwrap();
    let sp_unu = store.get_spans("default", "doc_unused.md", Some(&v_unused.version_id)).unwrap();

    let mem_upd = store
        .create_derived_memory(CreateDerivedMemoryRequest {
            bucket: "default".to_string(),
            kind: "summary".to_string(),
            text: "Invoices are settled within 30 days via ACH.".to_string(),
            confidence: 0.92,
            source_refs: vec![sp_upd[0].source_ref.clone()],
            metadata: Metadata::new(),
            cluster_tags: vec![],
        })
        .unwrap();
    let mem_del = store
        .create_derived_memory(CreateDerivedMemoryRequest {
            bucket: "default".to_string(),
            kind: "summary".to_string(),
            text: "Deprecated endpoint /v0/legacy will be removed.".to_string(),
            confidence: 0.92,
            source_refs: vec![sp_del[0].source_ref.clone()],
            metadata: Metadata::new(),
            cluster_tags: vec![],
        })
        .unwrap();
    let mem_unused = store
        .create_derived_memory(CreateDerivedMemoryRequest {
            bucket: "default".to_string(),
            kind: "summary".to_string(),
            text: "Quantum flamingo telemetry calibration constant 42.".to_string(),
            confidence: 0.92,
            source_refs: vec![sp_unu[0].source_ref.clone()],
            metadata: Metadata::new(),
            cluster_tags: vec![],
        })
        .unwrap();

    // 1. Update doc_update.md -> dependent Tier 1 memory becomes stale & SUPERSEDED_BY edge created
    let v2 = store
        .put_object(
            "default",
            "doc_update.md",
            b"# Billing Policy\n\nInvoices are settled within 15 days via wire transfer.",
            Metadata::new(),
            true,
        )
        .unwrap();
    let lineage = store.get_lineage(Some("default"), &mem_upd.memory_id).unwrap();
    assert!(lineage.stale);
    assert!(lineage.derived_from.iter().any(|e| e.kind == EdgeKind::DerivedFrom));
    assert!(lineage
        .superseded_by
        .iter()
        .any(|e| e.from_id == v1.version_id && e.to_id == v2.version_id));

    // Active recall must NOT serve the stale Tier 1 memory; it escalates to Tier 2 v2
    let resp = store
        .recall(RecallOptions {
            query: "Invoices settled days ACH wire".to_string(),
            bucket: "default".to_string(),
            tier_policy: TierPolicy::DerivedThenIngested,
            hydrate_evidence: true,
            ..Default::default()
        })
        .unwrap();
    assert!(resp.escalated);
    assert_eq!(resp.served_tier, MemoryTier::Ingested);
    assert!(resp.hits[0].evidence.as_ref().unwrap().contains("15 days"));

    // 2. Delete doc_delete.md -> dependent Tier 1 memory marked stale while CAS stays intact
    let (deleted_vid, stale_count) = store.delete_object("default", "doc_delete.md").unwrap();
    assert_eq!(deleted_vid, v_del.version_id);
    assert_eq!(stale_count, 1);
    assert!(store.get_memory("default", &mem_del.memory_id).unwrap().stale);
    // Raw historical version bytes remain intact in CAS!
    let (_, raw_old) = store
        .get_object("default", "doc_delete.md", Some(&v_del.version_id))
        .unwrap();
    assert!(String::from_utf8(raw_old).unwrap().contains("/v0/legacy"));

    // 3. Drive miss streak on mem_unused (0 hits, >= 3 misses) then run retire_stale
    for q in ["unrelated query alpha", "unrelated query beta", "unrelated query gamma"] {
        let _ = store
            .recall(RecallOptions {
                query: q.to_string(),
                bucket: "default".to_string(),
                tier_policy: TierPolicy::DerivedThenIngested,
                ..Default::default()
            })
            .unwrap();
    }

    let run = store
        .ruminate(RuminationOptions {
            bucket: "default".to_string(),
            mode: RuminationMode::RetireStale,
            retire_miss_threshold: 3,
            ..Default::default()
        })
        .unwrap();
    assert!(run.retired_memory_ids.contains(&mem_upd.memory_id));
    assert!(run.retired_memory_ids.contains(&mem_del.memory_id));
    assert!(run.retired_memory_ids.contains(&mem_unused.memory_id));

    // Retired memory is excluded from Tier 1 DerivedOnly recall, while Tier 2 data stays intact
    let d_only = store
        .recall(RecallOptions {
            query: "Quantum flamingo telemetry".to_string(),
            bucket: "default".to_string(),
            tier_policy: TierPolicy::DerivedOnly,
            ..Default::default()
        })
        .unwrap();
    assert!(d_only.hits.is_empty());

    let t2_still_there = store
        .recall(RecallOptions {
            query: "Quantum flamingo telemetry".to_string(),
            bucket: "default".to_string(),
            tier_policy: TierPolicy::IngestedOnly,
            hydrate_evidence: true,
            ..Default::default()
        })
        .unwrap();
    assert!(!t2_still_there.hits.is_empty());
    assert!(store.verify().unwrap().ok);
}

#[test]
fn acceptance_4_schema_on_read_without_reingest() {
    let dir = TempDir::new().unwrap();
    let store = MemoryStore::init(dir.path()).unwrap();

    // Ingest raw incident report WITHOUT any schema registered yet
    let report = b"# Incident Report INC-402\n\nSeverity: P1\nService: payments-api\nDurationMinutes: 47\n\n## Root Cause\nConnection pool exhaustion after regional failover.\n";
    let ver = store
        .put_object(
            "default",
            "incidents/inc-402.md",
            report,
            Metadata::new(),
            true,
        )
        .unwrap();
    let initial_versions = store.stats().unwrap().version_count;

    // Register schema v2026-12 after ingestion
    let s1 = store
        .register_schema(SchemaRegistration {
            bucket: "default".to_string(),
            name: "incident_v1".to_string(),
            version: "2026-12".to_string(),
            description: Some("Basic incident projection".to_string()),
            fields: vec![
                SchemaFieldSpec {
                    name: "incident_id".to_string(),
                    field_type: "string".to_string(),
                    required: true,
                    json_path: None,
                    regex: Some(r"(INC-\d+)".to_string()),
                    section_heading: None,
                    key_prefix: None,
                    default: None,
                },
                SchemaFieldSpec {
                    name: "severity".to_string(),
                    field_type: "string".to_string(),
                    required: true,
                    json_path: None,
                    regex: None,
                    section_heading: None,
                    key_prefix: Some("Severity:".to_string()),
                    default: None,
                },
                SchemaFieldSpec {
                    name: "duration_minutes".to_string(),
                    field_type: "integer".to_string(),
                    required: true,
                    json_path: None,
                    regex: None,
                    section_heading: None,
                    key_prefix: Some("DurationMinutes:".to_string()),
                    default: None,
                },
            ],
        })
        .unwrap();

    // First query: cache miss -> projects & caches by (version_hash, schema_hash)
    let r1 = store
        .query_with_schema(SchemaQueryOptions {
            query: "incident report payments-api".to_string(),
            bucket: "default".to_string(),
            schema_name: "incident_v1".to_string(),
            schema_version: "2026-12".to_string(),
            strict: true,
            filters: BTreeMap::new(),
            top_k: 5,
        })
        .unwrap();
    assert_eq!(r1.cache_misses, 1);
    assert_eq!(r1.cache_hits, 0);
    assert_eq!(r1.rows.len(), 1);
    assert!(r1.rows[0].valid);
    assert_eq!(r1.rows[0].fields["incident_id"], "INC-402");
    assert_eq!(r1.rows[0].fields["severity"], "P1");
    assert_eq!(r1.rows[0].fields["duration_minutes"], 47);
    assert_eq!(r1.rows[0].version_id, ver.version_id);

    // Second query with same schema version: cache hit!
    let r2 = store
        .query_with_schema(SchemaQueryOptions {
            query: "incident report payments-api".to_string(),
            bucket: "default".to_string(),
            schema_name: "incident_v1".to_string(),
            schema_version: "2026-12".to_string(),
            strict: true,
            filters: BTreeMap::new(),
            top_k: 5,
        })
        .unwrap();
    assert_eq!(r2.cache_hits, 1);
    assert_eq!(r2.cache_misses, 0);
    assert!(r2.rows[0].cache_hit);

    // Register a NEW schema version (2026-13) adding `service` field WITHOUT re-ingesting object
    let s2 = store
        .register_schema(SchemaRegistration {
            bucket: "default".to_string(),
            name: "incident_v1".to_string(),
            version: "2026-13".to_string(),
            description: Some("Extended schema with service".to_string()),
            fields: vec![
                SchemaFieldSpec {
                    name: "incident_id".to_string(),
                    field_type: "string".to_string(),
                    required: true,
                    json_path: None,
                    regex: Some(r"(INC-\d+)".to_string()),
                    section_heading: None,
                    key_prefix: None,
                    default: None,
                },
                SchemaFieldSpec {
                    name: "service".to_string(),
                    field_type: "string".to_string(),
                    required: true,
                    json_path: None,
                    regex: None,
                    section_heading: None,
                    key_prefix: Some("Service:".to_string()),
                    default: None,
                },
            ],
        })
        .unwrap();
    assert_ne!(s1.schema_hash, s2.schema_hash);

    let r3 = store
        .query_with_schema(SchemaQueryOptions {
            query: "incident report payments-api".to_string(),
            bucket: "default".to_string(),
            schema_name: "incident_v1".to_string(),
            schema_version: "2026-13".to_string(),
            strict: true,
            filters: BTreeMap::new(),
            top_k: 5,
        })
        .unwrap();
    assert_eq!(r3.cache_misses, 1);
    assert_eq!(r3.rows[0].fields["service"], "payments-api");
    // Confirmed: zero re-ingest occurred
    assert_eq!(store.stats().unwrap().version_count, initial_versions);
}

#[test]
fn acceptance_5_rumination_and_deterministic_replay_diff() {
    let dir = TempDir::new().unwrap();
    let store = MemoryStore::init(dir.path()).unwrap();
    assert_eq!(store.current_epoch().unwrap(), 1);

    let mut m_mem = Metadata::new();
    m_mem.insert("domain".to_string(), "memory".to_string());
    let mut m_srv = Metadata::new();
    m_srv.insert("domain".to_string(), "server".to_string());

    store
        .put_object(
            "default",
            "docs/memory.md",
            b"# Escalation Rules\n\nTier 1 derived memory escalates to Tier 2 spans whenever confidence drops below min_confidence or stale flags trigger.",
            m_mem.clone(),
            true,
        )
        .unwrap();
    store
        .put_object(
            "default",
            "docs/server.md",
            b"# Writer Actor\n\nThe axum server uses a serialized mpsc writer actor so concurrent clients never collide on database locks.",
            m_srv.clone(),
            true,
        )
        .unwrap();

    // Run repeated queries at epoch 1 with replay logging enabled
    for _ in 0..2 {
        let r = store
            .recall(RecallOptions {
                query: "how does tier 1 escalate to tier 2 when confidence drops?".to_string(),
                bucket: "default".to_string(),
                filters: m_mem.clone(),
                tier_policy: TierPolicy::DerivedThenIngested,
                min_confidence: 0.75,
                top_k: 4,
                log_replay: true,
                ..Default::default()
            })
            .unwrap();
        assert_eq!(r.epoch, 1);
        assert!(r.escalated);
        assert_eq!(r.served_tier, MemoryTier::Ingested);
    }

    // Export replay suite to disk
    let suite_path = dir.path().join("suite.jsonl");
    let recorded = store.record_replay_suite(Some("default"), &suite_path).unwrap();
    assert_eq!(recorded, 1);

    // Run rumination consolidation & pruning pass -> epoch 2
    let run = store
        .ruminate(RuminationOptions {
            bucket: "default".to_string(),
            mode: RuminationMode::ConsolidateAndPrune,
            max_candidates: 100,
            min_hits_to_consolidate: 2,
            ..Default::default()
        })
        .unwrap();
    assert_eq!(run.parent_epoch, 1);
    assert_eq!(run.epoch, 2);
    assert!(run.consolidated_memories >= 1);
    assert!(run.clusters_updated >= 2);

    // Deterministic replay_diff(1, 2)
    let diff = store
        .replay_diff(run.parent_epoch, run.epoch, Some("default"), None)
        .unwrap();
    assert_eq!(diff.baseline_epoch, 1);
    assert_eq!(diff.target_epoch, 2);
    assert_eq!(diff.total_queries, 1);
    assert_eq!(diff.baseline_escalation_rate, 1.0);
    assert_eq!(diff.target_escalation_rate, 0.0);
    assert_eq!(diff.baseline_tier1_hit_rate, 0.0);
    assert_eq!(diff.target_tier1_hit_rate, 1.0);
    assert!(diff.all_citations_preserved);
    assert_eq!(diff.query_diffs[0].baseline_tier, MemoryTier::Ingested);
    assert_eq!(diff.query_diffs[0].target_tier, MemoryTier::Derived);
    assert!(!diff.query_diffs[0].target_source_refs.is_empty());

    // Verify determinism: re-running replay_diff gives identical structural output
    let loaded_suite = MemoryStore::load_replay_suite(&suite_path).unwrap();
    let diff2 = store
        .replay_diff(1, 2, Some("default"), Some(&loaded_suite))
        .unwrap();
    assert_eq!(diff2.baseline_escalation_rate, diff.baseline_escalation_rate);
    assert_eq!(diff2.target_escalation_rate, diff.target_escalation_rate);
    assert_eq!(diff2.query_diffs[0].gained_ids, diff.query_diffs[0].gained_ids);
}

#[test]
fn agent_get_more_graph_edges_and_epoch_snapshots() {
    let dir = TempDir::new().unwrap();
    let store = MemoryStore::init(dir.path()).unwrap();

    let mut meta_mem = Metadata::new();
    meta_mem.insert("domain".to_string(), "memory".to_string());
    let mut meta_bill = Metadata::new();
    meta_bill.insert("domain".to_string(), "billing".to_string());

    // Multi-span document for expand_span testing
    let v_arch = store
        .put_object(
            "default",
            "docs/architecture.md",
            b"# Overview\n\nRuminex combines content-addressed storage with tiered retrieval.\n\n## Tier 1 Escalation\n\nTier 1 derived memory escalates to Tier 2 spans when confidence drops below min_confidence.\n\n## Grounding Proof\n\nEvery derived summary holds exact byte_start and byte_end SourceRef citations.\n",
            meta_mem.clone(),
            true,
        )
        .unwrap();
    let spans = store.get_spans("default", "docs/architecture.md", None).unwrap();
    assert!(spans.len() >= 3, "expected at least 3 markdown sections");

    let expanded = store
        .expand_span("default", "docs/architecture.md", &v_arch.version_id, &spans[1].span_id, 1, 1)
        .unwrap();
    assert_eq!(expanded.spans.len(), 3);
    assert!(!expanded.spans[0].is_target);
    assert!(expanded.spans[1].is_target);
    assert!(!expanded.spans[2].is_target);
    assert!(expanded.spans[1].text.contains("escalates to Tier 2"));

    // Related memory doc + billing doc to test RELATES_TO and REFINED_BY
    store
        .put_object(
            "default",
            "docs/escalation-runbook.md",
            b"# Escalation Runbook\n\nWhen Tier 1 derived memory confidence drops below min_confidence, escalate to Tier 2 spans and verify SourceRef citations.\n",
            meta_mem.clone(),
            true,
        )
        .unwrap();
    store
        .put_object(
            "default",
            "policies/billing.md",
            b"# Billing Policy\n\nEnterprise billing refund window is 30 days for unused credits.\n",
            meta_bill.clone(),
            true,
        )
        .unwrap();

    let objs = store.list_objects("default").unwrap();
    assert_eq!(objs.len(), 3);

    // Hit all 3 docs twice so epoch 2 consolidates them and builds RELATES_TO
    for _ in 0..2 {
        store
            .recall(RecallOptions {
                query: "Tier 1 derived memory escalates to Tier 2 confidence drops".to_string(),
                bucket: "default".to_string(),
                filters: meta_mem.clone(),
                tier_policy: TierPolicy::DerivedThenIngested,
                top_k: 4,
                ..Default::default()
            })
            .unwrap();
        store
            .recall(RecallOptions {
                query: "Enterprise billing refund window unused credits".to_string(),
                bucket: "default".to_string(),
                filters: meta_bill.clone(),
                tier_policy: TierPolicy::DerivedThenIngested,
                top_k: 4,
                ..Default::default()
            })
            .unwrap();
    }

    let run2 = store
        .ruminate(RuminationOptions {
            bucket: "default".to_string(),
            mode: RuminationMode::ConsolidateAndPrune,
            min_hits_to_consolidate: 2,
            ..Default::default()
        })
        .unwrap();
    assert_eq!(run2.epoch, 2);
    assert!(run2.consolidated_memories >= 2);

    // Update billing doc -> old billing Tier 1 memory becomes stale; re-query twice -> epoch 3 creates REFINED_BY edge
    store
        .put_object(
            "default",
            "policies/billing.md",
            b"# Billing Policy v2\n\nEnterprise billing refund window is now 60 days for unused credits after policy revision.\n",
            meta_bill.clone(),
            true,
        )
        .unwrap();
    for _ in 0..2 {
        store
            .recall(RecallOptions {
                query: "Enterprise billing refund window unused credits policy revision".to_string(),
                bucket: "default".to_string(),
                filters: meta_bill.clone(),
                tier_policy: TierPolicy::DerivedThenIngested,
                top_k: 4,
                ..Default::default()
            })
            .unwrap();
    }
    let run3 = store
        .ruminate(RuminationOptions {
            bucket: "default".to_string(),
            mode: RuminationMode::ConsolidateAndPrune,
            min_hits_to_consolidate: 2,
            ..Default::default()
        })
        .unwrap();
    assert_eq!(run3.epoch, 3);

    // Verify graph has DERIVED_FROM and REFINED_BY (and neighbors works)
    let graph = store.get_bucket_graph("default").unwrap();
    assert_eq!(graph.epoch, 3);
    assert!(graph.edges.iter().any(|e| e.kind == EdgeKind::DerivedFrom));
    assert!(graph.edges.iter().any(|e| e.kind == EdgeKind::RefinedBy));

    let refined_edge = graph.edges.iter().find(|e| e.kind == EdgeKind::RefinedBy).unwrap();
    let nb = store.neighbors("default", &refined_edge.from_id, 12).unwrap();
    assert!(nb.neighbors.iter().any(|n| n.edge_kind == EdgeKind::RefinedBy && n.node_id == refined_edge.to_id));

    // Verify epoch snapshots across e1, e2, e3
    let snap1 = store.get_epoch_snapshot("default", 1).unwrap();
    let snap2 = store.get_epoch_snapshot("default", 2).unwrap();
    let snap3 = store.get_epoch_snapshot("default", 3).unwrap();
    assert_eq!(snap1.tier1_active, 0);
    assert!(snap2.tier1_active >= 2);
    assert!(snap3.tier1_stale >= 1);
    assert!(snap3.tier2_bytes > 0);
    assert!(snap3.tier1_bytes > 0);

    let stats = store.stats().unwrap();
    assert!(stats.tier1_bytes > 0);
    assert!(stats.tier2_bytes > 0);

    // Verify .env loading for Knowledge Extractor inside store root
    std::fs::write(
        dir.path().join(".env"),
        "RUMINEX_EXTRACTOR_KIND=openai_compatible\nRUMINEX_EXTRACTOR_BASE_URL=http://127.0.0.1:11434/v1\nRUMINEX_EXTRACTOR_MODEL=llama3.2\n",
    )
    .unwrap();
    let ext = store.extractor_info().unwrap();
    assert_eq!(ext.name, "llm:llama3.2");
    assert_eq!(ext.source, ".env");

    let chunks = store.list_chunks("default", 100).unwrap();
    assert!(chunks.len() >= 4);
}

#[test]
fn atomic_statements_dedup_reinforce_and_supersedes() {
    let dir = TempDir::new().unwrap();
    let store = MemoryStore::init(dir.path()).unwrap();

    let mut meta = Metadata::new();
    meta.insert("domain".to_string(), "storage".to_string());

    // Doc 1 with two distinct atomic claims
    store
        .put_object(
            "default",
            "docs/cas-a.md",
            b"# CAS Integrity\n\nAll raw chunks are verified with blake3 checksums inside append-only pack segments.\n\nTail recovery uses redb committed high-water offsets after SIGKILL crashes.\n",
            meta.clone(),
            true,
        )
        .unwrap();

    for _ in 0..2 {
        store
            .recall(RecallOptions {
                query: "blake3 checksums append-only pack segments SIGKILL tail recovery".to_string(),
                bucket: "default".to_string(),
                filters: meta.clone(),
                ..Default::default()
            })
            .unwrap();
    }

    let run1 = store
        .distill("default", "manual", Some(2), Some(3), Some(50), false)
        .unwrap();
    assert!(
        run1.promoted_count >= 2,
        "expected multiple atomic statements extracted, got {}",
        run1.promoted_count
    );

    let mems_after_1 = store.list_memories("default", false).unwrap();
    assert!(mems_after_1.iter().all(|m| !m.statement_hash.is_empty()));
    assert!(mems_after_1.iter().any(|m| m.kind == "architecture"));

    // Doc 2 repeats the EXACT same blake3 claim -> should deduplicate & reinforce, NOT create duplicate!
    store
        .put_object(
            "default",
            "docs/cas-b.md",
            b"# Storage Audit\n\nAll raw chunks are verified with blake3 checksums inside append-only pack segments.\n",
            meta.clone(),
            true,
        )
        .unwrap();
    for _ in 0..2 {
        store
            .recall(RecallOptions {
                query: "Storage Audit blake3 checksums append-only pack segments".to_string(),
                bucket: "default".to_string(),
                filters: meta.clone(),
                tier_policy: TierPolicy::IngestedOnly,
                ..Default::default()
            })
            .unwrap();
    }

    let _run2 = store
        .distill("default", "manual", Some(2), Some(3), Some(50), false)
        .unwrap();
    let mems_after_2 = store.list_memories("default", false).unwrap();
    let reinforced = mems_after_2
        .iter()
        .find(|m| m.text.contains("blake3 checksums"))
        .expect("expected blake3 statement");
    assert!(
        reinforced.reinforcement_count >= 2,
        "expected statement reinforcement_count >= 2, got {}",
        reinforced.reinforcement_count
    );
    assert!(
        reinforced.source_refs.len() >= 2,
        "expected reinforced statement to hold >= 2 Core SourceRefs"
    );

    // Update docs/cas-a.md -> marks old statements stale, distill emits SUPERSEDES edge
    store
        .put_object(
            "default",
            "docs/cas-a.md",
            b"# CAS Integrity v2\n\nAll raw chunks are verified with streaming blake3 checksums and merkle trees.\n",
            meta.clone(),
            true,
        )
        .unwrap();
    for _ in 0..2 {
        store
            .recall(RecallOptions {
                query: "streaming blake3 checksums merkle trees".to_string(),
                bucket: "default".to_string(),
                filters: meta.clone(),
                ..Default::default()
            })
            .unwrap();
    }
    let _run3 = store
        .distill("default", "manual", Some(2), Some(3), Some(50), false)
        .unwrap();
    let graph = store.get_bucket_graph("default").unwrap();
    assert!(
        graph.edges.iter().any(|e| e.kind == EdgeKind::Supersedes),
        "expected SUPERSEDES edge linking newer statement to older stale statement"
    );
}

fn spawn_single_http_mock(
    response_body: String,
) -> (
    String,
    std::sync::mpsc::Receiver<String>,
    std::thread::JoinHandle<()>,
) {
    use std::io::{Read, Write};
    use std::net::TcpListener;

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let (tx, rx) = std::sync::mpsc::channel();

    let handle = std::thread::spawn(move || {
        if let Ok((mut stream, _)) = listener.accept() {
            let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(3)));
            let mut raw = Vec::new();
            let mut buf = [0u8; 4096];
            loop {
                match stream.read(&mut buf) {
                    Ok(0) => break,
                    Ok(n) => {
                        raw.extend_from_slice(&buf[..n]);
                        let s = String::from_utf8_lossy(&raw);
                        if let Some(hdr_end) = s.find("\r\n\r\n") {
                            let headers = &s[..hdr_end];
                            let content_len: usize = headers
                                .lines()
                                .find_map(|l| {
                                    let (k, v) = l.split_once(':')?;
                                    if k.eq_ignore_ascii_case("content-length") {
                                        v.trim().parse().ok()
                                    } else {
                                        None
                                    }
                                })
                                .unwrap_or(0);
                            if raw.len() >= hdr_end + 4 + content_len {
                                break;
                            }
                        }
                    }
                    Err(_) => break,
                }
            }
            let _ = tx.send(String::from_utf8_lossy(&raw).into_owned());
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                response_body.len(),
                response_body
            );
            let _ = stream.write_all(resp.as_bytes());
            let _ = stream.flush();
        }
    });

    (format!("http://{addr}/v1"), rx, handle)
}

#[test]
fn ai_extractor_all_providers_and_semantic_links() {
    use ruminex_core::ExtractorConfig;

    // 1. Verify .env resolution defaults across all 5 AI providers
    let provider_cases = [
        (
            "RUMINEX_EXTRACTOR_PROVIDER=ollama\n",
            "ollama",
            "ollama:llama3.2:latest",
            "http://127.0.0.1:11434/v1",
            false,
        ),
        (
            "RUMINEX_EXTRACTOR_PROVIDER=openai\nRUMINEX_EXTRACTOR_API_KEY=sk-test\n",
            "openai",
            "openai:gpt-4o-mini",
            "https://api.openai.com/v1",
            true,
        ),
        (
            "RUMINEX_EXTRACTOR_PROVIDER=anthropic\nRUMINEX_EXTRACTOR_API_KEY=sk-ant-test\n",
            "anthropic",
            "anthropic:claude-3-5-haiku-latest",
            "https://api.anthropic.com/v1",
            true,
        ),
        (
            "RUMINEX_EXTRACTOR_PROVIDER=gemini\nRUMINEX_EXTRACTOR_API_KEY=AIza-test\n",
            "gemini",
            "gemini:gemini-2.5-flash",
            "https://generativelanguage.googleapis.com/v1beta/openai",
            true,
        ),
        (
            "RUMINEX_EXTRACTOR_PROVIDER=openai_compatible\nRUMINEX_EXTRACTOR_BASE_URL=http://localhost:8000/v1\nRUMINEX_EXTRACTOR_MODEL=qwen2.5\n",
            "openai_compatible",
            "llm:qwen2.5",
            "http://localhost:8000/v1",
            false,
        ),
    ];
    for (dotenv, exp_kind, exp_name, exp_url, exp_key) in provider_cases {
        let d = TempDir::new().unwrap();
        std::fs::write(d.path().join(".env"), dotenv).unwrap();
        let (cfg, src) = ExtractorConfig::from_env_and_dotenv(d.path()).unwrap();
        let info = cfg.to_info_with_source(&src);
        assert_eq!(info.kind, exp_kind);
        assert_eq!(info.name, exp_name);
        assert_eq!(info.base_url.as_deref(), Some(exp_url));
        assert_eq!(info.has_api_key, exp_key);
    }

    // 2. End-to-end OpenAI/Ollama/Gemini /chat/completions protocol + AI supersedes_ids & relates_to_ids
    let dir = TempDir::new().unwrap();
    let store = MemoryStore::init(dir.path()).unwrap();

    let v_old = store
        .put_object(
            "default",
            "policies/refund-v1.md",
            b"# Refund Policy v1\n\nEnterprise storage credit refunds expire after 30 days.",
            Metadata::new(),
            true,
        )
        .unwrap();
    let sp_old = store
        .get_spans("default", "policies/refund-v1.md", Some(&v_old.version_id))
        .unwrap();
    let old_mem = store
        .create_derived_memory(CreateDerivedMemoryRequest {
            bucket: "default".to_string(),
            kind: "policy".to_string(),
            text: "Enterprise storage credit refunds expire after 30 days.".to_string(),
            confidence: 0.90,
            source_refs: vec![sp_old[0].source_ref.clone()],
            metadata: Metadata::new(),
            cluster_tags: vec!["billing".to_string()],
        })
        .unwrap();

    let v_rel = store
        .put_object(
            "default",
            "docs/finance-sla.md",
            b"# Finance Reconciliation SLA\n\nProrated invoice adjustments process within 24 hours.",
            Metadata::new(),
            true,
        )
        .unwrap();
    let sp_rel = store
        .get_spans("default", "docs/finance-sla.md", Some(&v_rel.version_id))
        .unwrap();
    let rel_mem = store
        .create_derived_memory(CreateDerivedMemoryRequest {
            bucket: "default".to_string(),
            kind: "procedure".to_string(),
            text: "Prorated invoice adjustments process within 24 hours.".to_string(),
            confidence: 0.90,
            source_refs: vec![sp_rel[0].source_ref.clone()],
            metadata: Metadata::new(),
            cluster_tags: vec!["billing".to_string()],
        })
        .unwrap();

    // Ingest new policy document and heat it up via recall
    store
        .put_object(
            "default",
            "policies/refund-v2.md",
            b"# Refund Policy v2\n\nEnterprise customers receive a 60-day refund window for unused storage credits with prorated reconciliation.",
            Metadata::new(),
            true,
        )
        .unwrap();
    for _ in 0..2 {
        store
            .recall(RecallOptions {
                query: "60-day refund window unused storage credits prorated reconciliation".to_string(),
                bucket: "default".to_string(),
                tier_policy: TierPolicy::IngestedOnly,
                ..Default::default()
            })
            .unwrap();
    }

    let openai_payload = serde_json::json!({
        "choices": [{
            "message": {
                "content": serde_json::json!({
                    "statements": [{
                        "title": "60-Day Enterprise Refund Window",
                        "statement": "Enterprise customers have a 60-day refund window for unused storage credits with prorated reconciliation.",
                        "kind": "policy",
                        "entities": ["Enterprise", "storage credits"],
                        "topics": ["billing", "refund"],
                        "source_index": 0,
                        "supersedes_ids": [old_mem.memory_id],
                        "relates_to_ids": [rel_mem.memory_id]
                    }]
                }).to_string()
            }
        }]
    })
    .to_string();

    let (mock_url, rx_openai, h_openai) = spawn_single_http_mock(openai_payload);
    std::fs::write(
        dir.path().join(".env"),
        format!(
            "RUMINEX_EXTRACTOR_PROVIDER=openai\nRUMINEX_EXTRACTOR_BASE_URL={mock_url}\nRUMINEX_EXTRACTOR_MODEL=gpt-4o-mini\nRUMINEX_EXTRACTOR_API_KEY=sk-mock-key\n"
        ),
    )
    .unwrap();

    let run = store
        .distill("default", "manual", Some(2), Some(3), Some(50), false)
        .unwrap();
    assert_eq!(run.extractor, "openai:gpt-4o-mini");
    assert!(run.promoted_count >= 1);

    let captured_openai = rx_openai.recv().unwrap();
    h_openai.join().unwrap();
    assert!(captured_openai.contains("POST /v1/chat/completions"));
    assert!(captured_openai.to_ascii_lowercase().contains("authorization: bearer sk-mock-key"));
    assert!(captured_openai.contains("\"json_object\""));

    let mems = store.list_memories("default", true).unwrap();
    let new_stmt = mems
        .iter()
        .find(|m| m.title == "60-Day Enterprise Refund Window")
        .expect("expected AI-derived statement");
    assert_eq!(new_stmt.extractor, "openai:gpt-4o-mini");
    assert_eq!(new_stmt.kind, "policy");

    let old_after = store.get_memory("default", &old_mem.memory_id).unwrap();
    assert!(old_after.stale, "AI supersedes_ids must mark older conflicting statement stale");

    let graph = store.get_bucket_graph("default").unwrap();
    assert!(graph.edges.iter().any(|e| {
        e.kind == EdgeKind::Supersedes
            && e.from_id == new_stmt.memory_id
            && e.to_id == old_mem.memory_id
            && e.metadata.get("reason").map(|s| s.as_str()) == Some("ai_supersedes")
    }));
    assert!(graph.edges.iter().any(|e| {
        e.kind == EdgeKind::RelatesTo
            && ((e.from_id == new_stmt.memory_id && e.to_id == rel_mem.memory_id)
                || (e.from_id == rel_mem.memory_id && e.to_id == new_stmt.memory_id))
            && e.metadata.get("reason").map(|s| s.as_str()) == Some("ai_semantic_link")
    }));

    // 3. End-to-end Anthropic native /v1/messages protocol verification
    let dir_ant = TempDir::new().unwrap();
    let store_ant = MemoryStore::init(dir_ant.path()).unwrap();
    store_ant
        .put_object(
            "default",
            "incidents/inc-900.md",
            b"# INC-900\n\nPayments gateway hit 503 timeouts when connection pool saturated at 64 sockets.",
            Metadata::new(),
            true,
        )
        .unwrap();
    for _ in 0..2 {
        store_ant
            .recall(RecallOptions {
                query: "INC-900 payments gateway 503 timeouts connection pool 64 sockets".to_string(),
                bucket: "default".to_string(),
                tier_policy: TierPolicy::IngestedOnly,
                ..Default::default()
            })
            .unwrap();
    }

    let anthropic_payload = serde_json::json!({
        "content": [{
            "type": "text",
            "text": serde_json::json!({
                "statements": [{
                    "title": "INC-900 Pool Saturation",
                    "statement": "INC-900 caused 503 timeouts on the payments gateway when its connection pool saturated at 64 sockets.",
                    "kind": "incident",
                    "entities": ["INC-900", "payments gateway"],
                    "topics": ["incident", "pool"],
                    "source_index": 0,
                    "supersedes_ids": [],
                    "relates_to_ids": []
                }]
            }).to_string()
        }]
    })
    .to_string();

    let (ant_url, rx_ant, h_ant) = spawn_single_http_mock(anthropic_payload);
    std::fs::write(
        dir_ant.path().join(".env"),
        format!(
            "RUMINEX_EXTRACTOR_PROVIDER=anthropic\nRUMINEX_EXTRACTOR_BASE_URL={ant_url}\nRUMINEX_EXTRACTOR_MODEL=claude-3-5-haiku-latest\nRUMINEX_EXTRACTOR_API_KEY=sk-ant-mock\n"
        ),
    )
    .unwrap();

    let run_ant = store_ant
        .distill("default", "manual", Some(2), Some(3), Some(50), false)
        .unwrap();
    assert_eq!(run_ant.extractor, "anthropic:claude-3-5-haiku-latest");
    assert_eq!(run_ant.promoted_count, 1);

    let captured_ant = rx_ant.recv().unwrap();
    h_ant.join().unwrap();
    assert!(captured_ant.contains("POST /v1/messages"));
    assert!(captured_ant.to_ascii_lowercase().contains("x-api-key: sk-ant-mock"));
    assert!(captured_ant.to_ascii_lowercase().contains("anthropic-version: 2023-06-01"));

    let ant_mems = store_ant.list_memories("default", false).unwrap();
    assert_eq!(ant_mems[0].title, "INC-900 Pool Saturation");
    assert_eq!(ant_mems[0].extractor, "anthropic:claude-3-5-haiku-latest");
}

#[test]
fn blended_search_dedup_k10_and_nearest_neighbor_distill() {
    use std::collections::HashSet;

    assert_eq!(RecallOptions::default().top_k, 10);

    let dir = TempDir::new().unwrap();
    let store = MemoryStore::init(dir.path()).unwrap();

    // 1. Ingest doc A and demand it twice so ONLY doc A has hit_count >= 2
    store
        .put_object(
            "default",
            "docs/pool-a.md",
            b"# Pool Exhaustion\n\nPayments API connection pool exhaustion at 64 sockets causes elevated 503 errors during regional failover.",
            Metadata::new(),
            true,
        )
        .unwrap();
    for _ in 0..2 {
        store
            .recall(RecallOptions {
                query: "Payments API connection pool exhaustion 64 sockets 503 failover".to_string(),
                bucket: "default".to_string(),
                tier_policy: TierPolicy::IngestedOnly,
                ..Default::default()
            })
            .unwrap();
    }

    // 2. Now ingest closely related doc B (0 hits!) and unrelated cold doc C (0 hits!)
    store
        .put_object(
            "default",
            "docs/pool-b.md",
            b"# Pool Failover Mitigation\n\nRaising Payments API connection pool size to 256 sockets prevents 503 exhaustion during regional failover.",
            Metadata::new(),
            true,
        )
        .unwrap();
    store
        .put_object(
            "default",
            "docs/coffee.md",
            b"# Espresso Calibration\n\nEspresso extraction temperature is 93 celsius at 9 bar pressure.",
            Metadata::new(),
            true,
        )
        .unwrap();

    // 3. Distill: demanding doc A must automatically pull nearest-neighbor doc B, NOT unrelated doc C!
    let run = store
        .distill("default", "manual", Some(2), Some(3), Some(50), false)
        .unwrap();
    assert!(run.promoted_count >= 1);

    let mems = store.list_memories("default", false).unwrap();
    let distilled_keys: HashSet<&str> = mems
        .iter()
        .flat_map(|m| m.source_refs.iter().map(|sr| sr.key.as_str()))
        .collect();
    assert!(
        distilled_keys.contains("docs/pool-a.md"),
        "expected demanded docs/pool-a.md to be distilled"
    );
    assert!(
        distilled_keys.contains("docs/pool-b.md"),
        "expected nearest-neighbor docs/pool-b.md (0 hits) to be pulled into Distill, got {:?}",
        distilled_keys
    );
    assert!(
        !distilled_keys.contains("docs/coffee.md"),
        "unrelated cold docs/coffee.md must NOT be distilled"
    );

    // 4. Ingest an undistilled doc D on the same topic, then run Blended recall (default k=10)
    store
        .put_object(
            "default",
            "docs/pool-alert.md",
            b"# Pool Alert Threshold\n\nPagerDuty alerts trigger when Payments API connection pool utilization exceeds 200 active sockets.",
            Metadata::new(),
            true,
        )
        .unwrap();

    let blended = store
        .recall(RecallOptions {
            query: "Payments API connection pool sockets 503 alerts failover".to_string(),
            bucket: "default".to_string(),
            tier_policy: TierPolicy::Blended,
            hydrate_evidence: true,
            ..Default::default()
        })
        .unwrap();

    assert!(blended.hits.len() <= 10);
    assert!(
        blended.hits.iter().any(|h| h.tier == MemoryTier::Derived),
        "Blended search must include matching Derived statements"
    );
    assert!(
        blended.hits.iter().any(|h| {
            h.tier == MemoryTier::Ingested
                && h.source_refs.iter().any(|sr| sr.key == "docs/pool-alert.md")
        }),
        "Blended search must include undistilled Core chunk docs/pool-alert.md"
    );

    // Verify strict descending accuracy ordering
    for pair in blended.hits.windows(2) {
        assert!(
            pair[0].score >= pair[1].score,
            "Blended hits must be sorted by accuracy descending: {} < {}",
            pair[0].score,
            pair[1].score
        );
    }

    // Verify matched-statement Core chunk dedup: ZERO Core hits whose span_id is cited by a matched Derived hit
    let matched_derived_span_ids: HashSet<&str> = blended
        .hits
        .iter()
        .filter(|h| h.tier == MemoryTier::Derived)
        .flat_map(|h| h.source_refs.iter().map(|sr| sr.span_id.as_str()))
        .collect();
    assert!(!matched_derived_span_ids.is_empty());
    for core_hit in blended.hits.iter().filter(|h| h.tier == MemoryTier::Ingested) {
        assert!(
            !matched_derived_span_ids.contains(core_hit.id.as_str()),
            "Core chunk {} must be deduped because its Derived statement matched",
            core_hit.id
        );
    }

    // Verify configurable k limit
    let top2 = store
        .recall(RecallOptions {
            query: "Payments API connection pool sockets 503 alerts failover".to_string(),
            bucket: "default".to_string(),
            tier_policy: TierPolicy::Blended,
            top_k: 2,
            ..Default::default()
        })
        .unwrap();
    assert_eq!(top2.hits.len(), 2);

    // Verify unrelated Core chunk still surfaces when no Derived statement matches it
    let coffee = store
        .recall(RecallOptions {
            query: "espresso extraction temperature 93 celsius".to_string(),
            bucket: "default".to_string(),
            tier_policy: TierPolicy::Blended,
            ..Default::default()
        })
        .unwrap();
    assert!(coffee.hits.iter().any(|h| {
        h.tier == MemoryTier::Ingested && h.source_refs.iter().any(|sr| sr.key == "docs/coffee.md")
    }));
}

#[test]
fn wave2_hnsw_code_chunker_episodes_bitemporal_pin_preview_and_snapshots() {
    use ruminex_core::{
        vectors::BucketVectorStore, EpisodeTurn, PutEpisodeRequest, UpdateDerivedMemoryRequest,
    };

    let dir = TempDir::new().unwrap();
    let store = MemoryStore::init(dir.path()).unwrap();

    // 1. Code-aware structural chunking, HTML sections, and CSV row-group chunking
    let v_rs = store
        .put_object(
            "default",
            "src/auth.rs",
            b"pub struct TokenCache {\n    ttl_secs: u64,\n}\n\npub fn validate_jwt(token: &str) -> bool {\n    !token.is_empty()\n}\n",
            Metadata::new(),
            true,
        )
        .unwrap();
    let rs_spans = store
        .get_spans("default", "src/auth.rs", Some(&v_rs.version_id))
        .unwrap();
    assert!(rs_spans.len() >= 2, "expected Rust struct & fn split");
    assert!(rs_spans
        .iter()
        .any(|s| s.section.as_deref().unwrap_or("").contains("validate_jwt")));

    let v_html = store
        .put_object(
            "default",
            "docs/guide.html",
            b"<h1>Architecture</h1>\n<p>Ruminex separates Derived and Core.</p>\n<h2>Grounding</h2>\n<p>Exact byte offsets verify claims.</p>\n",
            Metadata::new(),
            true,
        )
        .unwrap();
    let html_spans = store
        .get_spans("default", "docs/guide.html", Some(&v_html.version_id))
        .unwrap();
    assert_eq!(html_spans.len(), 2);

    let v_csv = store
        .put_object(
            "default",
            "data/slas.csv",
            b"service,tier,p99_ms\npayments-api,P1,120\nsearch-indexer,P2,250\n",
            Metadata::new(),
            true,
        )
        .unwrap();
    let csv_spans = store
        .get_spans("default", "data/slas.csv", Some(&v_csv.version_id))
        .unwrap();
    assert!(csv_spans[0]
        .section
        .as_deref()
        .unwrap_or("")
        .starts_with("CSV:"));

    // 2. Pure-Rust HNSW/NSW ANN search over >256 vectors
    let vdir = TempDir::new().unwrap();
    let mut vs = BucketVectorStore::open(vdir.path(), "bench", 32).unwrap();
    let mut batch = Vec::new();
    for i in 0..300usize {
        let mut v = vec![0.0f32; 32];
        v[i % 32] = 1.0;
        v[(i * 7) % 32] += 0.25;
        let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        for x in &mut v {
            *x /= norm;
        }
        batch.push(v);
    }
    vs.append_batch(&batch).unwrap();
    let ann = vs.search_ann(&batch[42], 5, 48).unwrap();
    assert!(!ann.is_empty());
    assert!(ann[0].1 >= 0.99, "expected near-exact match from HNSW/NSW");

    // 3. Episodic session API + auto_distill + immortal pin lock + inline edit + bi-temporal as_of_ms
    let ep = store
        .put_episode(PutEpisodeRequest {
            bucket: "default".to_string(),
            session_id: "sess-101".to_string(),
            agent_id: Some("sre-agent".to_string()),
            user_id: Some("alice".to_string()),
            turns: vec![
                EpisodeTurn {
                    role: "user".to_string(),
                    content: "What is our P1 incident acknowledgement SLA?".to_string(),
                    ts_ms: None,
                },
                EpisodeTurn {
                    role: "assistant".to_string(),
                    content: "All P1 production incidents must be acknowledged within 5 minutes by the on-call SRE.".to_string(),
                    ts_ms: None,
                },
            ],
            auto_distill: true,
        })
        .unwrap();
    assert!(ep.distilled.is_some());
    let mems = store.list_memories("default", false).unwrap();
    assert!(!mems.is_empty());
    let mid = mems[0].memory_id.clone();

    let edited = store
        .update_memory(
            "default",
            &mid,
            UpdateDerivedMemoryRequest {
                title: Some("P1 On-Call SLA".to_string()),
                text: Some("All P1 incidents require SRE acknowledgement within 5 minutes.".to_string()),
                kind: Some("policy".to_string()),
                pinned: Some(true),
                valid_until_ms: Some(chrono::Utc::now().timestamp_millis() + 60_000),
            },
        )
        .unwrap();
    assert!(edited.pinned);
    assert_eq!(edited.title, "P1 On-Call SLA");
    assert_eq!(edited.vitality, 1.0);

    // Bi-temporal query far in the future excludes expired statement
    let future = store
        .recall(RecallOptions {
            query: "P1 SRE acknowledgement 5 minutes".to_string(),
            bucket: "default".to_string(),
            tier_policy: TierPolicy::DerivedOnly,
            as_of_ms: Some(chrono::Utc::now().timestamp_millis() + 9_999_999),
            ..Default::default()
        })
        .unwrap();
    assert!(
        !future.hits.iter().any(|h| h.id == mid),
        "expired statement {mid} must be excluded by bi-temporal as_of_ms filter"
    );

    // Dry-run Distill preview & Compact report
    let preview = store.preview_distill("default", Some(1), Some(20)).unwrap();
    assert_eq!(preview.bucket, "default");
    let compact = store.compact().unwrap();
    assert!(compact.live_chunks >= 1);

    // 4. Portable .rmx snapshot export & restore into a fresh store
    let rmx_path = dir.path().join("backup.rmx");
    let exp = store.export_snapshot(&rmx_path).unwrap();
    assert!(exp.objects >= 4);
    assert!(exp.memories >= 1);

    let dir2 = TempDir::new().unwrap();
    let store2 = MemoryStore::init(dir2.path()).unwrap();
    let imp = store2.import_snapshot(&rmx_path).unwrap();
    assert_eq!(imp.objects, exp.objects);
    assert!(store2.verify().unwrap().ok);
}

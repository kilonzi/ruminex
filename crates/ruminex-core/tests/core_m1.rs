use std::collections::BTreeMap;
use std::fs::OpenOptions;
use std::io::{Seek, SeekFrom, Write};

use ruminex_core::{IndexStatus, MemoryStore, MemoryTier, Metadata, RecallOptions, TierPolicy};
use tempfile::TempDir;

#[test]
fn cas_dedup_roundtrip_and_verify() {
    let dir = TempDir::new().unwrap();
    let store = MemoryStore::init(dir.path()).unwrap();

    // Generate a ~320KB payload (> CDC_MAX_CHUNK) so multiple chunks are always created
    let mut payload = Vec::new();
    for i in 0..5000 {
        payload.extend_from_slice(format!("line {i:04}: ruminex content-addressed chunk verification payload\n").as_bytes());
    }

    let v1 = store
        .put_object("default", "big/doc.txt", &payload, Metadata::new(), true)
        .unwrap();
    assert_eq!(v1.index_status, IndexStatus::Indexed);
    assert!(v1.span_count > 1);

    let stats_after_v1 = store.stats().unwrap();
    assert!(stats_after_v1.unique_chunk_count >= 2);
    let chunks_v1 = stats_after_v1.unique_chunk_count;

    // Put exact same content under another key: chunks should deduplicate completely
    let v2 = store
        .put_object("default", "big/copy.txt", &payload, Metadata::new(), false)
        .unwrap();
    assert_eq!(v2.index_status, IndexStatus::Pending);

    let stats_after_v2 = store.stats().unwrap();
    assert_eq!(stats_after_v2.unique_chunk_count, chunks_v1);
    assert_eq!(stats_after_v2.pending_index_count, 1);

    // Retrieve and compare byte-for-byte
    let (_, fetched) = store.get_object("default", "big/doc.txt", Some(&v1.version_id)).unwrap();
    assert_eq!(fetched, payload);

    // Index pending queue
    let indexed = store.index_pending(Some("default")).unwrap();
    assert_eq!(indexed, 1);
    let st = store.get_index_status("default", "big/copy.txt", Some(&v2.version_id)).unwrap();
    assert_eq!(st.index_status, IndexStatus::Indexed);

    let report = store.verify().unwrap();
    assert!(report.ok, "verify errors: {:?}", report.errors);
    assert_eq!(report.chunks_verified, chunks_v1);
}

#[test]
fn tail_crash_recovery_and_corruption_detection() {
    let dir = TempDir::new().unwrap();
    let original = b"# Recovery Test\n\nDurable content committed before SIGKILL.\n";

    {
        let store = MemoryStore::init(dir.path()).unwrap();
        store
            .put_object("default", "doc.md", original, Metadata::new(), true)
            .unwrap();
    }

    // Simulate a torn/partial write appended to the active pack segment (as if SIGKILL hit mid-frame)
    let seg_path = dir.path().join("cas/segments/seg_00000001.pack");
    {
        let mut f = OpenOptions::new().append(true).open(&seg_path).unwrap();
        f.write_all(b"RMXC\x99\x00\x00\x00partial_uncommitted_garbage").unwrap();
        f.sync_all().unwrap();
    }

    // Reopen must recover cleanly by truncating the torn tail
    {
        let store = MemoryStore::open(dir.path()).unwrap();
        assert!(store.recovery_summary().truncated_bytes > 0);
        let (_, bytes) = store.get_object("default", "doc.md", None).unwrap();
        assert_eq!(bytes, original);
        let report = store.verify().unwrap();
        assert!(report.ok, "unexpected verify errors: {:?}", report.errors);
    }

    // Now corrupt a byte inside the committed payload and ensure both get_object and verify catch it
    {
        let mut f = OpenOptions::new().read(true).write(true).open(&seg_path).unwrap();
        f.seek(SeekFrom::Start(42)).unwrap();
        f.write_all(&[0xFF]).unwrap();
        f.sync_all().unwrap();
    }

    {
        let store = MemoryStore::open(dir.path()).unwrap();
        assert!(store.get_object("default", "doc.md", None).is_err());
        let report = store.verify().unwrap();
        assert!(!report.ok);
    }
}

#[test]
fn markdown_spans_exact_unicode_offsets_and_binary_unsupported() {
    let dir = TempDir::new().unwrap();
    let store = MemoryStore::init(dir.path()).unwrap();

    let md = "# Architecture — Tiered Recall\n\nTier 1 stores consolidated memories with fast recall.\n\n## Escalation Policy\n\nWhen confidence is low or exactness is needed, ruminex escalates to Tier 2 spans with café & 🚀 Unicode offsets.\n";
    let ver = store
        .put_object("default", "docs/arch.md", md.as_bytes(), Metadata::new(), true)
        .unwrap();
    assert_eq!(ver.index_status, IndexStatus::Indexed);

    let spans = store.get_spans("default", "docs/arch.md", Some(&ver.version_id)).unwrap();
    assert_eq!(spans.len(), 2);

    for sp in &spans {
        let hydrated = store.hydrate_source_ref(&sp.source_ref).unwrap();
        assert_eq!(&md[sp.source_ref.byte_start..sp.source_ref.byte_end], hydrated);
        assert_eq!(md[..sp.source_ref.byte_start].chars().count(), sp.source_ref.char_start);
        assert_eq!(md[..sp.source_ref.byte_end].chars().count(), sp.source_ref.char_end);
    }

    // Binary file must be stored safely and marked Unsupported (zero silent loss)
    let bin_bytes: Vec<u8> = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A, 0x00, 0x01, 0x02];
    let bin_ver = store
        .put_object("default", "assets/logo.png", &bin_bytes, Metadata::new(), true)
        .unwrap();
    assert_eq!(bin_ver.index_status, IndexStatus::Unsupported);
    let (_, raw) = store.get_object("default", "assets/logo.png", Some(&bin_ver.version_id)).unwrap();
    assert_eq!(raw, bin_bytes);
}

#[test]
fn recall_isolation_filters_exact_and_superseding() {
    let dir = TempDir::new().unwrap();
    let store = MemoryStore::init(dir.path()).unwrap();

    let mut meta_mem = BTreeMap::new();
    meta_mem.insert("domain".to_string(), "memory".to_string());

    let mut meta_net = BTreeMap::new();
    meta_net.insert("domain".to_string(), "networking".to_string());

    store
        .put_object(
            "prod",
            "docs/memory.md",
            b"# Tiered Recall\n\nTier 1 escalates to Tier 2 when derived confidence falls below min_confidence.",
            meta_mem.clone(),
            true,
        )
        .unwrap();

    store
        .put_object(
            "prod",
            "docs/net.md",
            b"# Server Mode\n\nAxum HTTP server serializes writes using an actor channel.",
            meta_net,
            true,
        )
        .unwrap();

    // Bucket with overlapping prefix ("prod-2") must remain strictly isolated from "prod"
    store
        .put_object(
            "prod-2",
            "docs/secret.md",
            b"# Secret Tenant\n\nTier 1 escalates to Tier 2 in tenant prod-2 only.",
            meta_mem.clone(),
            true,
        )
        .unwrap();

    // 1. DerivedOnly returns 0 hits in Milestone 1
    let d_only = store
        .recall(RecallOptions {
            query: "tier 1 escalate tier 2".to_string(),
            bucket: "prod".to_string(),
            tier_policy: TierPolicy::DerivedOnly,
            ..Default::default()
        })
        .unwrap();
    assert_eq!(d_only.served_tier, MemoryTier::Derived);
    assert!(!d_only.escalated);
    assert!(d_only.hits.is_empty());

    // 2. DerivedThenIngested escalates cleanly to Tier 2 with metadata filters & evidence hydration
    let resp = store
        .recall(RecallOptions {
            query: "how does tier 1 escalate to tier 2?".to_string(),
            bucket: "prod".to_string(),
            filters: meta_mem.clone(),
            tier_policy: TierPolicy::DerivedThenIngested,
            top_k: 5,
            exact: false,
            hydrate_evidence: true,
            ..Default::default()
        })
        .unwrap();
    assert!(resp.escalated);
    assert_eq!(resp.served_tier, MemoryTier::Ingested);
    assert_eq!(resp.hits.len(), 1);
    assert_eq!(resp.hits[0].source_refs[0].bucket, "prod");
    assert_eq!(resp.hits[0].source_refs[0].key, "docs/memory.md");
    assert!(resp.hits[0].evidence.as_ref().unwrap().contains("min_confidence"));

    // 3. Exact mode scans all eligible spans without pruning
    let exact_resp = store
        .recall(RecallOptions {
            query: "actor channel".to_string(),
            bucket: "prod".to_string(),
            tier_policy: TierPolicy::IngestedOnly,
            exact: true,
            top_k: 5,
            ..Default::default()
        })
        .unwrap();
    assert!(!exact_resp.escalated);
    assert_eq!(exact_resp.candidates_pruned, 0);
    assert_eq!(exact_resp.candidates_scanned, 2);
    assert_eq!(exact_resp.hits[0].source_refs[0].key, "docs/net.md");

    // 4. Superseding version updates latest recall results while old version bytes stay intact
    let v_new = store
        .put_object(
            "prod",
            "docs/memory.md",
            b"# Tiered Recall v2\n\nUpdated architecture: escalation checks staleness and exact flags.",
            meta_mem.clone(),
            true,
        )
        .unwrap();
    let after_update = store
        .recall(RecallOptions {
            query: "escalation staleness".to_string(),
            bucket: "prod".to_string(),
            filters: meta_mem,
            tier_policy: TierPolicy::IngestedOnly,
            hydrate_evidence: true,
            ..Default::default()
        })
        .unwrap();
    assert_eq!(after_update.hits.len(), 1);
    assert_eq!(after_update.hits[0].source_refs[0].version_id, v_new.version_id);
}

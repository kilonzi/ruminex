use std::collections::BTreeMap;
use std::fs;

use ruminex_core::{
    IngestSourceRequest, JobItemStatus, JobKind, JobStatus, MemoryStore, RecallOptions,
    StorageMode, TierPolicy,
};
use tempfile::tempdir;

#[test]
fn in_place_folder_ingest_tracks_job_outcomes_and_avoids_cas_duplication() {
    let dir = tempdir().unwrap();
    let store_dir = dir.path().join("store");
    let docs_dir = dir.path().join("my_docs");
    fs::create_dir_all(docs_dir.join("policies")).unwrap();

    fs::write(
        docs_dir.join("policies/sla.md"),
        "# P1 Incident SLA\n\nAll P1 production outages require a 5-minute acknowledgement.\n",
    )
    .unwrap();
    fs::write(
        docs_dir.join("architecture.md"),
        "# Storage Reference Mode\n\nRuminex keeps files in place on disk and stores exact byte offsets.\n",
    )
    .unwrap();
    // Invalid UTF-8 binary file -> should be reported as per-document failure without aborting job
    fs::write(docs_dir.join("corrupt.bin"), [0xff, 0xfe, 0x00, 0x80]).unwrap();

    let store = MemoryStore::init(&store_dir).unwrap();
    let pack_bytes_before = store.stats().unwrap().pack_bytes_on_disk;

    // 1. First folder ingest (reference mode: keep files in place)
    let job = store
        .ingest_source(IngestSourceRequest {
            source_uri: docs_dir.to_string_lossy().to_string(),
            bucket: "default".to_string(),
            keep_in_place: true,
            include_globs: vec![],
            exclude_globs: vec![],
            metadata: BTreeMap::new(),
            index_now: true,
            max_file_bytes: None,
        })
        .unwrap();

    assert_eq!(job.kind, JobKind::Ingest);
    assert_eq!(job.status, JobStatus::Partial);
    assert_eq!(job.storage_mode, Some(StorageMode::Reference));
    assert_eq!(job.total_items, 3);
    assert_eq!(job.succeeded_count, 2);
    assert_eq!(job.unchanged_count, 0);
    assert_eq!(job.failed_count, 1);
    assert!(job.chunks_created >= 2);
    assert!(job
        .items
        .iter()
        .any(|i| i.key == "corrupt.bin" && i.status == JobItemStatus::Failed && i.error.is_some()));

    // Zero CAS pack bytes duplicated for reference-mode files!
    assert_eq!(store.stats().unwrap().pack_bytes_on_disk, pack_bytes_before);

    // 2. Reading object & Blended recall with evidence hydration read directly from original file
    let (ver, bytes) = store.get_object("default", "policies/sla.md", None).unwrap();
    assert_eq!(ver.storage_mode, StorageMode::Reference);
    assert!(ver.source_uri.as_deref().unwrap().starts_with("file://"));
    assert!(String::from_utf8(bytes).unwrap().contains("5-minute acknowledgement"));

    let recall = store
        .recall(RecallOptions {
            query: "P1 production outages acknowledgement SLA".to_string(),
            bucket: "default".to_string(),
            tier_policy: TierPolicy::Blended,
            hydrate_evidence: true,
            top_k: 5,
            ..Default::default()
        })
        .unwrap();
    assert!(!recall.hits.is_empty());
    assert!(recall.hits[0].evidence.as_deref().unwrap().contains("5-minute"));

    // 3. Re-running ingest skips unchanged files cleanly
    let job2 = store
        .ingest_source(IngestSourceRequest {
            source_uri: docs_dir.to_string_lossy().to_string(),
            bucket: "default".to_string(),
            keep_in_place: true,
            include_globs: vec![],
            exclude_globs: vec![],
            metadata: BTreeMap::new(),
            index_now: true,
            max_file_bytes: None,
        })
        .unwrap();
    assert_eq!(job2.succeeded_count, 0);
    assert_eq!(job2.unchanged_count, 2);
    assert_eq!(job2.failed_count, 1);

    // 4. Jobs ledger persists both jobs and Verify jobs too
    let _ = store.verify().unwrap();
    let all_jobs = store.list_jobs(None, 20).unwrap();
    assert!(all_jobs.len() >= 3);
    assert_eq!(store.get_job(&job.job_id).unwrap().succeeded_count, 2);
}

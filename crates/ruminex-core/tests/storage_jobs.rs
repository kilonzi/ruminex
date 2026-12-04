use std::collections::BTreeMap;
use std::fs;

use ruminex_core::{
    CreateDataSourceRequest, CreateDerivedMemoryRequest, DistillSchedule, IngestSourceRequest,
    JobItemStatus, JobKind, JobStatus, MemoryStore, RecallOptions, StorageMode, TierPolicy,
    UpdateDataSourceRequest, UpdateDerivedMemoryRequest,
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
            source_id: None,
            selected_paths: vec![],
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
            source_id: None,
            selected_paths: vec![],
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

#[test]
fn data_source_delete_reconciliation_multi_file_and_unified_schedules() {
    let dir = tempdir().unwrap();
    let store_dir = dir.path().join("store");
    let docs_dir = dir.path().join("workspace");
    fs::create_dir_all(&docs_dir).unwrap();

    let f1 = docs_dir.join("a.md");
    let f2 = docs_dir.join("b.md");
    let f3 = docs_dir.join("ignored.md");
    fs::write(&f1, "# Alpha\n\nAlpha service runs on port 8081.\n").unwrap();
    fs::write(&f2, "# Beta\n\nBeta queue retries 3 times.\n").unwrap();
    fs::write(&f3, "# Ignored\n\nNot selected.\n").unwrap();

    let store = MemoryStore::init(&store_dir).unwrap();
    assert!(store.create_bucket("eng").unwrap());
    assert!(!store.create_bucket("eng").unwrap());

    // 1. Register a multi-file source keeping files in place
    let (src, job_opt) = store
        .create_data_source(CreateDataSourceRequest {
            name: Some("Selected Docs".to_string()),
            bucket: "eng".to_string(),
            source_uri: docs_dir.to_string_lossy().to_string(),
            selected_paths: vec!["a.md".to_string(), "b.md".to_string()],
            keep_in_place: true,
            watch_enabled: true,
            include_globs: vec![],
            exclude_globs: vec![],
            metadata: BTreeMap::new(),
            sync_now: true,
        })
        .unwrap();

    let job = job_opt.unwrap();
    assert_eq!(job.succeeded_count, 2);
    assert_eq!(src.doc_count, 2);
    assert!(src.watch_enabled);
    assert_eq!(store.list_objects("eng").unwrap().len(), 2);

    // Create two Derived statements grounded in a.md: one normal, one locked (pinned)
    let spans_a = store.get_spans("eng", "a.md", None).unwrap();
    let unlocked = store
        .create_derived_memory(CreateDerivedMemoryRequest {
            bucket: "eng".to_string(),
            kind: "fact".to_string(),
            text: "Alpha runs on 8081".to_string(),
            confidence: 0.9,
            source_refs: vec![spans_a[0].source_ref.clone()],
            metadata: BTreeMap::new(),
            cluster_tags: vec![],
        })
        .unwrap();
    let locked = store
        .create_derived_memory(CreateDerivedMemoryRequest {
            bucket: "eng".to_string(),
            kind: "fact".to_string(),
            text: "Alpha critical invariant".to_string(),
            confidence: 0.95,
            source_refs: vec![spans_a[0].source_ref.clone()],
            metadata: BTreeMap::new(),
            cluster_tags: vec![],
        })
        .unwrap();
    store
        .update_memory(
            "eng",
            &locked.memory_id,
            UpdateDerivedMemoryRequest {
                title: None,
                text: None,
                kind: None,
                pinned: Some(true),
                valid_until_ms: None,
            },
        )
        .unwrap();

    // 2. Edit b.md (hash changes) and delete a.md (Policy #1 reconciliation!)
    fs::write(&f2, "# Beta\n\nBeta queue retries 5 times.\n").unwrap();
    fs::remove_file(&f1).unwrap();

    let sync_job = store.sync_data_source(&src.source_id).unwrap();
    assert_eq!(sync_job.succeeded_count, 1); // b.md updated
    assert_eq!(sync_job.deleted_count, 1); // a.md deleted
    assert!(sync_job
        .items
        .iter()
        .any(|i| i.key == "a.md" && i.status == JobItemStatus::Deleted));

    // Core objects now only has b.md; a.md's Derived memories are marked stale
    let objs = store.list_objects("eng").unwrap();
    assert_eq!(objs.len(), 1);
    assert_eq!(objs[0].key, "b.md");
    assert!(store.get_memory("eng", &unlocked.memory_id).unwrap().stale);
    assert!(store.get_memory("eng", &locked.memory_id).unwrap().stale);

    // Shed stale retires unlocked but respects Lock (pinned)
    let shed = store.shed_stale_memories("eng").unwrap();
    assert_eq!(shed.shed_count, 1);
    assert_eq!(shed.skipped_locked, 1);
    assert!(store.get_memory("eng", &unlocked.memory_id).unwrap().retired);
    assert!(!store.get_memory("eng", &locked.memory_id).unwrap().retired);

    // 3. Toggle watch off via update_data_source
    let updated_src = store
        .update_data_source(
            &src.source_id,
            UpdateDataSourceRequest {
                name: None,
                watch_enabled: Some(false),
                keep_in_place: None,
                include_globs: None,
                exclude_globs: None,
                selected_paths: None,
            },
        )
        .unwrap();
    assert!(!updated_src.watch_enabled);
    assert_eq!(updated_src.doc_count, 1);

    // 4. Unified schedules: schedule an Ingest (Source Sync) job and a Verify job
    let ingest_sched = store
        .create_distill_schedule(DistillSchedule {
            name: "Sync Selected Docs".to_string(),
            job_kind: JobKind::Ingest,
            source_id: Some(src.source_id.clone()),
            cadence: "every_15m".to_string(),
            bucket: "eng".to_string(),
            ..Default::default()
        })
        .unwrap();
    let ran_ingest = store.run_schedule(&ingest_sched.schedule_id, "manual").unwrap();
    assert_eq!(ran_ingest.kind, JobKind::Ingest);
    assert_eq!(ran_ingest.unchanged_count, 1);

    let verify_sched = store
        .create_distill_schedule(DistillSchedule {
            name: "Integrity Check".to_string(),
            job_kind: JobKind::Verify,
            cadence: "weekly".to_string(),
            bucket: "eng".to_string(),
            ..Default::default()
        })
        .unwrap();
    let ran_verify = store.run_schedule(&verify_sched.schedule_id, "manual").unwrap();
    assert_eq!(ran_verify.kind, JobKind::Verify);
    assert_eq!(ran_verify.status, JobStatus::Succeeded);
}

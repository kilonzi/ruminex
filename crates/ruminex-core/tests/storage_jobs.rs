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
            extract_archives: true,
            enable_vision_ocr: true,
            force_reingest: false,
        })
        .unwrap();

    assert_eq!(job.kind, JobKind::Ingest);
    assert_eq!(job.status, JobStatus::Succeeded);
    assert_eq!(job.storage_mode, Some(StorageMode::Reference));
    assert_eq!(job.total_items, 3);
    assert_eq!(job.succeeded_count, 2);
    assert_eq!(job.unchanged_count, 0);
    assert_eq!(job.skipped_count, 1);
    assert_eq!(job.failed_count, 0);
    assert!(job.chunks_created >= 2);
    assert!(job
        .items
        .iter()
        .any(|i| i.key == "corrupt.bin" && i.status == JobItemStatus::Skipped && i.error.is_some()));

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
            extract_archives: true,
            enable_vision_ocr: true,
            force_reingest: false,
        })
        .unwrap();
    assert_eq!(job2.succeeded_count, 0);
    assert_eq!(job2.unchanged_count, 2);
    assert_eq!(job2.skipped_count, 1);
    assert_eq!(job2.failed_count, 0);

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
            extract_archives: true,
            enable_vision_ocr: true,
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
                extract_archives: None,
                enable_vision_ocr: None,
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

fn build_minimal_pdf(text: &str) -> Vec<u8> {
    let stream = format!("BT /F1 12 Tf 72 720 Td ({text}) Tj ET");
    let mut pdf = String::from("%PDF-1.4\n");
    let mut offsets = Vec::new();
    let objs = vec![
        "1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n".to_string(),
        "2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n".to_string(),
        "3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>\nendobj\n".to_string(),
        format!("4 0 obj\n<< /Length {} >>\nstream\n{stream}\nendstream\nendobj\n", stream.len()),
        "5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n".to_string(),
    ];
    for o in &objs {
        offsets.push(pdf.len());
        pdf.push_str(o);
    }
    let xref_pos = pdf.len();
    pdf.push_str(&format!("xref\n0 {}\n0000000000 65535 f \n", objs.len() + 1));
    for off in offsets {
        pdf.push_str(&format!("{off:010} 00000 n \n"));
    }
    pdf.push_str(&format!(
        "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n",
        objs.len() + 1
    ));
    pdf.into_bytes()
}

fn build_zip_bytes(entries: &[(&str, &[u8])]) -> Vec<u8> {
    use std::io::Write;
    let mut buf = std::io::Cursor::new(Vec::new());
    {
        let mut zw = zip::ZipWriter::new(&mut buf);
        let opts = zip::write::SimpleFileOptions::default();
        for (name, data) in entries {
            zw.start_file(*name, opts).unwrap();
            zw.write_all(data).unwrap();
        }
        zw.finish().unwrap();
    }
    buf.into_inner()
}

#[test]
fn universal_document_extraction_pdf_docx_zip_eml_rtf_and_skipped_binaries() {
    let dir = tempdir().unwrap();
    let store_dir = dir.path().join("store");
    let docs_dir = dir.path().join("mixed_downloads");
    fs::create_dir_all(&docs_dir).unwrap();

    // 1. Real PDF
    fs::write(
        docs_dir.join("invoice-2026.pdf"),
        build_minimal_pdf("Quarterly Infrastructure Invoice Total 4200 USD"),
    )
    .unwrap();

    // 2. Real DOCX (Office Open XML)
    let docx_xml = r#"<?xml version="1.0" encoding="UTF-8"?>
        <w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
          <w:body>
            <w:p><w:r><w:t>Disaster Recovery Playbook</w:t></w:r></w:p>
            <w:p><w:r><w:t>Failover region is eu-central-1 with 90 second RTO.</w:t></w:r></w:p>
          </w:body>
        </w:document>"#;
    fs::write(
        docs_dir.join("playbook.docx"),
        build_zip_bytes(&[("word/document.xml", docx_xml.as_bytes())]),
    )
    .unwrap();

    // 3. Real ZIP with readable markdown inside
    fs::write(
        docs_dir.join("bundle.zip"),
        build_zip_bytes(&[(
            "notes/release.md",
            b"# Release Notes\n\nZero-copy PDF extraction enabled.\n",
        )]),
    )
    .unwrap();

    // 4. Email (.eml) and Rich Text (.rtf)
    fs::write(
        docs_dir.join("alert.eml"),
        "From: ops@example.com\nSubject: Cache Eviction Spike\n\nRedis memory crossed 85 percent threshold.\n",
    )
    .unwrap();
    fs::write(
        docs_dir.join("memo.rtf"),
        r"{\rtf1\ansi{\fonttbl\f0 Helvetica;}Security review approved for Q4 launch.\par}",
    )
    .unwrap();

    // 5. Image with vision disabled -> cleanly Skipped (not Failed!)
    fs::write(docs_dir.join("photo.jpeg"), [0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10]).unwrap();

    let store = MemoryStore::init(&store_dir).unwrap();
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
            extract_archives: true,
            enable_vision_ocr: false,
            force_reingest: false,
        })
        .unwrap();

    assert_eq!(job.status, JobStatus::Succeeded);
    assert_eq!(job.succeeded_count, 5);
    assert_eq!(job.skipped_count, 1);
    assert_eq!(job.failed_count, 0);

    // Search hits the PDF with page citation + hydrated text!
    let pdf_hits = store
        .recall(RecallOptions {
            query: "Quarterly Infrastructure Invoice 4200 USD".to_string(),
            bucket: "default".to_string(),
            tier_policy: TierPolicy::Blended,
            hydrate_evidence: true,
            top_k: 5,
            ..Default::default()
        })
        .unwrap();
    assert!(!pdf_hits.hits.is_empty());
    let top_pdf = pdf_hits
        .hits
        .iter()
        .find(|h| h.source_refs.iter().any(|r| r.key == "invoice-2026.pdf"))
        .expect("PDF hit expected");
    assert_eq!(top_pdf.source_refs[0].page, Some(1));
    let ev = top_pdf.evidence.as_deref().unwrap();
    assert!(
        ev.contains("Quarterly") && ev.contains("Invoice") && ev.contains("4200"),
        "unexpected PDF extracted text: {ev:?}"
    );

    // Display text viewer returns clean extracted UTF-8 for DOCX & PDF
    let (_, docx_display, is_extracted, drifted) = store
        .get_object_display_text("default", "playbook.docx", None)
        .unwrap();
    assert!(is_extracted);
    assert!(!drifted);
    assert!(docx_display.contains("eu-central-1"));

    // Search hits ZIP inner markdown too
    let zip_hits = store
        .recall(RecallOptions {
            query: "Zero-copy PDF extraction enabled".to_string(),
            bucket: "default".to_string(),
            tier_policy: TierPolicy::Blended,
            hydrate_evidence: true,
            top_k: 5,
            ..Default::default()
        })
        .unwrap();
    assert!(zip_hits
        .hits
        .iter()
        .any(|h| h.source_refs.iter().any(|r| r.key == "bundle.zip")));
}

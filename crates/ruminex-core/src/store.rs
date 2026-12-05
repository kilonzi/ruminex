use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use chrono::Utc;
use parking_lot::{Mutex, RwLock};
use uuid::Uuid;

use crate::cas::{
    chunk_bytes, CasPackStore, ChunkLocation, RecoverySummary, DEFAULT_MAX_SEGMENT_BYTES,
};
use crate::catalog::{decode_hex_hash, hex_encode, Catalog};
use crate::chunker::{extract_spans_with_options, ExtractOutcome};
use crate::extractor::ExtractOptions;
use crate::embedder::{
    cosine_similarity, l2_normalize, tokenize, Embedder, EmbedderInfo, LocalDeterministicEmbedder,
    DEFAULT_EMBEDDING_DIM,
};
use crate::error::{Result, RuminexError};
use crate::lexical::BucketLexicalIndex;
use crate::ruminate::{
    build_knowledge_extractor, build_routing_clusters, canonical_statement_hash, group_hot_spans,
    intersect_metadata, ExtractiveSynthesizer, LocalKnowledgeExtractor, Synthesizer,
};
use crate::schema::{compute_schema_hash, project_span_text, validate_schema_fields};
use crate::types::{
    compute_vitality, validate_bucket, validate_key, BucketGraph, BucketTelemetry,
    CachedProjection, ChunkRef, CompactReport, ConsolidationCandidate, CoreChunkItem,
    CreateDataSourceRequest, CreateDerivedMemoryRequest, DataSourceRecord, DistillPreview,
    DistillPreviewGroup, DistillRunRecord, DistillSchedule, EdgeKind, EpisodeResult, EpochRecord,
    EpochSnapshot, ExpandedSpanItem, ExpandedSpanWindow, ExtractorConfig, ExtractorInfo,
    GraphEdge, GraphNode, IndexStatus, IndexStatusInfo, IngestSourceRequest, JobItemOutcome,
    JobItemStatus, JobKind, JobRecord, JobStatus, LineageView, MemoryTier, Metadata, NeighborItem,
    NeighborsView, ObjectManifest, ObjectSummary, ObjectVersion, ObjectVersionRecord, ProjectedRow,
    PutEpisodeRequest, QueryTrace, RankDelta, RecallHit, RecallOptions, RecallResponse,
    ReplayDiffReport, ReplayQueryDiff, ReplayQueryResult, ReplayRunReport, ReplaySuiteEntry,
    RoutingCluster, RuminationMode, RuminationOptions, RuminationRun, SchemaDefinition,
    SchemaQueryOptions, SchemaQueryResult, SchemaRegistration, ShedStaleReport, SnapshotSummary,
    SourceRef, SpanRecord, StorageMode, StoreStats, Tier1Memory, TierPolicy,
    UpdateDataSourceRequest, UpdateDerivedMemoryRequest, VerifyReport,
};
use crate::vectors::BucketVectorStore;

pub type JobLogSink = Arc<dyn Fn(&str) + Send + Sync>;

pub struct MemoryStore {
    root: PathBuf,
    catalog: Catalog,
    cas: RwLock<CasPackStore>,
    lexical: RwLock<HashMap<String, BucketLexicalIndex>>,
    vectors: RwLock<HashMap<String, BucketVectorStore>>,
    embedder: RwLock<Arc<dyn Embedder>>,
    #[allow(dead_code)]
    synthesizer: Arc<dyn Synthesizer>,
    write_lock: Mutex<()>,
    recovery: RecoverySummary,
    job_log_sink: RwLock<Option<JobLogSink>>,
    active_job_logs: Mutex<Option<Vec<String>>>,
}

impl MemoryStore {
    /// Initializes a brand-new `ruminex` store at `path`. Fails if already initialized.
    pub fn init(path: impl AsRef<Path>) -> Result<Self> {
        Self::init_with_providers(
            path,
            Arc::new(LocalDeterministicEmbedder::default()),
            Arc::new(ExtractiveSynthesizer),
        )
    }

    pub fn init_with_embedder(
        path: impl AsRef<Path>,
        embedder: Arc<dyn Embedder>,
    ) -> Result<Self> {
        Self::init_with_providers(path, embedder, Arc::new(ExtractiveSynthesizer))
    }

    pub fn init_with_providers(
        path: impl AsRef<Path>,
        embedder: Arc<dyn Embedder>,
        synthesizer: Arc<dyn Synthesizer>,
    ) -> Result<Self> {
        let root = path.as_ref().to_path_buf();
        fs::create_dir_all(&root)?;
        let dim = embedder.dim();
        let catalog = Catalog::create(&root, embedder.name(), dim)?;
        let (cas, recovery) = CasPackStore::open(&root, DEFAULT_MAX_SEGMENT_BYTES, |seg_id| {
            catalog.committed_segment_high_water(seg_id)
        })?;
        Ok(Self {
            root,
            catalog,
            cas: RwLock::new(cas),
            lexical: RwLock::new(HashMap::new()),
            vectors: RwLock::new(HashMap::new()),
            embedder: RwLock::new(embedder),
            synthesizer,
            write_lock: Mutex::new(()),
            recovery,
            job_log_sink: RwLock::new(None),
            active_job_logs: Mutex::new(None),
        })
    }

    /// Registers an optional real-time callback invoked for every job progress log line.
    pub fn set_job_log_sink(&self, sink: Option<JobLogSink>) {
        *self.job_log_sink.write() = sink;
    }

    fn begin_job_log_capture(&self) {
        *self.active_job_logs.lock() = Some(Vec::new());
    }

    fn take_job_logs(&self) -> Vec<String> {
        self.active_job_logs.lock().take().unwrap_or_default()
    }

    fn log_job(&self, msg: impl AsRef<str>) {
        let ts = Utc::now().format("%H:%M:%S");
        let line = format!("[{ts}] {}", msg.as_ref());
        if let Some(ref mut buf) = *self.active_job_logs.lock() {
            if buf.len() < 400 {
                buf.push(line.clone());
            }
        }
        if let Some(sink) = self.job_log_sink.read().as_ref().cloned() {
            sink(&line);
        }
    }

    /// Opens an existing store at `path`, matching its stored embedding dimension with the built-in embedder.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let root = path.as_ref();
        let catalog = Catalog::open(root)?;
        let meta = catalog.meta()?;
        let default_emb: Arc<dyn Embedder> =
            Arc::new(LocalDeterministicEmbedder::new(meta.embedding_dim));
        drop(catalog);
        Self::open_with_providers(root, default_emb, Arc::new(ExtractiveSynthesizer))
    }

    /// Opens an existing store or initializes one if `catalog.redb` does not yet exist.
    pub fn open_or_create(path: impl AsRef<Path>) -> Result<Self> {
        let root = path.as_ref();
        if root.join("catalog.redb").exists() {
            Self::open(root)
        } else {
            Self::init(root)
        }
    }

    /// Opens an existing store with a custom embedder, or creates one if missing.
    /// If the existing store has a different dimension or embedder, switches cleanly and re-embeds.
    pub fn open_or_create_with_embedder(
        path: impl AsRef<Path>,
        embedder: Arc<dyn Embedder>,
    ) -> Result<Self> {
        let root = path.as_ref();
        if root.join("catalog.redb").exists() {
            let store = Self::open(root)?;
            let meta = store.catalog.meta()?;
            if meta.embedding_dim != embedder.dim() || meta.embedder_name != embedder.name() {
                store.set_embedder(embedder, true)?;
            } else {
                *store.embedder.write() = embedder;
            }
            Ok(store)
        } else {
            Self::init_with_embedder(root, embedder)
        }
    }

    pub fn open_with_embedder(
        path: impl AsRef<Path>,
        embedder: Arc<dyn Embedder>,
    ) -> Result<Self> {
        Self::open_with_providers(path, embedder, Arc::new(ExtractiveSynthesizer))
    }

    pub fn open_with_providers(
        path: impl AsRef<Path>,
        embedder: Arc<dyn Embedder>,
        synthesizer: Arc<dyn Synthesizer>,
    ) -> Result<Self> {
        let root = path.as_ref().to_path_buf();
        let catalog = Catalog::open(&root)?;
        let meta = catalog.meta()?;
        if embedder.dim() != meta.embedding_dim {
            return Err(RuminexError::InvalidInput(format!(
                "embedder dim {} does not match store embedding_dim {} (use set_embedder to switch & re-embed)",
                embedder.dim(),
                meta.embedding_dim
            )));
        }
        let (cas, recovery) = CasPackStore::open(&root, DEFAULT_MAX_SEGMENT_BYTES, |seg_id| {
            catalog.committed_segment_high_water(seg_id)
        })?;
        Ok(Self {
            root,
            catalog,
            cas: RwLock::new(cas),
            lexical: RwLock::new(HashMap::new()),
            vectors: RwLock::new(HashMap::new()),
            embedder: RwLock::new(embedder),
            synthesizer,
            write_lock: Mutex::new(()),
            recovery,
            job_log_sink: RwLock::new(None),
            active_job_logs: Mutex::new(None),
        })
    }

    pub fn current_embedder(&self) -> Arc<dyn Embedder> {
        Arc::clone(&self.embedder.read())
    }

    pub fn embedder_info(&self) -> EmbedderInfo {
        let emb = self.current_embedder();
        let name = emb.name().to_string();
        let provider = if name.starts_with("local") {
            "local".to_string()
        } else if name.starts_with("openai:") {
            "openai_compatible".to_string()
        } else {
            "custom".to_string()
        };
        EmbedderInfo {
            name,
            provider,
            dim: emb.dim(),
        }
    }

    /// Switches the active embedder at runtime. When `reembed_all` is true (or when the vector
    /// dimension changes), resets bucket vector segments to the new dimension and re-embeds all
    /// active spans and Tier 1 memories cleanly.
    pub fn set_embedder(
        &self,
        new_embedder: Arc<dyn Embedder>,
        reembed_all: bool,
    ) -> Result<EmbedderInfo> {
        let _guard = self.write_lock.lock();
        let old_dim = self.current_embedder().dim();
        let new_dim = new_embedder.dim();
        let new_name = new_embedder.name().to_string();
        let dim_changed = old_dim != new_dim;
        let must_reembed = reembed_all || dim_changed;

        let buckets = self.catalog.list_buckets()?;

        if must_reembed {
            // Re-embed all buckets with the new embedder before committing swap
            for bucket in &buckets {
                let latest_versions = self.catalog.list_latest_version_ids(bucket)?;
                let active_spans: Vec<SpanRecord> = self
                    .catalog
                    .list_bucket_spans(bucket)?
                    .into_iter()
                    .filter(|s| latest_versions.contains(&s.source_ref.version_id))
                    .collect();

                let mut span_texts = Vec::with_capacity(active_spans.len());
                for sp in &active_spans {
                    let txt = self
                        .hydrate_source_ref(&sp.source_ref)
                        .unwrap_or_else(|_| sp.preview.clone());
                    span_texts.push(txt);
                }
                let text_refs: Vec<&str> = span_texts.iter().map(|s| s.as_str()).collect();
                let new_vecs = if text_refs.is_empty() {
                    Vec::new()
                } else {
                    new_embedder.embed_batch(&text_refs)?
                };

                // Re-embed Tier 1 memories too
                let mut mems = self.catalog.list_tier1_memories(bucket)?;
                if !mems.is_empty() {
                    let mem_refs: Vec<&str> = mems.iter().map(|m| m.text.as_str()).collect();
                    let mem_vecs = new_embedder.embed_batch(&mem_refs)?;
                    for (m, v) in mems.iter_mut().zip(mem_vecs.into_iter()) {
                        m.embedding = v;
                    }
                }

                // Reset vector store file cleanly for the new dimension & write vectors
                let mut vs = BucketVectorStore::reset(&self.root, bucket, new_dim)?;
                let new_slots = vs.append_batch(&new_vecs)?;
                self.vectors.write().insert(bucket.clone(), vs);

                let slot_updates: Vec<(String, u64)> = active_spans
                    .iter()
                    .zip(new_slots.into_iter())
                    .map(|(sp, slot)| (sp.span_id.clone(), slot))
                    .collect();
                self.catalog.update_span_vector_slots(bucket, &slot_updates)?;
                self.catalog.update_tier1_memories(&mems)?;
            }
        }

        self.catalog.update_embedder_meta(&new_name, new_dim)?;
        *self.embedder.write() = new_embedder;
        Ok(self.embedder_info())
    }

    pub fn root_path(&self) -> &Path {
        &self.root
    }

    pub fn recovery_summary(&self) -> &RecoverySummary {
        &self.recovery
    }

    pub fn current_epoch(&self) -> Result<u64> {
        Ok(self.catalog.meta()?.current_epoch)
    }

    pub fn list_buckets(&self) -> Result<Vec<String>> {
        self.catalog.list_buckets()
    }

    pub fn create_bucket(&self, bucket: &str) -> Result<bool> {
        validate_bucket(bucket)?;
        let _guard = self.write_lock.lock();
        self.catalog.create_bucket(bucket)
    }

    pub fn list_epochs(&self) -> Result<Vec<EpochRecord>> {
        self.catalog.list_epochs()
    }

    pub fn bucket_telemetry(&self, bucket: &str) -> Result<BucketTelemetry> {
        validate_bucket(bucket)?;
        self.catalog.get_bucket_telemetry(bucket)
    }

    // -----------------------------------------------------------------------
    // Tier 2 Object Ingestion, Deletion & Span Access
    // -----------------------------------------------------------------------

    /// Writes an immutable object version into CAS + atomic manifest commit.
    /// Superseding an existing key automatically writes a `SUPERSEDED_BY` edge and marks
    /// dependent Tier 1 memories `stale = true`.
    pub fn put_object(
        &self,
        bucket: &str,
        key: &str,
        data: &[u8],
        metadata: Metadata,
        index_now: bool,
    ) -> Result<ObjectVersion> {
        self.put_object_with_source(
            bucket,
            key,
            data,
            metadata,
            index_now,
            None,
            StorageMode::Cas,
        )
    }

    /// Writes an object version backed either by local CAS pack segments (`StorageMode::Cas`)
    /// or by an external in-place reference (`StorageMode::Reference` + `source_uri`),
    /// avoiding file duplication while keeping exact UTF-8 byte offsets and hash verification.
    #[allow(clippy::too_many_arguments)]
    pub fn put_object_with_source(
        &self,
        bucket: &str,
        key: &str,
        data: &[u8],
        metadata: Metadata,
        index_now: bool,
        source_uri: Option<String>,
        storage_mode: StorageMode,
    ) -> Result<ObjectVersion> {
        self.put_object_with_source_id(
            bucket,
            key,
            data,
            metadata,
            index_now,
            source_uri,
            storage_mode,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn put_object_with_source_id(
        &self,
        bucket: &str,
        key: &str,
        data: &[u8],
        metadata: Metadata,
        index_now: bool,
        source_uri: Option<String>,
        storage_mode: StorageMode,
        source_id: Option<String>,
    ) -> Result<ObjectVersion> {
        self.put_object_internal(
            bucket,
            key,
            data,
            metadata,
            index_now,
            source_uri,
            storage_mode,
            source_id,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn put_object_internal(
        &self,
        bucket: &str,
        key: &str,
        data: &[u8],
        metadata: Metadata,
        index_now: bool,
        source_uri: Option<String>,
        storage_mode: StorageMode,
        source_id: Option<String>,
        pre_extracted: Option<ExtractOutcome>,
    ) -> Result<ObjectVersion> {
        validate_bucket(bucket)?;
        validate_key(key)?;

        let _guard = self.write_lock.lock();
        let meta = self.catalog.meta()?;
        let now_ms = Utc::now().timestamp_millis();
        let version_id = Uuid::now_v7().to_string();
        let content_hash = blake3::hash(data).to_hex().to_string();
        let (content_type, _) = crate::chunker::detect_content_type(key, data);

        let mut chunk_refs = Vec::new();
        let mut new_chunks: Vec<([u8; 32], ChunkLocation)> = Vec::new();

        if storage_mode == StorageMode::Cas {
            let ranges = chunk_bytes(data);
            chunk_refs.reserve(ranges.len());
            let mut pending_in_batch: HashSet<[u8; 32]> = HashSet::new();

            let mut cas = self.cas.write();
            for (start, end) in ranges {
                let slice = &data[start..end];
                let hash = *blake3::hash(slice).as_bytes();
                let hash_hex = hex_encode(&hash);

                if !pending_in_batch.contains(&hash)
                    && self.catalog.get_chunk_location(&hash)?.is_none()
                {
                    let loc = cas.append_chunk(&hash, slice)?;
                    new_chunks.push((hash, loc));
                    pending_in_batch.insert(hash);
                }

                chunk_refs.push(ChunkRef {
                    hash: hash_hex,
                    byte_len: (end - start) as u32,
                    offset: start as u64,
                });
            }
            if !new_chunks.is_empty() {
                cas.sync()?;
            }
        }

        let manifest = ObjectManifest {
            schema_version: 1,
            bucket: bucket.to_string(),
            key: key.to_string(),
            version_id: version_id.clone(),
            content_hash: content_hash.clone(),
            byte_len: data.len() as u64,
            content_type: content_type.clone(),
            metadata: metadata.clone(),
            chunks: chunk_refs,
            created_at_ms: now_ms,
            ingested_epoch: meta.current_epoch,
        };
        let manifest_bytes = serde_json::to_vec(&manifest)?;
        let manifest_hash = *blake3::hash(&manifest_bytes).as_bytes();
        let manifest_hash_hex = hex_encode(&manifest_hash);

        let record = ObjectVersionRecord {
            bucket: bucket.to_string(),
            key: key.to_string(),
            version_id: version_id.clone(),
            manifest_hash: manifest_hash_hex,
            content_hash,
            byte_len: data.len() as u64,
            content_type,
            metadata,
            index_status: IndexStatus::Pending,
            index_error: None,
            span_count: 0,
            created_at_ms: now_ms,
            ingested_epoch: meta.current_epoch,
            superseded_epoch: None,
            superseded_by: None,
            deleted_epoch: None,
            source_uri,
            storage_mode,
            source_id,
        };

        let prev_version_id = self.catalog.commit_object_version(
            &new_chunks,
            &manifest_hash,
            &manifest,
            &record,
        )?;

        if index_now {
            self.index_version_locked(
                bucket,
                key,
                &version_id,
                Some(data),
                prev_version_id.as_deref(),
                pre_extracted,
            )?;
            let updated = self.catalog.get_version_record(bucket, key, &version_id)?;
            Ok(ObjectVersion::from(&updated))
        } else {
            Ok(ObjectVersion::from(&record))
        }
    }

    /// Ingests documents from any supported storage URI (`file://`, bare folder path, or
    /// cloud `s3://` / `gs://` / `az://` when built with cloud features), keeping files in place
    /// by default and recording a persistent `JobRecord` with per-document success/unchanged/failure details.
    pub fn ingest_source(&self, req: IngestSourceRequest) -> Result<JobRecord> {
        let connector = crate::storage::connector_for_uri(&req.source_uri)?;
        self.ingest_source_with_connector(req, connector.as_ref())
    }

    /// Ingests documents using any custom `StorageConnector` implementation (local, S3, GCS, Azure, or custom).
    pub fn ingest_source_with_connector(
        &self,
        req: IngestSourceRequest,
        connector: &dyn crate::storage::StorageConnector,
    ) -> Result<JobRecord> {
        validate_bucket(&req.bucket)?;
        let started_at_ms = Utc::now().timestamp_millis();
        let timer = Instant::now();
        let job_id = format!("job_{}", &Uuid::now_v7().simple().to_string()[..16]);
        let storage_mode = if req.keep_in_place {
            StorageMode::Reference
        } else {
            StorageMode::Cas
        };
        let max_bytes = req.max_file_bytes.unwrap_or(25 * 1024 * 1024);
        self.begin_job_log_capture();
        self.log_job(format!(
            "Scanning {} (bucket '{}', mode={:?})…",
            req.source_uri, req.bucket, storage_mode
        ));
        let eff_ext_cfg = self.effective_extractor_config().ok().map(|(c, _)| c);
        let extract_opts = ExtractOptions {
            extractor_cfg: eff_ext_cfg.as_ref(),
            enable_vision_ocr: req.enable_vision_ocr,
            extract_archives: req.extract_archives,
        };

        let entries = if !req.selected_paths.is_empty() && connector.scheme() == "file" {
            let base_dir = crate::storage::uri_to_local_path(&req.source_uri).ok();
            let mut selected_entries = Vec::new();
            for raw_p in &req.selected_paths {
                let candidate = PathBuf::from(raw_p);
                let abs = if candidate.is_absolute() {
                    candidate
                } else if let Some(ref base) = base_dir {
                    base.join(&candidate)
                } else {
                    candidate
                };
                if !abs.is_file() {
                    continue;
                }
                let byte_len = fs::metadata(&abs).map(|m| m.len()).unwrap_or(0);
                let rel_key = base_dir
                    .as_ref()
                    .and_then(|base| abs.strip_prefix(base).ok())
                    .map(|p| p.to_string_lossy().replace('\\', "/"))
                    .unwrap_or_else(|| {
                        abs.file_name()
                            .map(|n| n.to_string_lossy().to_string())
                            .unwrap_or_else(|| raw_p.clone())
                    });
                let file_uri = crate::storage::local_path_to_uri(&abs);
                selected_entries.push(crate::storage::SourceEntry {
                    key: rel_key,
                    source_uri: file_uri,
                    byte_len,
                });
            }
            selected_entries
        } else {
            match connector.list(&req.source_uri, &req.include_globs, &req.exclude_globs) {
                Ok(list) => list,
                Err(err) => {
                    let job = JobRecord {
                        job_id,
                        kind: JobKind::Ingest,
                        status: JobStatus::Failed,
                        bucket: req.bucket.clone(),
                        source_uri: Some(req.source_uri.clone()),
                        source_id: req.source_id.clone(),
                        storage_mode: Some(storage_mode),
                        started_at_ms,
                        finished_at_ms: Some(Utc::now().timestamp_millis()),
                        duration_ms: timer.elapsed().as_secs_f64() * 1000.0,
                        total_items: 0,
                        succeeded_count: 0,
                        unchanged_count: 0,
                        skipped_count: 0,
                        deleted_count: 0,
                        failed_count: 1,
                        chunks_created: 0,
                        summary: format!("Failed to scan {}: {err}", req.source_uri),
                        error: Some(err.to_string()),
                        items: Vec::new(),
                        logs: {
                            self.log_job(format!("✕ Failed to scan {}: {err}", req.source_uri));
                            self.take_job_logs()
                        },
                    };
                    let _ = self.catalog.save_job(&job);
                    return Ok(job);
                }
            }
        };

        self.log_job(format!("Discovered {} file(s) to process", entries.len()));
        let mut items = Vec::with_capacity(entries.len());
        let mut seen_keys: HashSet<String> = HashSet::with_capacity(entries.len());
        let mut succeeded_count = 0usize;
        let mut unchanged_count = 0usize;
        let mut skipped_count = 0usize;
        let mut deleted_count = 0usize;
        let mut failed_count = 0usize;
        let mut chunks_created = 0usize;

        for entry in entries {
            seen_keys.insert(entry.key.clone());
            if entry.byte_len > max_bytes {
                failed_count += 1;
                items.push(JobItemOutcome {
                    key: entry.key,
                    source_uri: Some(entry.source_uri),
                    status: JobItemStatus::Failed,
                    chunks_created: 0,
                    byte_len: entry.byte_len,
                    error: Some(format!(
                        "file exceeds max size limit ({} > {} bytes)",
                        entry.byte_len, max_bytes
                    )),
                });
                continue;
            }

            let data = match connector.read_bytes(&entry.source_uri) {
                Ok(b) => b,
                Err(e) => {
                    failed_count += 1;
                    items.push(JobItemOutcome {
                        key: entry.key,
                        source_uri: Some(entry.source_uri),
                        status: JobItemStatus::Failed,
                        chunks_created: 0,
                        byte_len: entry.byte_len,
                        error: Some(format!("read error: {e}")),
                    });
                    continue;
                }
            };

            if data.is_empty() {
                failed_count += 1;
                items.push(JobItemOutcome {
                    key: entry.key,
                    source_uri: Some(entry.source_uri),
                    status: JobItemStatus::Failed,
                    chunks_created: 0,
                    byte_len: 0,
                    error: Some("empty file skipped".to_string()),
                });
                continue;
            }

            let content_hash = blake3::hash(&data).to_hex().to_string();
            if !req.force_reingest {
                if let Ok(Some(prev)) = self.catalog.get_latest_version_record_opt(&req.bucket, &entry.key) {
                    let source_matches = req.source_id.is_none() || prev.source_id == req.source_id;
                    if prev.content_hash == content_hash && prev.deleted_epoch.is_none() && source_matches {
                        unchanged_count += 1;
                        items.push(JobItemOutcome {
                            key: entry.key,
                            source_uri: Some(entry.source_uri),
                            status: JobItemStatus::Unchanged,
                            chunks_created: 0,
                            byte_len: data.len() as u64,
                            error: None,
                        });
                        continue;
                    }
                }
            }

            // Universal document extraction (PDF, DOCX, PPTX, ODT, EPUB, XLSX/XLS/ODS, RTF,
            // EML, SRT/VTT, ZIP archives, Images via Vision/OCR, plus all UTF-8 text & code)
            let outcome = extract_spans_with_options(&entry.key, &data, &extract_opts);
            match &outcome {
                ExtractOutcome::Skipped { reason, .. } => {
                    skipped_count += 1;
                    self.log_job(format!("⊘ {} — {reason}", entry.key));
                    items.push(JobItemOutcome {
                        key: entry.key,
                        source_uri: Some(entry.source_uri),
                        status: JobItemStatus::Skipped,
                        chunks_created: 0,
                        byte_len: data.len() as u64,
                        error: Some(reason.clone()),
                    });
                    continue;
                }
                ExtractOutcome::Unsupported { reason, .. } => {
                    failed_count += 1;
                    items.push(JobItemOutcome {
                        key: entry.key,
                        source_uri: Some(entry.source_uri),
                        status: JobItemStatus::Failed,
                        chunks_created: 0,
                        byte_len: data.len() as u64,
                        error: Some(reason.clone()),
                    });
                    continue;
                }
                ExtractOutcome::Spans { spans, .. } if spans.is_empty() => {
                    skipped_count += 1;
                    items.push(JobItemOutcome {
                        key: entry.key,
                        source_uri: Some(entry.source_uri),
                        status: JobItemStatus::Skipped,
                        chunks_created: 0,
                        byte_len: data.len() as u64,
                        error: Some("no extractable text content".to_string()),
                    });
                    continue;
                }
                ExtractOutcome::Spans { .. } => {}
            }

            let mut meta = req.metadata.clone();
            meta.entry("source_connector".to_string())
                .or_insert_with(|| connector.scheme().to_string());
            if let Some(ref sid) = req.source_id {
                meta.entry("_source_id".to_string()).or_insert_with(|| sid.clone());
            }

            match self.put_object_internal(
                &req.bucket,
                &entry.key,
                &data,
                meta,
                req.index_now,
                Some(entry.source_uri.clone()),
                storage_mode,
                req.source_id.clone(),
                Some(outcome),
            ) {
                Ok(ver) => {
                    if ver.index_status == IndexStatus::Unsupported || ver.index_status == IndexStatus::Failed {
                        failed_count += 1;
                        items.push(JobItemOutcome {
                            key: entry.key,
                            source_uri: Some(entry.source_uri),
                            status: JobItemStatus::Failed,
                            chunks_created: 0,
                            byte_len: data.len() as u64,
                            error: Some(format!("unsupported or failed index ({:?})", ver.index_status)),
                        });
                    } else {
                        succeeded_count += 1;
                        chunks_created += ver.span_count;
                        self.log_job(format!(
                            "✓ {} ({} chunks, {} B)",
                            entry.key,
                            ver.span_count,
                            data.len()
                        ));
                        items.push(JobItemOutcome {
                            key: entry.key,
                            source_uri: Some(entry.source_uri),
                            status: JobItemStatus::Succeeded,
                            chunks_created: ver.span_count,
                            byte_len: data.len() as u64,
                            error: None,
                        });
                    }
                }
                Err(e) => {
                    failed_count += 1;
                    items.push(JobItemOutcome {
                        key: entry.key,
                        source_uri: Some(entry.source_uri),
                        status: JobItemStatus::Failed,
                        chunks_created: 0,
                        byte_len: data.len() as u64,
                        error: Some(e.to_string()),
                    });
                }
            }
        }

        // Delete Reconciliation (Policy #1):
        // Any previously active object owned by this registered source_id that is no longer
        // present in the source listing gets soft-deleted (Core chunks hidden from recall,
        // dependent Derived memories marked stale/fading; locked memories are preserved).
        if let Some(ref sid) = req.source_id {
            if let Ok(prev_objs) = self.catalog.list_active_objects_for_source(&req.bucket, sid) {
                for (old_key, old_uri, _) in prev_objs {
                    if !seen_keys.contains(&old_key) {
                        match self.delete_object(&req.bucket, &old_key) {
                            Ok((_, stale_marked)) => {
                                deleted_count += 1;
                                items.push(JobItemOutcome {
                                    key: old_key,
                                    source_uri: old_uri,
                                    status: JobItemStatus::Deleted,
                                    chunks_created: 0,
                                    byte_len: 0,
                                    error: if stale_marked > 0 {
                                        Some(format!("removed on source · {stale_marked} derived marked stale"))
                                    } else {
                                        Some("removed on source".to_string())
                                    },
                                });
                            }
                            Err(e) => {
                                failed_count += 1;
                                items.push(JobItemOutcome {
                                    key: old_key,
                                    source_uri: old_uri,
                                    status: JobItemStatus::Failed,
                                    chunks_created: 0,
                                    byte_len: 0,
                                    error: Some(format!("delete reconciliation failed: {e}")),
                                });
                            }
                        }
                    }
                }
            }
        }

        let total_items = items.len();
        let status = if failed_count == 0 {
            JobStatus::Succeeded
        } else if succeeded_count > 0 || unchanged_count > 0 || deleted_count > 0 || skipped_count > 0 {
            JobStatus::Partial
        } else {
            JobStatus::Failed
        };
        let duration_ms = timer.elapsed().as_secs_f64() * 1000.0;
        let mut parts = vec![format!("{succeeded_count} ok")];
        if unchanged_count > 0 {
            parts.push(format!("{unchanged_count} unchanged"));
        }
        if skipped_count > 0 {
            parts.push(format!("{skipped_count} skipped"));
        }
        if deleted_count > 0 {
            parts.push(format!("{deleted_count} deleted"));
        }
        if failed_count > 0 {
            parts.push(format!("{failed_count} failed"));
        }
        let summary = format!("{} ({} chunks)", parts.join(" · "), chunks_created);

        self.log_job(format!("Completed: {summary}"));
        let job = JobRecord {
            job_id: job_id.clone(),
            kind: JobKind::Ingest,
            status,
            bucket: req.bucket.clone(),
            source_uri: Some(req.source_uri.clone()),
            source_id: req.source_id.clone(),
            storage_mode: Some(storage_mode),
            started_at_ms,
            finished_at_ms: Some(Utc::now().timestamp_millis()),
            duration_ms,
            total_items,
            succeeded_count,
            unchanged_count,
            skipped_count,
            deleted_count,
            failed_count,
            chunks_created,
            summary: summary.clone(),
            error: None,
            items,
            logs: self.take_job_logs(),
        };
        self.catalog.save_job(&job)?;

        if let Some(ref sid) = req.source_id {
            if let Ok(mut ds) = self.catalog.get_data_source(sid) {
                let active = self
                    .catalog
                    .list_active_objects_for_source(&ds.bucket, sid)
                    .unwrap_or_default();
                ds.doc_count = active.len();
                ds.chunk_count = active.iter().map(|(_, _, sc)| *sc).sum();
                ds.last_sync_at_ms = job.finished_at_ms;
                ds.last_job_id = Some(job.job_id.clone());
                ds.last_status = Some(job.status);
                ds.last_summary = Some(summary);
                let _ = self.catalog.save_data_source(&ds);
            }
        }
        Ok(job)
    }

    // -----------------------------------------------------------------------
    // Registered Data Sources & Sync
    // -----------------------------------------------------------------------

    pub fn create_data_source(
        &self,
        req: CreateDataSourceRequest,
    ) -> Result<(DataSourceRecord, Option<JobRecord>)> {
        validate_bucket(&req.bucket)?;
        if req.source_uri.trim().is_empty() {
            return Err(RuminexError::InvalidInput(
                "source_uri must not be empty".to_string(),
            ));
        }
        let connector_scheme = crate::storage::uri_scheme(&req.source_uri).to_string();
        // Validate connector is supported right away
        let _ = crate::storage::connector_for_uri(&req.source_uri)?;

        let source_id = format!("src_{}", &Uuid::now_v7().simple().to_string()[..12]);
        let name = req
            .name
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| s.to_string())
            .unwrap_or_else(|| {
                let trimmed = req.source_uri.trim_end_matches('/');
                trimmed
                    .rsplit('/')
                    .next()
                    .filter(|s| !s.is_empty())
                    .unwrap_or(trimmed)
                    .to_string()
            });

        let rec = DataSourceRecord {
            source_id: source_id.clone(),
            name,
            bucket: req.bucket,
            source_uri: req.source_uri,
            connector: connector_scheme.to_string(),
            selected_paths: req.selected_paths,
            keep_in_place: req.keep_in_place,
            watch_enabled: req.watch_enabled,
            extract_archives: req.extract_archives,
            enable_vision_ocr: req.enable_vision_ocr,
            include_globs: req.include_globs,
            exclude_globs: req.exclude_globs,
            metadata: req.metadata,
            created_at_ms: Utc::now().timestamp_millis(),
            last_sync_at_ms: None,
            last_job_id: None,
            last_status: None,
            last_summary: None,
            doc_count: 0,
            chunk_count: 0,
        };
        {
            let _guard = self.write_lock.lock();
            self.catalog.save_data_source(&rec)?;
        }

        if req.sync_now {
            let job = self.sync_data_source(&source_id)?;
            let updated = self.catalog.get_data_source(&source_id).unwrap_or(rec);
            Ok((updated, Some(job)))
        } else {
            Ok((rec, None))
        }
    }

    pub fn list_data_sources(&self, bucket: Option<&str>) -> Result<Vec<DataSourceRecord>> {
        if let Some(b) = bucket {
            validate_bucket(b)?;
        }
        self.catalog.list_data_sources(bucket)
    }

    pub fn get_data_source(&self, source_id: &str) -> Result<DataSourceRecord> {
        self.catalog.get_data_source(source_id)
    }

    pub fn update_data_source(
        &self,
        source_id: &str,
        req: UpdateDataSourceRequest,
    ) -> Result<DataSourceRecord> {
        let _guard = self.write_lock.lock();
        let mut ds = self.catalog.get_data_source(source_id)?;
        if let Some(name) = req.name {
            let trimmed = name.trim();
            if !trimmed.is_empty() {
                ds.name = trimmed.to_string();
            }
        }
        if let Some(watch) = req.watch_enabled {
            ds.watch_enabled = watch;
        }
        if let Some(keep) = req.keep_in_place {
            ds.keep_in_place = keep;
        }
        if let Some(ext_arc) = req.extract_archives {
            ds.extract_archives = ext_arc;
        }
        if let Some(vis) = req.enable_vision_ocr {
            ds.enable_vision_ocr = vis;
        }
        if let Some(inc) = req.include_globs {
            ds.include_globs = inc;
        }
        if let Some(exc) = req.exclude_globs {
            ds.exclude_globs = exc;
        }
        if let Some(sel) = req.selected_paths {
            ds.selected_paths = sel;
        }
        self.catalog.save_data_source(&ds)?;
        Ok(ds)
    }

    pub fn delete_data_source(&self, source_id: &str) -> Result<bool> {
        let _guard = self.write_lock.lock();
        self.catalog.delete_data_source(source_id)
    }

    pub fn sync_data_source(&self, source_id: &str) -> Result<JobRecord> {
        self.sync_data_source_with_options(source_id, false)
    }

    pub fn sync_data_source_with_options(
        &self,
        source_id: &str,
        force_reingest: bool,
    ) -> Result<JobRecord> {
        let ds = self.catalog.get_data_source(source_id)?;
        self.ingest_source(IngestSourceRequest {
            source_uri: ds.source_uri,
            bucket: ds.bucket,
            source_id: Some(ds.source_id),
            selected_paths: ds.selected_paths,
            keep_in_place: ds.keep_in_place,
            include_globs: ds.include_globs,
            exclude_globs: ds.exclude_globs,
            metadata: ds.metadata,
            index_now: true,
            max_file_bytes: None,
            extract_archives: ds.extract_archives,
            enable_vision_ocr: ds.enable_vision_ocr,
            force_reingest,
        })
    }

    /// Retires all active stale (non-locked) Derived memories in `bucket`.
    pub fn shed_stale_memories(&self, bucket: &str) -> Result<ShedStaleReport> {
        validate_bucket(bucket)?;
        let _guard = self.write_lock.lock();
        let epoch = self.catalog.meta()?.current_epoch;
        let mems = self.catalog.list_tier1_memories(bucket)?;
        let mut shed_memory_ids = Vec::new();
        let mut skipped_locked = 0usize;
        for m in mems {
            if !m.retired && m.stale {
                if m.pinned {
                    skipped_locked += 1;
                    continue;
                }
                let _ = self.catalog.retire_tier1_memory(bucket, &m.memory_id, epoch)?;
                shed_memory_ids.push(m.memory_id);
            }
        }
        Ok(ShedStaleReport {
            bucket: bucket.to_string(),
            shed_count: shed_memory_ids.len(),
            skipped_locked,
            shed_memory_ids,
        })
    }

    pub fn list_jobs(&self, kind: Option<JobKind>, limit: usize) -> Result<Vec<JobRecord>> {
        self.catalog.list_jobs(kind, limit)
    }

    pub fn get_job(&self, job_id: &str) -> Result<JobRecord> {
        self.catalog.get_job(job_id)
    }

    /// Soft-deletes the latest pointer for `(bucket, key)` and propagates `stale = true`
    /// to dependent Tier 1 memories while leaving raw CAS blobs intact.
    /// Returns `(deleted_version_id, stale_memories_marked)`.
    pub fn delete_object(&self, bucket: &str, key: &str) -> Result<(String, usize)> {
        validate_bucket(bucket)?;
        validate_key(key)?;
        let _guard = self.write_lock.lock();
        let epoch = self.catalog.meta()?.current_epoch;
        self.catalog.delete_object_latest(bucket, key, epoch)
    }

    pub fn index_pending(&self, bucket: Option<&str>) -> Result<usize> {
        if let Some(b) = bucket {
            validate_bucket(b)?;
        }
        let _guard = self.write_lock.lock();
        let pending = self.catalog.list_pending_versions(bucket)?;
        let mut count = 0usize;
        for (b, k, vid) in pending {
            self.index_version_locked(&b, &k, &vid, None, None, None)?;
            count += 1;
        }
        Ok(count)
    }

    pub fn get_object(
        &self,
        bucket: &str,
        key: &str,
        version_id: Option<&str>,
    ) -> Result<(ObjectVersion, Vec<u8>)> {
        validate_bucket(bucket)?;
        validate_key(key)?;
        let vid = self.catalog.resolve_version_id(bucket, key, version_id)?;
        let rec = self.catalog.get_version_record(bucket, key, &vid)?;
        let data = self.read_object_bytes(&rec)?;
        Ok((ObjectVersion::from(&rec), data))
    }

    pub fn list_object_versions(&self, bucket: &str, key: &str) -> Result<Vec<ObjectVersion>> {
        validate_bucket(bucket)?;
        validate_key(key)?;
        let recs = self.catalog.list_object_versions(bucket, key)?;
        Ok(recs.iter().map(ObjectVersion::from).collect())
    }

    pub fn get_index_status(
        &self,
        bucket: &str,
        key: &str,
        version_id: Option<&str>,
    ) -> Result<IndexStatusInfo> {
        validate_bucket(bucket)?;
        validate_key(key)?;
        let vid = self.catalog.resolve_version_id(bucket, key, version_id)?;
        let rec = self.catalog.get_version_record(bucket, key, &vid)?;
        Ok(IndexStatusInfo {
            bucket: rec.bucket,
            key: rec.key,
            version_id: rec.version_id,
            index_status: rec.index_status,
            span_count: rec.span_count,
            error: rec.index_error,
            manifest_hash: rec.manifest_hash,
        })
    }

    pub fn get_spans(
        &self,
        bucket: &str,
        key: &str,
        version_id: Option<&str>,
    ) -> Result<Vec<SpanRecord>> {
        validate_bucket(bucket)?;
        validate_key(key)?;
        let vid = self.catalog.resolve_version_id(bucket, key, version_id)?;
        self.catalog.get_version_spans(bucket, key, &vid)
    }

    pub fn hydrate_source_ref(&self, source_ref: &SourceRef) -> Result<String> {
        // Fast path for rich/binary documents (PDF, DOCX, XLSX, PPTX, EPUB, ZIP, Image):
        // return the stored extracted chunk text directly while keeping the original file in place.
        if let Ok(Some(span)) = self.catalog.get_span(&source_ref.bucket, &source_ref.span_id) {
            if let Some(txt) = span.extracted_text {
                return Ok(txt);
            }
        }
        let (_, bytes) = self.get_object(
            &source_ref.bucket,
            &source_ref.key,
            Some(&source_ref.version_id),
        )?;
        if source_ref.byte_end > bytes.len() || source_ref.byte_start > source_ref.byte_end {
            return Err(RuminexError::CorruptData(format!(
                "source_ref byte range {}..{} out of bounds (len={})",
                source_ref.byte_start,
                source_ref.byte_end,
                bytes.len()
            )));
        }
        let slice = &bytes[source_ref.byte_start..source_ref.byte_end];
        String::from_utf8(slice.to_vec())
            .map_err(|e| RuminexError::CorruptData(format!("hydrated span invalid utf8: {e}")))
    }

    /// Returns `(ObjectVersion, display_text, is_extracted, drifted)` for UI/API viewers.
    /// For UTF-8 text files, returns the verbatim file bytes as UTF-8.
    /// For binary-container documents (PDF, DOCX, XLSX, PPTX, EPUB, ZIP, Image), returns the
    /// reconstructed extracted text aligned to `SpanRecord.source_ref.byte_start..byte_end`
    /// while still checking the live on-disk BLAKE3 hash for drift!
    pub fn get_object_display_text(
        &self,
        bucket: &str,
        key: &str,
        version_id: Option<&str>,
    ) -> Result<(ObjectVersion, String, bool, bool)> {
        validate_bucket(bucket)?;
        validate_key(key)?;
        let vid = self.catalog.resolve_version_id(bucket, key, version_id)?;
        let rec = self.catalog.get_version_record(bucket, key, &vid)?;
        let raw = self.read_object_bytes(&rec)?;
        let drifted = rec.storage_mode == StorageMode::Reference
            && blake3::hash(&raw).to_hex().as_str() != rec.content_hash.as_str();
        let ver = ObjectVersion::from(&rec);

        let spans = self.catalog.get_version_spans(bucket, key, &vid).unwrap_or_default();
        if spans.iter().any(|s| s.extracted_text.is_some()) {
            let mut ordered = spans;
            ordered.sort_by_key(|s| s.ordinal);
            let joined = ordered
                .iter()
                .filter_map(|s| s.extracted_text.as_deref())
                .collect::<Vec<_>>()
                .join("\n\n");
            return Ok((ver, joined, true, drifted));
        }

        let text = String::from_utf8_lossy(&raw).into_owned();
        Ok((ver, text, false, drifted))
    }

    // -----------------------------------------------------------------------
    // Tier 1 Derived Memories & Lineage Graph
    // -----------------------------------------------------------------------

    pub fn create_derived_memory(&self, req: CreateDerivedMemoryRequest) -> Result<Tier1Memory> {
        validate_bucket(&req.bucket)?;
        if req.text.trim().is_empty() {
            return Err(RuminexError::InvalidInput(
                "derived memory text must not be empty".to_string(),
            ));
        }
        if req.source_refs.is_empty() {
            return Err(RuminexError::InvalidInput(
                "derived memory must include at least one SourceRef for truth grounding".to_string(),
            ));
        }

        let _guard = self.write_lock.lock();
        let epoch = self.catalog.meta()?.current_epoch;
        let now_ms = Utc::now().timestamp_millis();
        let embedding = self.current_embedder().embed(&req.text)?;
        let memory_id = format!("mem_{}", &Uuid::now_v7().simple().to_string()[..24]);

        let keys: Vec<String> = req.source_refs.iter().map(|r| r.key.clone()).collect();
        let kb = LocalKnowledgeExtractor::extract_local(&[], &[req.text.clone()], &keys);
        let statement_hash = canonical_statement_hash(&req.text);
        let mem = Tier1Memory {
            memory_id: memory_id.clone(),
            bucket: req.bucket.clone(),
            kind: req.kind,
            title: kb.title,
            text: req.text,
            facts: kb.facts,
            entities: kb.entities,
            extractor: "manual".to_string(),
            statement_hash,
            reinforcement_count: 1,
            vitality: 1.0,
            embedding,
            confidence: req.confidence.clamp(0.0, 1.0),
            rumination_epoch: epoch,
            stale: false,
            stale_epoch: None,
            stale_reason: None,
            retired: false,
            retired_epoch: None,
            hit_count: 0,
            miss_streak: 0,
            created_at_ms: now_ms,
            last_hit_at_ms: None,
            source_refs: req.source_refs.clone(),
            metadata: req.metadata,
            cluster_tags: req.cluster_tags,
            pinned: false,
            valid_from_ms: Some(now_ms),
            valid_until_ms: None,
        };

        let mut edges = Vec::with_capacity(req.source_refs.len());
        for sr in &req.source_refs {
            let edge_id = format!(
                "ed_drv_{}",
                &blake3::hash(format!("{}\0{memory_id}\0{}", req.bucket, sr.span_id).as_bytes())
                    .to_hex()[..20]
            );
            edges.push(GraphEdge {
                edge_id,
                bucket: req.bucket.clone(),
                kind: EdgeKind::DerivedFrom,
                from_id: memory_id.clone(),
                to_id: sr.span_id.clone(),
                weight: 1.0,
                epoch,
                created_at_ms: now_ms,
                metadata: {
                    let mut m = Metadata::new();
                    m.insert("key".to_string(), sr.key.clone());
                    m.insert("version_id".to_string(), sr.version_id.clone());
                    m
                },
            });
        }

        self.catalog.insert_tier1_memory(&mem, &edges)?;
        Ok(mem)
    }

    pub fn get_memory(&self, bucket: &str, memory_id: &str) -> Result<Tier1Memory> {
        validate_bucket(bucket)?;
        self.catalog
            .get_tier1_memory(bucket, memory_id)?
            .ok_or_else(|| RuminexError::NotFound(format!("memory {bucket}/{memory_id}")))
    }

    pub fn list_memories(
        &self,
        bucket: &str,
        include_retired: bool,
    ) -> Result<Vec<Tier1Memory>> {
        validate_bucket(bucket)?;
        let mut mems = self.catalog.list_tier1_memories(bucket)?;
        if !include_retired {
            mems.retain(|m| !m.retired);
        }
        mems.sort_by(|a, b| b.created_at_ms.cmp(&a.created_at_ms));
        Ok(mems)
    }

    pub fn retire_memory(&self, bucket: &str, memory_id: &str) -> Result<Tier1Memory> {
        validate_bucket(bucket)?;
        let _guard = self.write_lock.lock();
        let epoch = self.catalog.meta()?.current_epoch;
        self.catalog.retire_tier1_memory(bucket, memory_id, epoch)
    }

    pub fn restore_memory(&self, bucket: &str, memory_id: &str) -> Result<Tier1Memory> {
        validate_bucket(bucket)?;
        let _guard = self.write_lock.lock();
        self.catalog.restore_tier1_memory(bucket, memory_id)
    }

    /// Updates an existing Derived Atomic Statement's title, prose, kind, immortal pin lock,
    /// or bi-temporal validity window, re-embedding cleanly when text changes.
    pub fn update_memory(
        &self,
        bucket: &str,
        memory_id: &str,
        req: UpdateDerivedMemoryRequest,
    ) -> Result<Tier1Memory> {
        validate_bucket(bucket)?;
        let _guard = self.write_lock.lock();
        let mut mem = self
            .catalog
            .get_tier1_memory(bucket, memory_id)?
            .ok_or_else(|| RuminexError::NotFound(format!("memory {bucket}/{memory_id}")))?;
        let mut text_changed = false;
        if let Some(t) = req.title {
            let clean = t.trim().to_string();
            if !clean.is_empty() {
                mem.title = clean;
                text_changed = true;
            }
        }
        if let Some(txt) = req.text {
            let clean = txt.trim().to_string();
            if !clean.is_empty() {
                mem.text = clean.clone();
                mem.facts = vec![clean.clone()];
                mem.statement_hash = canonical_statement_hash(&clean);
                text_changed = true;
            }
        }
        if let Some(k) = req.kind {
            let clean = k.trim().to_ascii_lowercase();
            if !clean.is_empty() {
                mem.kind = clean;
            }
        }
        if let Some(pin) = req.pinned {
            mem.pinned = pin;
            if pin && !mem.retired {
                mem.vitality = 1.0;
                mem.miss_streak = 0;
            }
        }
        if req.valid_until_ms.is_some() {
            mem.valid_until_ms = req.valid_until_ms;
        }
        if text_changed {
            let embed_input = format!("{} {}", mem.title, mem.text);
            mem.embedding = self.current_embedder().embed(&embed_input)?;
        }
        self.catalog.insert_tier1_memory(&mem, &[])?;
        Ok(mem)
    }

    /// Ingests an agent conversation episode (`episodes/{session_id}.md`) with agent/user/session
    /// metadata and optionally distills it immediately into Derived Atomic Statements.
    pub fn put_episode(&self, req: PutEpisodeRequest) -> Result<EpisodeResult> {
        validate_bucket(&req.bucket)?;
        if req.session_id.trim().is_empty() || req.turns.is_empty() {
            return Err(RuminexError::InvalidInput(
                "episode requires non-empty session_id and at least one turn".to_string(),
            ));
        }
        let mut body = format!("# Episode {}\n\n", req.session_id.trim());
        for (idx, turn) in req.turns.iter().enumerate() {
            body.push_str(&format!(
                "## Turn {} ({})\n\n{}\n\n",
                idx + 1,
                turn.role.trim(),
                turn.content.trim()
            ));
        }
        let mut meta = Metadata::new();
        meta.insert("type".to_string(), "episode".to_string());
        meta.insert("session_id".to_string(), req.session_id.trim().to_string());
        if let Some(ref a) = req.agent_id {
            if !a.trim().is_empty() {
                meta.insert("agent_id".to_string(), a.trim().to_string());
            }
        }
        if let Some(ref u) = req.user_id {
            if !u.trim().is_empty() {
                meta.insert("user_id".to_string(), u.trim().to_string());
            }
        }
        let key = format!("episodes/{}.md", req.session_id.trim());
        let ver = self.put_object(&req.bucket, &key, body.as_bytes(), meta.clone(), true)?;

        let distilled = if req.auto_distill {
            // Heat episode spans once so session-end distillation promotes key claims cleanly
            let q = req
                .turns
                .iter()
                .rev()
                .take(3)
                .map(|t| t.content.as_str())
                .collect::<Vec<_>>()
                .join(" ");
            let _ = self.recall(RecallOptions {
                query: q,
                bucket: req.bucket.clone(),
                filters: meta,
                tier_policy: TierPolicy::IngestedOnly,
                top_k: 4,
                ..Default::default()
            });
            Some(self.distill(&req.bucket, "session_end", Some(1), None, Some(20), false)?)
        } else {
            None
        };

        Ok(EpisodeResult {
            version: ver,
            distilled,
        })
    }

    /// Dry-run Distill preview: computes exact hot Core groups + nearest-neighbor expansions,
    /// estimated LLM token usage, and fading leaves queued to shed — with zero LLM calls.
    pub fn preview_distill(
        &self,
        bucket: &str,
        min_core_hits: Option<u64>,
        max_candidates: Option<usize>,
    ) -> Result<DistillPreview> {
        validate_bucket(bucket)?;
        let sched = self.catalog.get_distill_schedule().unwrap_or_default();
        let min_hits = min_core_hits.unwrap_or(sched.min_core_hits).max(1);
        let max_cands = max_candidates.unwrap_or(sched.max_candidates).max(1);
        let existing_t1 = self.catalog.list_tier1_memories(bucket)?;
        let mut covered_spans: HashSet<String> = HashSet::new();
        let mut fading_to_shed = 0usize;
        for mem in &existing_t1 {
            if !mem.retired && !mem.stale {
                for sr in &mem.source_refs {
                    covered_spans.insert(sr.span_id.clone());
                }
            }
            if !mem.retired
                && !mem.pinned
                && (mem.stale || mem.vitality < sched.min_vitality)
            {
                fading_to_shed += 1;
            }
        }

        let hit_stats = self.catalog.list_span_hit_stats(bucket)?;
        let groups = group_hot_spans(&hit_stats, min_hits, max_cands);
        let latest_versions = self.catalog.list_latest_version_ids(bucket)?;
        self.ensure_vector_store(bucket)?;

        let emb_dim = self.current_embedder().dim();
        let active_core_spans: Vec<SpanRecord> = self
            .catalog
            .list_bucket_spans(bucket)?
            .into_iter()
            .filter(|s| latest_versions.contains(&s.source_ref.version_id))
            .collect();
        let mut active_span_vecs: Vec<(SpanRecord, Vec<f32>)> = Vec::new();
        let mut span_vec_by_id: HashMap<String, Vec<f32>> = HashMap::new();
        {
            let vecs_guard = self.vectors.read();
            if let Some(vs) = vecs_guard.get(bucket) {
                for sp in active_core_spans {
                    let v = if let Some(slot) = sp.vector_slot {
                        vs.get_vector(slot).unwrap_or_else(|_| vec![0.0; emb_dim])
                    } else {
                        vec![0.0; emb_dim]
                    };
                    span_vec_by_id.insert(sp.span_id.clone(), v.clone());
                    active_span_vecs.push((sp, v));
                }
            }
        }

        let mut preview_groups = Vec::new();
        let mut total_hot = 0usize;
        let mut total_nb = 0usize;
        let mut total_tokens = 0usize;

        for group in groups {
            let mut hot_spans = Vec::new();
            for st in &group {
                if covered_spans.contains(&st.span_id) {
                    continue;
                }
                if let Some(sp) = self.catalog.get_span(bucket, &st.span_id)? {
                    if latest_versions.contains(&sp.source_ref.version_id) {
                        hot_spans.push(sp);
                    }
                }
            }
            if hot_spans.is_empty() {
                continue;
            }
            let mut centroid = vec![0.0f32; emb_dim];
            let mut cn = 0usize;
            for sp in &hot_spans {
                if let Some(v) = span_vec_by_id.get(&sp.span_id) {
                    if v.len() == emb_dim {
                        for (c, &x) in centroid.iter_mut().zip(v.iter()) {
                            *c += x;
                        }
                        cn += 1;
                    }
                }
            }
            if cn > 0 {
                l2_normalize(&mut centroid);
            }
            let mut nb_spans = Vec::new();
            if hot_spans.len() < 4 && cn > 0 {
                let hot_ids: HashSet<&str> = hot_spans.iter().map(|s| s.span_id.as_str()).collect();
                let mut nbs: Vec<(f32, &SpanRecord)> = active_span_vecs
                    .iter()
                    .filter(|(sp, _)| {
                        !covered_spans.contains(&sp.span_id) && !hot_ids.contains(sp.span_id.as_str())
                    })
                    .filter_map(|(sp, v)| {
                        let sim = cosine_similarity(&centroid, v);
                        if sim >= 0.35 { Some((sim, sp)) } else { None }
                    })
                    .collect();
                nbs.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.span_id.cmp(&b.1.span_id)));
                for (_, sp) in nbs.into_iter().take(4usize.saturating_sub(hot_spans.len())) {
                    nb_spans.push(sp.clone());
                }
            }

            let mut est_chars = 650usize; // system prompt + existing context overhead
            let mut keys = Vec::new();
            for sp in hot_spans.iter().chain(nb_spans.iter()) {
                covered_spans.insert(sp.span_id.clone());
                est_chars += sp.source_ref.byte_end.saturating_sub(sp.source_ref.byte_start).min(900);
                if !keys.contains(&sp.source_ref.key) {
                    keys.push(sp.source_ref.key.clone());
                }
            }
            let est_toks = (est_chars / 4).max(1);
            total_hot += hot_spans.len();
            total_nb += nb_spans.len();
            total_tokens += est_toks;
            preview_groups.push(DistillPreviewGroup {
                hot_span_ids: hot_spans.into_iter().map(|s| s.span_id).collect(),
                neighbor_span_ids: nb_spans.into_iter().map(|s| s.span_id).collect(),
                keys,
                estimated_tokens: est_toks,
            });
        }

        let ext = self.extractor_info()?;
        Ok(DistillPreview {
            bucket: bucket.to_string(),
            extractor: ext.name,
            groups: preview_groups,
            total_hot_chunks: total_hot,
            total_neighbor_chunks: total_nb,
            total_estimated_tokens: total_tokens,
            fading_to_shed,
        })
    }

    pub fn get_distill_schedule(&self) -> Result<DistillSchedule> {
        self.catalog.get_distill_schedule()
    }

    pub fn set_distill_schedule(&self, schedule: DistillSchedule) -> Result<DistillSchedule> {
        validate_bucket(&schedule.bucket)?;
        let _guard = self.write_lock.lock();
        self.catalog.set_distill_schedule(schedule)
    }

    pub fn list_distill_schedules(&self) -> Result<Vec<DistillSchedule>> {
        self.catalog.list_distill_schedules()
    }

    pub fn create_distill_schedule(&self, mut schedule: DistillSchedule) -> Result<DistillSchedule> {
        validate_bucket(&schedule.bucket)?;
        schedule.schedule_id = format!("sch_{}", &Uuid::now_v7().simple().to_string()[..12]);
        let _guard = self.write_lock.lock();
        self.catalog.upsert_distill_schedule(schedule)
    }

    pub fn update_distill_schedule(
        &self,
        schedule_id: &str,
        mut schedule: DistillSchedule,
    ) -> Result<DistillSchedule> {
        validate_bucket(&schedule.bucket)?;
        schedule.schedule_id = schedule_id.to_string();
        let _guard = self.write_lock.lock();
        self.catalog.upsert_distill_schedule(schedule)
    }

    pub fn delete_distill_schedule(&self, schedule_id: &str) -> Result<bool> {
        let _guard = self.write_lock.lock();
        self.catalog.delete_distill_schedule(schedule_id)
    }

    pub fn run_distill_schedule(
        &self,
        schedule_id: &str,
        trigger: &str,
    ) -> Result<DistillRunRecord> {
        let mut sched = self.catalog.get_distill_schedule_by_id(schedule_id)?;
        let rec = self.distill(
            &sched.bucket,
            trigger,
            Some(sched.min_core_hits),
            Some(sched.shed_after_misses),
            Some(sched.max_candidates),
            true,
        )?;
        let now_ms = Utc::now().timestamp_millis();
        sched.last_run_ms = Some(now_ms);
        sched.next_run_ms = sched.compute_next_run_ms(now_ms);
        let _ = self.catalog.upsert_distill_schedule(sched);
        Ok(rec)
    }

    /// Executes any scheduled job (`Distill`, `Ingest` / Source Sync, `Verify`, `Compact`)
    /// and updates the schedule's `last_run_ms` and `next_run_ms`.
    pub fn run_schedule(&self, schedule_id: &str, trigger: &str) -> Result<JobRecord> {
        let mut sched = self.catalog.get_distill_schedule_by_id(schedule_id)?;
        let job = match sched.job_kind {
            JobKind::Distill => {
                let rec = self.distill(
                    &sched.bucket,
                    trigger,
                    Some(sched.min_core_hits),
                    Some(sched.shed_after_misses),
                    Some(sched.max_candidates),
                    true,
                )?;
                self.catalog.get_job(&rec.run_id).unwrap_or_else(|_| JobRecord {
                    job_id: rec.run_id.clone(),
                    kind: JobKind::Distill,
                    status: JobStatus::Succeeded,
                    bucket: rec.bucket.clone(),
                    source_uri: Some(rec.extractor.clone()),
                    source_id: None,
                    storage_mode: None,
                    started_at_ms: rec.started_at_ms,
                    finished_at_ms: Some(Utc::now().timestamp_millis()),
                    duration_ms: rec.duration_ms as f64,
                    total_items: rec.core_evaluated,
                    succeeded_count: rec.promoted_count,
                    unchanged_count: rec.shed_count,
                    skipped_count: 0,
                    deleted_count: 0,
                    failed_count: 0,
                    chunks_created: rec.edges_linked,
                    summary: format!(
                        "+{} promoted · -{} shed · {} links ({})",
                        rec.promoted_count, rec.shed_count, rec.edges_linked, rec.extractor
                    ),
                    error: None,
                    items: Vec::new(),
                    logs: Vec::new(),
                })
            }
            JobKind::Ingest => {
                if let Some(ref sid) = sched.source_id {
                    self.sync_data_source(sid)?
                } else {
                    let sources = self.list_data_sources(Some(&sched.bucket))?;
                    let started_at_ms = Utc::now().timestamp_millis();
                    let timer = Instant::now();
                    let mut last_job: Option<JobRecord> = None;
                    let mut total_ok = 0usize;
                    let mut total_unch = 0usize;
                    let mut total_del = 0usize;
                    let mut total_fail = 0usize;
                    let mut total_chunks = 0usize;
                    let mut all_items = Vec::new();
                    for ds in &sources {
                        let j = self.sync_data_source(&ds.source_id)?;
                        total_ok += j.succeeded_count;
                        total_unch += j.unchanged_count;
                        total_del += j.deleted_count;
                        total_fail += j.failed_count;
                        total_chunks += j.chunks_created;
                        all_items.extend(j.items.clone());
                        last_job = Some(j);
                    }
                    if sources.len() == 1 {
                        last_job.unwrap()
                    } else {
                        let summary = format!(
                            "{} source(s) · {} ok · {} unchanged · {} deleted · {} failed ({} chunks)",
                            sources.len(),
                            total_ok,
                            total_unch,
                            total_del,
                            total_fail,
                            total_chunks
                        );
                        let job = JobRecord {
                            job_id: format!("job_{}", &Uuid::now_v7().simple().to_string()[..16]),
                            kind: JobKind::Ingest,
                            status: if total_fail == 0 {
                                JobStatus::Succeeded
                            } else if total_ok > 0 || total_unch > 0 || total_del > 0 {
                                JobStatus::Partial
                            } else {
                                JobStatus::Failed
                            },
                            bucket: sched.bucket.clone(),
                            source_uri: Some(format!("{} sources in {}", sources.len(), sched.bucket)),
                            source_id: None,
                            storage_mode: None,
                            started_at_ms,
                            finished_at_ms: Some(Utc::now().timestamp_millis()),
                            duration_ms: timer.elapsed().as_secs_f64() * 1000.0,
                            total_items: all_items.len(),
                            succeeded_count: total_ok,
                            unchanged_count: total_unch,
                            skipped_count: 0,
                            deleted_count: total_del,
                            failed_count: total_fail,
                            chunks_created: total_chunks,
                            summary,
                            error: None,
                            items: all_items,
                            logs: Vec::new(),
                        };
                        let _ = self.catalog.save_job(&job);
                        job
                    }
                }
            }
            JobKind::Verify => {
                let _rep = self.verify()?;
                self.list_jobs(Some(JobKind::Verify), 1)?
                    .into_iter()
                    .next()
                    .ok_or_else(|| RuminexError::Internal("verify job missing".to_string()))?
            }
            JobKind::Compact | JobKind::Reembed => {
                let _rep = self.compact()?;
                self.list_jobs(Some(JobKind::Compact), 1)?
                    .into_iter()
                    .next()
                    .ok_or_else(|| RuminexError::Internal("compact job missing".to_string()))?
            }
        };
        let now_ms = Utc::now().timestamp_millis();
        sched.last_run_ms = Some(now_ms);
        sched.next_run_ms = sched.compute_next_run_ms(now_ms);
        let _ = self.catalog.upsert_distill_schedule(sched);
        Ok(job)
    }

    pub fn list_distill_runs(&self, limit: usize) -> Result<Vec<DistillRunRecord>> {
        self.catalog.list_distill_runs(limit)
    }

    fn effective_extractor_config(&self) -> Result<(ExtractorConfig, String)> {
        if let Some((cfg, src)) = ExtractorConfig::from_env_and_dotenv(&self.root) {
            return Ok((cfg, src));
        }
        let cfg = self.catalog.get_extractor_config()?;
        let src = if cfg.kind == "openai_compatible" {
            "store".to_string()
        } else {
            ".env / default".to_string()
        };
        Ok((cfg, src))
    }

    pub fn extractor_info(&self) -> Result<ExtractorInfo> {
        let (cfg, src) = self.effective_extractor_config()?;
        Ok(cfg.to_info_with_source(&src))
    }

    pub fn set_extractor_config(&self, mut cfg: ExtractorConfig) -> Result<ExtractorInfo> {
        // Preserve previously stored API key if caller edited prompts/tuning without re-typing key
        let incoming_key_empty = cfg
            .api_key
            .as_deref()
            .map(|k| k.trim().is_empty())
            .unwrap_or(true);
        if incoming_key_empty && cfg.normalized_provider() != "local" {
            if let Ok(prev) = self.catalog.get_extractor_config() {
                if prev.normalized_provider() == cfg.normalized_provider()
                    && prev.resolved_base_url() == cfg.resolved_base_url()
                {
                    cfg.api_key = prev.api_key;
                }
            }
        }
        // Validate config before persisting
        let _ = build_knowledge_extractor(&cfg)?;
        let _guard = self.write_lock.lock();
        self.catalog.set_extractor_config(&cfg)?;
        Ok(cfg.to_info_with_source("store"))
    }

    /// Tests an unsaved or active `ExtractorConfig` with a lightweight live probe.
    pub fn test_extractor_config(&self, mut cfg: ExtractorConfig) -> Result<serde_json::Value> {
        let incoming_key_empty = cfg
            .api_key
            .as_deref()
            .map(|k| k.trim().is_empty())
            .unwrap_or(true);
        if incoming_key_empty && cfg.normalized_provider() != "local" {
            if let Ok((prev, _)) = self.effective_extractor_config() {
                if prev.normalized_provider() == cfg.normalized_provider()
                    && prev.resolved_base_url() == cfg.resolved_base_url()
                {
                    cfg.api_key = prev.api_key;
                }
            }
        }
        let start = Instant::now();
        if cfg.normalized_provider() == "local" {
            return Ok(serde_json::json!({
                "ok": true,
                "provider": "local",
                "model": "local-knowledge-v1",
                "latency_ms": start.elapsed().as_millis() as u64,
                "preview": "Offline deterministic extractor ready (0 API calls)"
            }));
        }
        let llm = crate::ruminate::HttpLlmKnowledgeExtractor::from_config(&cfg)?;
        let reply = llm.test_connection()?;
        Ok(serde_json::json!({
            "ok": true,
            "provider": cfg.normalized_provider(),
            "model": cfg.resolved_model().unwrap_or_default(),
            "base_url": cfg.resolved_base_url().unwrap_or_default(),
            "latency_ms": start.elapsed().as_millis() as u64,
            "preview": reply.chars().take(120).collect::<String>()
        }))
    }

    /// Tests an unsaved or active `EmbedderConfig` by embedding a short probe string.
    pub fn test_embedder_config(
        &self,
        cfg: &crate::embedder::EmbedderConfig,
    ) -> Result<serde_json::Value> {
        let start = Instant::now();
        let emb = cfg.build()?;
        let vec = emb.embed("ruminex semantic embedding connectivity probe")?;
        Ok(serde_json::json!({
            "ok": true,
            "name": emb.name(),
            "dim": vec.len(),
            "latency_ms": start.elapsed().as_millis() as u64
        }))
    }

    /// Runs a full Distill cycle (extract knowledge from high-value Core hits into Derived,
    /// link shared entities, shed low-vitality/stale leaves, and record run history).
    pub fn distill(
        &self,
        bucket: &str,
        trigger: &str,
        min_core_hits: Option<u64>,
        shed_after_misses: Option<u64>,
        max_candidates: Option<usize>,
        retire_unused: bool,
    ) -> Result<DistillRunRecord> {
        validate_bucket(bucket)?;
        let start = Instant::now();
        let started_at_ms = Utc::now().timestamp_millis();
        self.begin_job_log_capture();
        let mut sched = self.catalog.get_distill_schedule()?;
        let ext_info = self.extractor_info()?;

        let core_evaluated = self.catalog.list_span_hit_stats(bucket)?.len();
        let edges_before = self.catalog.list_bucket_edges(bucket)?.len();
        self.log_job(format!(
            "Starting {} Distill on bucket '{bucket}' ({core_evaluated} tracked Core chunks, extractor: {})…",
            trigger, ext_info.name
        ));

        let run = self.ruminate(RuminationOptions {
            bucket: bucket.to_string(),
            mode: RuminationMode::ConsolidateAndPrune,
            max_candidates: max_candidates.unwrap_or(sched.max_candidates).max(1),
            min_hits_to_consolidate: min_core_hits.unwrap_or(sched.min_core_hits).max(1),
            retire_unused,
            retire_miss_threshold: shed_after_misses.unwrap_or(sched.shed_after_misses).max(1),
        })?;

        let edges_after = self.catalog.list_bucket_edges(bucket)?.len();
        let duration_ms = start.elapsed().as_millis() as u64;
        let now_ms = Utc::now().timestamp_millis();

        sched.last_run_ms = Some(now_ms);
        sched.next_run_ms = sched.compute_next_run_ms(now_ms);
        let _ = self.catalog.set_distill_schedule(sched);

        let record = DistillRunRecord {
            run_id: format!("dst_{}", &Uuid::now_v7().simple().to_string()[..16]),
            trigger: trigger.to_string(),
            bucket: bucket.to_string(),
            epoch: run.epoch,
            parent_epoch: run.parent_epoch,
            extractor: ext_info.name,
            core_evaluated,
            promoted_count: run.consolidated_memories,
            shed_count: run.retired_memories,
            edges_linked: edges_after.saturating_sub(edges_before),
            created_memory_ids: run.created_memory_ids,
            shed_memory_ids: run.retired_memory_ids,
            started_at_ms,
            duration_ms,
            note: None,
        };
        self.catalog.put_distill_run(&record)?;
        let job_items: Vec<JobItemOutcome> = record
            .created_memory_ids
            .iter()
            .map(|mid| JobItemOutcome {
                key: mid.clone(),
                source_uri: None,
                status: JobItemStatus::Succeeded,
                chunks_created: 1,
                byte_len: 0,
                error: None,
            })
            .collect();
        self.log_job(format!(
            "Distill complete: +{} promoted · -{} shed · {} links ({}ms)",
            record.promoted_count, record.shed_count, record.edges_linked, record.duration_ms
        ));
        let _ = self.catalog.save_job(&JobRecord {
            job_id: record.run_id.clone(),
            kind: JobKind::Distill,
            status: JobStatus::Succeeded,
            bucket: record.bucket.clone(),
            source_uri: Some(record.extractor.clone()),
            source_id: None,
            storage_mode: None,
            started_at_ms: record.started_at_ms,
            finished_at_ms: Some(Utc::now().timestamp_millis()),
            duration_ms: record.duration_ms as f64,
            total_items: record.core_evaluated,
            succeeded_count: record.promoted_count,
            unchanged_count: record.shed_count,
            skipped_count: 0,
            deleted_count: 0,
            failed_count: 0,
            chunks_created: record.edges_linked,
            summary: format!(
                "+{} promoted · -{} shed · {} links ({})",
                record.promoted_count, record.shed_count, record.edges_linked, record.extractor
            ),
            error: None,
            items: job_items,
            logs: self.take_job_logs(),
        });
        Ok(record)
    }

    pub fn list_candidates(&self, bucket: &str, limit: usize) -> Result<Vec<ConsolidationCandidate>> {
        validate_bucket(bucket)?;
        let stats = self.catalog.list_span_hit_stats(bucket)?;
        let mut out = Vec::with_capacity(stats.len().min(limit));
        for st in stats.into_iter().take(limit.max(1)) {
            let span = self.catalog.get_span(bucket, &st.span_id)?;
            let mut co: Vec<(String, u64)> = st.co_hits.into_iter().collect();
            co.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            out.push(ConsolidationCandidate {
                bucket: st.bucket,
                span_id: st.span_id,
                hit_count: st.hit_count,
                last_hit_ms: st.last_hit_ms,
                recent_queries: st.recent_queries,
                co_occurring_spans: co,
                source_ref: span.as_ref().map(|s| s.source_ref.clone()),
                preview: span.map(|s| s.preview),
            });
        }
        Ok(out)
    }

    pub fn get_lineage(&self, bucket: Option<&str>, memory_id: &str) -> Result<LineageView> {
        let (resolved_bucket, memory) = if let Some(b) = bucket {
            validate_bucket(b)?;
            (b.to_string(), self.catalog.get_tier1_memory(b, memory_id)?)
        } else if let Some(mem) = self.catalog.find_tier1_memory_any_bucket(memory_id)? {
            (mem.bucket.clone(), Some(mem))
        } else {
            return Err(RuminexError::NotFound(format!("memory '{memory_id}'")));
        };

        let all_edges = self.catalog.list_bucket_edges(&resolved_bucket)?;
        let mut relevant_nodes: HashSet<String> = HashSet::new();
        relevant_nodes.insert(memory_id.to_string());

        let mut source_refs = Vec::new();
        if let Some(ref mem) = memory {
            for sr in &mem.source_refs {
                relevant_nodes.insert(sr.span_id.clone());
                relevant_nodes.insert(sr.version_id.clone());
            }
            source_refs = mem.source_refs.clone();
        }

        let mut derived_from = Vec::new();
        let mut co_occurs_in_query = Vec::new();
        let mut superseded_by = Vec::new();
        let mut relates_to = Vec::new();
        let mut refined_by = Vec::new();
        let mut supersedes = Vec::new();

        for edge in all_edges {
            let touches =
                relevant_nodes.contains(&edge.from_id) || relevant_nodes.contains(&edge.to_id);
            if !touches {
                continue;
            }
            match edge.kind {
                EdgeKind::DerivedFrom if edge.from_id == memory_id || edge.to_id == memory_id => {
                    derived_from.push(edge);
                }
                EdgeKind::CoOccursInQuery => co_occurs_in_query.push(edge),
                EdgeKind::SupersededBy => superseded_by.push(edge),
                EdgeKind::RelatesTo if edge.from_id == memory_id || edge.to_id == memory_id => {
                    relates_to.push(edge);
                }
                EdgeKind::RefinedBy if edge.from_id == memory_id || edge.to_id == memory_id => {
                    refined_by.push(edge);
                }
                EdgeKind::Supersedes if edge.from_id == memory_id || edge.to_id == memory_id => {
                    supersedes.push(edge);
                }
                _ => {}
            }
        }

        let stale = memory.as_ref().map(|m| m.stale).unwrap_or(false);
        let retired = memory.as_ref().map(|m| m.retired).unwrap_or(false);

        Ok(LineageView {
            bucket: resolved_bucket,
            memory_id: memory_id.to_string(),
            memory,
            stale,
            retired,
            source_refs,
            derived_from,
            co_occurs_in_query,
            superseded_by,
            relates_to,
            refined_by,
            supersedes,
        })
    }

    // -----------------------------------------------------------------------
    // Agent "Get More" Primitives & Bucket Inspection
    // -----------------------------------------------------------------------

    pub fn list_objects(&self, bucket: &str) -> Result<Vec<ObjectSummary>> {
        validate_bucket(bucket)?;
        self.catalog.list_bucket_objects(bucket)
    }

    pub fn list_chunks(&self, bucket: &str, limit: usize) -> Result<Vec<CoreChunkItem>> {
        validate_bucket(bucket)?;
        let latest_versions = self.catalog.list_latest_version_ids(bucket)?;
        let spans = self.catalog.list_bucket_spans(bucket)?;
        let hit_map: HashMap<String, u64> = self
            .catalog
            .list_span_hit_stats(bucket)?
            .into_iter()
            .map(|s| (s.span_id, s.hit_count))
            .collect();
        let distilled_spans: HashSet<String> = self
            .catalog
            .list_tier1_memories(bucket)?
            .into_iter()
            .filter(|m| !m.retired && !m.stale)
            .flat_map(|m| m.source_refs.into_iter().map(|sr| sr.span_id))
            .collect();

        let mut chunks: Vec<CoreChunkItem> = spans
            .into_iter()
            .filter(|sp| latest_versions.contains(&sp.source_ref.version_id))
            .map(|sp| {
                let hit_count = hit_map.get(&sp.span_id).copied().unwrap_or(0);
                let is_distilled = distilled_spans.contains(&sp.span_id);
                let byte_len = sp
                    .source_ref
                    .byte_end
                    .saturating_sub(sp.source_ref.byte_start);
                CoreChunkItem {
                    span_id: sp.span_id,
                    bucket: sp.source_ref.bucket,
                    key: sp.source_ref.key,
                    version_id: sp.source_ref.version_id,
                    ordinal: sp.ordinal,
                    byte_start: sp.source_ref.byte_start,
                    byte_end: sp.source_ref.byte_end,
                    byte_len,
                    content_hash: sp.content_hash,
                    section: sp.section,
                    preview: sp.preview,
                    metadata: sp.metadata,
                    hit_count,
                    is_distilled,
                }
            })
            .collect();

        chunks.sort_by(|a, b| {
            b.hit_count
                .cmp(&a.hit_count)
                .then_with(|| a.key.cmp(&b.key))
                .then_with(|| a.ordinal.cmp(&b.ordinal))
        });
        chunks.truncate(limit.max(1));
        Ok(chunks)
    }

    pub fn list_schemas(&self, bucket: &str) -> Result<Vec<SchemaDefinition>> {
        validate_bucket(bucket)?;
        self.catalog.list_bucket_schemas(bucket)
    }

    /// Expands surrounding context (`before` preceding spans, `after` following spans) around a
    /// hit span within the same immutable object version, hydrating exact text from CAS.
    pub fn expand_span(
        &self,
        bucket: &str,
        key: &str,
        version_id: &str,
        span_id: &str,
        before: usize,
        after: usize,
    ) -> Result<ExpandedSpanWindow> {
        validate_bucket(bucket)?;
        validate_key(key)?;
        let all_spans = self.catalog.get_version_spans(bucket, key, version_id)?;
        let Some(pos) = all_spans.iter().position(|s| s.span_id == span_id) else {
            return Err(RuminexError::NotFound(format!(
                "span {span_id} not found in {bucket}/{key}@{version_id}"
            )));
        };
        let any_extracted = all_spans.iter().any(|s| s.extracted_text.is_some());
        let raw_bytes = if any_extracted {
            Vec::new()
        } else {
            self.get_object(bucket, key, Some(version_id))?.1
        };

        let lo = pos.saturating_sub(before);
        let hi = (pos + after + 1).min(all_spans.len());
        let mut items = Vec::with_capacity(hi - lo);
        for (i, sp) in all_spans[lo..hi].iter().enumerate() {
            let text = if let Some(ref ext) = sp.extracted_text {
                ext.clone()
            } else {
                let slice = raw_bytes
                    .get(sp.source_ref.byte_start..sp.source_ref.byte_end)
                    .unwrap_or(&[]);
                String::from_utf8_lossy(slice).into_owned()
            };
            items.push(ExpandedSpanItem {
                span: sp.clone(),
                text,
                is_target: lo + i == pos,
            });
        }

        Ok(ExpandedSpanWindow {
            bucket: bucket.to_string(),
            key: key.to_string(),
            version_id: version_id.to_string(),
            target_span_id: span_id.to_string(),
            total_spans_in_version: all_spans.len(),
            spans: items,
        })
    }

    /// 1-hop graph traversal from any Tier 1 memory ID or Tier 2 span ID.
    /// Enables agents to follow `RELATES_TO`, `REFINED_BY`, `DERIVED_FROM`, and `CO_OCCURS_IN_QUERY`.
    pub fn neighbors(&self, bucket: &str, node_id: &str, limit: usize) -> Result<NeighborsView> {
        validate_bucket(bucket)?;
        let all_edges = self.catalog.list_bucket_edges(bucket)?;
        let mem_map: HashMap<String, Tier1Memory> = self
            .catalog
            .list_tier1_memories(bucket)?
            .into_iter()
            .map(|m| (m.memory_id.clone(), m))
            .collect();

        let mut out = Vec::new();
        let mut seen: HashSet<(String, EdgeKind)> = HashSet::new();

        for edge in all_edges {
            let (other_id, direction) = if edge.from_id == node_id {
                (edge.to_id.clone(), "outgoing".to_string())
            } else if edge.to_id == node_id {
                (edge.from_id.clone(), "incoming".to_string())
            } else {
                continue;
            };

            if !seen.insert((other_id.clone(), edge.kind)) {
                continue;
            }

            if let Some(mem) = mem_map.get(&other_id) {
                let label = mem
                    .source_refs
                    .first()
                    .map(|r| r.key.clone())
                    .unwrap_or_else(|| mem.kind.clone());
                out.push(NeighborItem {
                    node_id: mem.memory_id.clone(),
                    node_kind: "derived_memory".to_string(),
                    edge_kind: edge.kind,
                    direction,
                    weight: edge.weight,
                    label,
                    text: mem.text.clone(),
                    stale: mem.stale,
                    retired: mem.retired,
                    source_refs: mem.source_refs.clone(),
                });
            } else if let Some(sp) = self.catalog.get_span(bucket, &other_id)? {
                out.push(NeighborItem {
                    node_id: sp.span_id.clone(),
                    node_kind: "span".to_string(),
                    edge_kind: edge.kind,
                    direction,
                    weight: edge.weight,
                    label: format!(
                        "{}[{}:{}]",
                        sp.source_ref.key, sp.source_ref.byte_start, sp.source_ref.byte_end
                    ),
                    text: sp.preview.clone(),
                    stale: sp.superseded_epoch.is_some(),
                    retired: false,
                    source_refs: vec![sp.source_ref],
                });
            }
        }

        out.sort_by(|a, b| {
            b.weight
                .total_cmp(&a.weight)
                .then_with(|| a.node_id.cmp(&b.node_id))
        });
        out.truncate(limit.max(1));

        Ok(NeighborsView {
            bucket: bucket.to_string(),
            node_id: node_id.to_string(),
            neighbors: out,
        })
    }

    /// Returns the bucket's grounded memory graph (Tier 1 memories + connected/hot Tier 2 spans + typed edges).
    pub fn get_bucket_graph(&self, bucket: &str) -> Result<BucketGraph> {
        validate_bucket(bucket)?;
        let epoch = self.catalog.meta()?.current_epoch;
        let mems = self.catalog.list_tier1_memories(bucket)?;
        let edges = self.catalog.list_bucket_edges(bucket)?;
        let hit_stats: HashMap<String, u64> = self
            .catalog
            .list_span_hit_stats(bucket)?
            .into_iter()
            .map(|s| (s.span_id, s.hit_count))
            .collect();

        let mut nodes = Vec::new();
        let mut included_ids: HashSet<String> = HashSet::new();

        for m in &mems {
            let vitality = compute_vitality(m.hit_count, m.miss_streak, m.stale, m.retired);
            let status = if m.retired {
                "retired"
            } else if m.stale {
                "stale"
            } else if vitality < 0.45 {
                "fading"
            } else {
                "active"
            };
            let label = m
                .source_refs
                .first()
                .map(|r| r.key.clone())
                .unwrap_or_else(|| m.memory_id.clone());
            let title = if !m.title.trim().is_empty() {
                m.title.clone()
            } else {
                label.clone()
            };
            included_ids.insert(m.memory_id.clone());
            nodes.push(GraphNode {
                id: m.memory_id.clone(),
                kind: "derived_memory".to_string(),
                statement_kind: m.kind.clone(),
                label,
                title,
                text: m.text.clone(),
                status: status.to_string(),
                hits: m.hit_count,
                confidence: m.confidence,
                vitality,
                miss_streak: m.miss_streak,
                entities: m.entities.clone(),
                facts_count: m.facts.len(),
                reinforcement_count: m.reinforcement_count.max(1),
                epoch: m.rumination_epoch,
                metadata: m.metadata.clone(),
                source_refs: m.source_refs.clone(),
            });
        }

        // Include spans referenced by Tier 1 memories or hot candidates
        let mut span_ids_needed: HashSet<String> = HashSet::new();
        for m in &mems {
            for sr in &m.source_refs {
                span_ids_needed.insert(sr.span_id.clone());
            }
        }
        for (sid, &hc) in &hit_stats {
            if hc >= 1 {
                span_ids_needed.insert(sid.clone());
            }
        }
        let mut sorted_sids: Vec<String> = span_ids_needed.into_iter().collect();
        sorted_sids.sort();
        for sid in sorted_sids.into_iter().take(60) {
            if let Some(sp) = self.catalog.get_span(bucket, &sid)? {
                let hc = hit_stats.get(&sid).copied().unwrap_or(0);
                let status = if hc >= 2 { "hot" } else { "ingested" };
                included_ids.insert(sp.span_id.clone());
                nodes.push(GraphNode {
                    id: sp.span_id.clone(),
                    kind: "span".to_string(),
                    statement_kind: "chunk".to_string(),
                    label: format!(
                        "{}[{}:{}]",
                        sp.source_ref.key, sp.source_ref.byte_start, sp.source_ref.byte_end
                    ),
                    title: sp
                        .section
                        .clone()
                        .unwrap_or_else(|| sp.source_ref.key.clone()),
                    text: sp.preview.clone(),
                    status: status.to_string(),
                    hits: hc,
                    confidence: 1.0,
                    vitality: 1.0,
                    miss_streak: 0,
                    entities: Vec::new(),
                    facts_count: 0,
                    reinforcement_count: 0,
                    epoch: sp.ingested_epoch,
                    metadata: sp.metadata.clone(),
                    source_refs: vec![sp.source_ref],
                });
            }
        }

        let filtered_edges: Vec<GraphEdge> = edges
            .into_iter()
            .filter(|e| included_ids.contains(&e.from_id) && included_ids.contains(&e.to_id))
            .collect();

        Ok(BucketGraph {
            bucket: bucket.to_string(),
            epoch,
            nodes,
            edges: filtered_edges,
        })
    }

    /// Computes a historical or live snapshot for `bucket` at `epoch` (powers the Epoch Time-Travel Concentric Circles).
    pub fn get_epoch_snapshot(&self, bucket: &str, epoch: u64) -> Result<EpochSnapshot> {
        validate_bucket(bucket)?;
        let current_epoch = self.catalog.meta()?.current_epoch;
        let is_historical = epoch < current_epoch;

        let mems = self.catalog.list_tier1_memories(bucket)?;
        let mut tier1_active = 0usize;
        let mut tier1_stale = 0usize;
        let mut tier1_retired = 0usize;
        let mut tier1_bytes = 0u64;

        for m in &mems {
            if m.rumination_epoch > epoch {
                continue;
            }
            let est_bytes = (m.text.len() + m.embedding.len() * 4 + 256) as u64;
            tier1_bytes += est_bytes;
            let retired_at = if is_historical {
                m.retired_epoch.map_or(false, |re| epoch >= re)
            } else {
                m.retired
            };
            let stale_at = if is_historical {
                m.stale_epoch.map_or(false, |se| epoch >= se)
            } else {
                m.stale
            };
            if retired_at {
                tier1_retired += 1;
            } else {
                tier1_active += 1;
                if stale_at {
                    tier1_stale += 1;
                }
            }
        }

        let versions = self.catalog.list_bucket_versions(bucket)?;
        let mut visible_keys: HashSet<String> = HashSet::new();
        let mut tier2_bytes = 0u64;
        for v in &versions {
            if v.ingested_epoch <= epoch {
                tier2_bytes += v.byte_len;
                if v.superseded_epoch.map_or(true, |se| epoch < se) {
                    visible_keys.insert(v.key.clone());
                }
            }
        }

        let all_spans = self.catalog.list_bucket_spans(bucket)?;
        let mut tier2_spans = 0usize;
        let mut domains: std::collections::BTreeMap<String, usize> =
            std::collections::BTreeMap::new();
        for sp in &all_spans {
            if sp.ingested_epoch <= epoch && sp.superseded_epoch.map_or(true, |se| epoch < se) {
                tier2_spans += 1;
                let dom = sp
                    .metadata
                    .get("domain")
                    .or_else(|| sp.metadata.get("topic"))
                    .cloned()
                    .unwrap_or_else(|| {
                        sp.source_ref
                            .key
                            .split_once('/')
                            .map(|(d, _)| d.to_string())
                            .unwrap_or_else(|| "general".to_string())
                    });
                *domains.entry(dom).or_insert(0) += 1;
            }
        }

        let (tier1_hits, tier2_hits, escalations, candidates_pruned, candidates_scanned, t1_lat, t2_lat) =
            if !is_historical {
                let tel = self.catalog.get_bucket_telemetry(bucket)?;
                let t1_avg = if tel.tier1_hits > 0 {
                    tel.tier1_latency_sum_ms / tel.tier1_hits as f64
                } else {
                    0.0
                };
                let t2_avg = if tel.tier2_hits > 0 {
                    tel.tier2_latency_sum_ms / tel.tier2_hits as f64
                } else {
                    0.0
                };
                (
                    tel.tier1_hits,
                    tel.tier2_hits,
                    tel.escalations,
                    tel.total_pruned_candidates,
                    tel.total_scanned_candidates,
                    t1_avg,
                    t2_avg,
                )
            } else {
                // Reconstruct historical epoch traffic deterministically from logged query traces
                let traces = self.catalog.list_query_traces(bucket, Some(epoch))?;
                let mut t1_h = 0u64;
                let mut t2_h = 0u64;
                let mut esc = 0u64;
                let mut pr = 0u64;
                let mut sc = 0u64;
                let mut t1_sum = 0.0;
                let mut t2_sum = 0.0;
                for tr in traces {
                    if tr.served_tier == MemoryTier::Derived {
                        t1_h += 1;
                        t1_sum += tr.latency_ms;
                    } else {
                        t2_h += 1;
                        t2_sum += tr.latency_ms;
                    }
                    if tr.escalated {
                        esc += 1;
                    }
                    pr += tr.candidates_pruned as u64;
                    sc += tr.candidates_scanned as u64;
                }
                (
                    t1_h,
                    t2_h,
                    esc,
                    pr,
                    sc,
                    if t1_h > 0 { t1_sum / t1_h as f64 } else { 0.0 },
                    if t2_h > 0 { t2_sum / t2_h as f64 } else { 0.0 },
                )
            };

        let hot_candidates = self
            .catalog
            .list_span_hit_stats(bucket)?
            .into_iter()
            .filter(|s| s.hit_count >= 2)
            .count();

        Ok(EpochSnapshot {
            bucket: bucket.to_string(),
            epoch,
            current_epoch,
            tier1_active,
            tier1_stale,
            tier1_retired,
            tier1_hits,
            tier1_bytes,
            tier2_objects: visible_keys.len(),
            tier2_spans,
            tier2_hits,
            tier2_bytes,
            escalations,
            candidates_pruned,
            candidates_scanned,
            tier1_avg_latency_ms: t1_lat,
            tier2_avg_latency_ms: t2_lat,
            domains,
            hot_candidates,
        })
    }

    // -----------------------------------------------------------------------
    // Tiered Hybrid Recall (Tier 1 -> Tier 2 Escalation + Pruning)
    // -----------------------------------------------------------------------

    pub fn recall(&self, options: RecallOptions) -> Result<RecallResponse> {
        let start = Instant::now();
        validate_bucket(&options.bucket)?;

        let meta = self.catalog.meta()?;
        let is_replay = options.at_epoch.is_some();
        let epoch = options.at_epoch.unwrap_or(meta.current_epoch);
        let top_k = options.top_k.max(1);
        let query_vec = self.current_embedder().embed(&options.query)?;
        let query_tokens = tokenize(&options.query);

        // Phase 1: Tier 1 Derived Memory Search (unless IngestedOnly)
        let is_blended = options.tier_policy == TierPolicy::Blended;
        let mut missed_tier1_ids: Vec<String> = Vec::new();
        let mut blended_derived_hits: Vec<RecallHit> = Vec::new();
        let mut blended_covered_span_ids: HashSet<String> = HashSet::new();
        let mut blended_active_t1_ids: Vec<String> = Vec::new();
        let mut blended_t1_scanned: usize = 0;

        if options.tier_policy != TierPolicy::IngestedOnly {
            let all_t1 = self.catalog.list_tier1_memories(&options.bucket)?;
            let active_t1: Vec<Tier1Memory> = all_t1
                .into_iter()
                .filter(|m| {
                    let temporal_ok = match options.as_of_ms {
                        Some(t) => {
                            m.valid_from_ms.map_or(true, |f| t >= f)
                                && m.valid_until_ms.map_or(true, |u| t <= u)
                        }
                        None => true,
                    };
                    is_tier1_visible_at(m, epoch, is_replay)
                        && temporal_ok
                        && matches_filters(&m.metadata, &options.filters)
                })
                .collect();

            let active_t1_ids: Vec<String> =
                active_t1.iter().map(|m| m.memory_id.clone()).collect();
            let t1_scanned = active_t1.len();

            let mut t1_scored: Vec<(f32, f32, f32, Tier1Memory)> =
                Vec::with_capacity(active_t1.len());
            for mem in active_t1 {
                let vec_sim = cosine_similarity(&query_vec, &mem.embedding).max(0.0);
                let lex_haystack = format!(
                    "{} {} {} {} {}",
                    mem.title,
                    mem.text,
                    mem.facts.join(" "),
                    mem.entities.join(" "),
                    mem.cluster_tags.join(" ")
                );
                let lex_ov = token_overlap_score(&query_tokens, &lex_haystack);
                let relevance = (0.45 * vec_sim + 0.55 * lex_ov).clamp(0.0, 1.0);
                let eff_conf = (relevance.sqrt() * mem.confidence).clamp(0.0, 1.0);
                if eff_conf > 0.0 || options.query.trim().is_empty() {
                    let conf = if options.query.trim().is_empty() {
                        mem.confidence
                    } else {
                        eff_conf
                    };
                    t1_scored.push((conf, lex_ov, vec_sim, mem));
                }
            }

            t1_scored.sort_by(|a, b| {
                b.0.total_cmp(&a.0)
                    .then_with(|| a.3.memory_id.cmp(&b.3.memory_id))
            });

            if is_blended {
                blended_active_t1_ids = active_t1_ids;
                blended_t1_scanned = t1_scanned;
                let edge_neighbors = self.build_related_index(&options.bucket)?;
                for (conf, lex_ov, vec_sim, mem) in t1_scored {
                    let matched = options.query.trim().is_empty()
                        || (conf >= 0.25 && (lex_ov > 0.0 || vec_sim >= 0.25));
                    if !matched {
                        continue;
                    }
                    // Exclude every Core chunk cited by a matching Derived statement from Core results
                    for sr in &mem.source_refs {
                        blended_covered_span_ids.insert(sr.span_id.clone());
                    }
                    if blended_derived_hits.len() < top_k {
                        let evidence = if options.hydrate_evidence {
                            if let Some(first_sr) = mem.source_refs.first() {
                                self.hydrate_source_ref(first_sr).ok()
                            } else {
                                None
                            }
                        } else {
                            None
                        };
                        let related_ids = edge_neighbors
                            .get(&mem.memory_id)
                            .cloned()
                            .unwrap_or_default();
                        blended_derived_hits.push(RecallHit {
                            id: mem.memory_id,
                            tier: MemoryTier::Derived,
                            kind: mem.kind,
                            score: conf,
                            lexical_score: lex_ov,
                            vector_score: vec_sim,
                            confidence: conf,
                            title: mem.title,
                            text: mem.text,
                            facts: mem.facts,
                            entities: mem.entities,
                            evidence,
                            source_refs: mem.source_refs,
                            metadata: mem.metadata,
                            stale: mem.stale,
                            related_ids,
                        });
                    }
                }
            } else {
                let best_passes = t1_scored
                    .first()
                    .map(|(conf, _, _, mem)| {
                        *conf >= options.min_confidence && !mem.source_refs.is_empty()
                    })
                    .unwrap_or(false);

                if options.tier_policy == TierPolicy::DerivedOnly || best_passes {
                    let threshold = if options.tier_policy == TierPolicy::DerivedOnly {
                        0.0
                    } else {
                        (options.min_confidence * 0.65).min(options.min_confidence)
                    };

                    let mut hits = Vec::new();
                    let mut hit_ids = Vec::new();

                    let edge_neighbors = self.build_related_index(&options.bucket)?;
                    for (conf, lex_ov, vec_sim, mem) in t1_scored.into_iter().take(top_k) {
                        if conf < threshold {
                            continue;
                        }
                        let evidence = if options.hydrate_evidence {
                            if let Some(first_sr) = mem.source_refs.first() {
                                self.hydrate_source_ref(first_sr).ok()
                            } else {
                                None
                            }
                        } else {
                            None
                        };
                        let related_ids = edge_neighbors
                            .get(&mem.memory_id)
                            .cloned()
                            .unwrap_or_default();
                        hit_ids.push(mem.memory_id.clone());
                        hits.push(RecallHit {
                            id: mem.memory_id,
                            tier: MemoryTier::Derived,
                            kind: mem.kind,
                            score: conf,
                            lexical_score: lex_ov,
                            vector_score: vec_sim,
                            confidence: conf,
                            title: mem.title,
                            text: mem.text,
                            facts: mem.facts,
                            entities: mem.entities,
                            evidence,
                            source_refs: mem.source_refs,
                            metadata: mem.metadata,
                            stale: mem.stale,
                            related_ids,
                        });
                    }

                    let latency_ms = start.elapsed().as_secs_f64() * 1000.0;
                    let resp = RecallResponse {
                        query: options.query.clone(),
                        bucket: options.bucket.clone(),
                        epoch,
                        tier_policy: options.tier_policy,
                        served_tier: MemoryTier::Derived,
                        escalated: false,
                        candidates_scanned: t1_scanned,
                        candidates_pruned: 0,
                        deduped_core_count: 0,
                        latency_ms,
                        hits,
                    };

                    if !is_replay {
                        let _ = self.catalog.record_tier1_recall_telemetry(
                            &options.bucket,
                            &hit_ids,
                            &active_t1_ids,
                            t1_scanned,
                            0,
                            latency_ms,
                        );
                        if options.log_replay {
                            let _ = self.log_query_trace(&options, &resp);
                        }
                    }
                    return Ok(resp);
                }

                // Tier 1 missed or scored below min_confidence -> escalate to Tier 2
                missed_tier1_ids = active_t1_ids;
            }
        }

        // Phase 2: Tier 2 Ingested Retrieval (Prune via metadata + routing clusters + Tantivy -> Exact rerank)
        let escalated = options.tier_policy == TierPolicy::DerivedThenIngested;
        let latest_versions = if !is_replay {
            Some(self.catalog.list_latest_version_ids(&options.bucket)?)
        } else {
            None
        };

        let is_span_visible = |s: &SpanRecord| -> bool {
            let vis = if let Some(ref latest) = latest_versions {
                latest.contains(&s.source_ref.version_id)
            } else {
                s.ingested_epoch <= epoch && s.superseded_epoch.map_or(true, |sup| epoch < sup)
            };
            vis && matches_filters(&s.metadata, &options.filters)
        };

        let (candidates, candidates_pruned, lexical_map): (
            Vec<SpanRecord>,
            usize,
            HashMap<String, f32>,
        ) = if options.exact {
            // Exact mode: score every predicate-matching visible span without heuristic pruning
            let active_spans: Vec<SpanRecord> = self
                .catalog
                .list_bucket_spans(&options.bucket)?
                .into_iter()
                .filter(&is_span_visible)
                .collect();

            let lex_limit = active_spans.len().max(top_k * 25).max(200);
            let lexical_hits = self.search_lexical(
                &options.bucket,
                &options.query,
                &options.filters,
                lex_limit,
            )?;
            let lex_map: HashMap<String, f32> = lexical_hits
                .into_iter()
                .map(|h| (h.span_id, h.bm25_score))
                .collect();

            (active_spans, 0, lex_map)
        } else {
            // Pruned-then-exact path: avoids loading full corpus into RAM!
            // 1. Check epoch routing clusters
            let clusters = self
                .catalog
                .get_routing_clusters_at_epoch(&options.bucket, epoch)?;
            let clustered_span_ids: HashSet<String> = clusters
                .iter()
                .flat_map(|c| c.span_ids.iter().cloned())
                .collect();
            let total_clustered_spans = clustered_span_ids.len();
            let routed_span_set: Option<HashSet<String>> = if clusters.len() >= 2 {
                Some(select_routing_cluster_spans(
                    &clusters,
                    &query_vec,
                    &query_tokens,
                ))
            } else {
                None
            };

            // 2. Tantivy lexical BM25 + metadata predicate pruning
            let lex_limit = (top_k * 25).max(200);
            let lexical_hits = self.search_lexical(
                &options.bucket,
                &options.query,
                &options.filters,
                lex_limit,
            )?;
            let lex_map: HashMap<String, f32> = lexical_hits
                .iter()
                .map(|h| (h.span_id.clone(), h.bm25_score))
                .collect();

            // Fetch visible spans from Tantivy lexical candidates first so newly ingested
            // post-rumination spans (not yet in routing clusters) are never hidden.
            let candidate_ids: Vec<String> = lexical_hits
                .iter()
                .map(|h| h.span_id.clone())
                .collect();

            let visible_lex: Vec<SpanRecord> = self
                .catalog
                .get_spans_by_ids(&options.bucket, &candidate_ids)?
                .into_iter()
                .filter(&is_span_visible)
                .collect();

            let mut surviving: Vec<SpanRecord> = if let Some(ref allowed) = routed_span_set {
                let narrowed: Vec<SpanRecord> = visible_lex
                    .iter()
                    .filter(|sp| {
                        allowed.contains(&sp.span_id)
                            || !clustered_span_ids.contains(&sp.span_id)
                    })
                    .cloned()
                    .collect();
                if !narrowed.is_empty() {
                    narrowed
                } else {
                    visible_lex
                }
            } else {
                visible_lex
            };

            // Fallback when lexical returned 0 matches (e.g., pure semantic/subword match)
            if surviving.is_empty() {
                if let Some(ref allowed) = routed_span_set {
                    let fallback_ids: Vec<String> = allowed.iter().take(500).cloned().collect();
                    surviving = self
                        .catalog
                        .get_spans_by_ids(&options.bucket, &fallback_ids)?
                        .into_iter()
                        .filter(&is_span_visible)
                        .collect();
                } else {
                    let cap = (top_k * 50).max(500);
                    surviving = self
                        .catalog
                        .list_bucket_spans(&options.bucket)?
                        .into_iter()
                        .filter(&is_span_visible)
                        .take(cap)
                        .collect();
                }
            }

            let universe_est = if total_clustered_spans > 0 {
                total_clustered_spans.max(surviving.len())
            } else {
                self.catalog.counts()?.span_count.max(surviving.len())
            };
            let pruned = universe_est.saturating_sub(surviving.len());

            (surviving, pruned, lex_map)
        };

        let candidates_scanned = candidates.len();
        if candidates_scanned == 0 {
            let latency_ms = start.elapsed().as_secs_f64() * 1000.0;
            if is_blended {
                let mut hits = blended_derived_hits;
                hits.truncate(top_k);
                let hit_ids: Vec<String> = hits.iter().map(|h| h.id.clone()).collect();
                let served_tier = if hits.is_empty() {
                    MemoryTier::Ingested
                } else {
                    MemoryTier::Derived
                };
                let resp = RecallResponse {
                    query: options.query.clone(),
                    bucket: options.bucket.clone(),
                    epoch,
                    tier_policy: options.tier_policy,
                    served_tier,
                    escalated: false,
                    candidates_scanned: blended_t1_scanned,
                    candidates_pruned,
                    deduped_core_count: 0,
                    latency_ms,
                    hits,
                };
                if !is_replay {
                    let _ = self.catalog.record_blended_recall_telemetry(
                        &options.bucket,
                        epoch,
                        &options.query,
                        &hit_ids,
                        &blended_active_t1_ids,
                        &[],
                        blended_t1_scanned,
                        candidates_pruned,
                        latency_ms,
                    );
                    if options.log_replay {
                        let _ = self.log_query_trace(&options, &resp);
                    }
                }
                return Ok(resp);
            }
            let resp = RecallResponse {
                query: options.query.clone(),
                bucket: options.bucket.clone(),
                epoch,
                tier_policy: options.tier_policy,
                served_tier: MemoryTier::Ingested,
                escalated,
                candidates_scanned: 0,
                candidates_pruned,
                deduped_core_count: 0,
                latency_ms,
                hits: Vec::new(),
            };
            if !is_replay && options.log_replay {
                let _ = self.log_query_trace(&options, &resp);
            }
            return Ok(resp);
        }

        // Exact similarity + hybrid reranking on surviving candidates via mmap
        self.ensure_vector_store(&options.bucket)?;
        let vectors_guard = self.vectors.read();
        let vec_store = vectors_guard.get(&options.bucket).ok_or_else(|| {
            RuminexError::Internal("vector store missing after initialization".to_string())
        })?;

        let mut scored: Vec<(f32, f32, f32, SpanRecord)> = Vec::with_capacity(candidates.len());
        let mut deduped_core_count = 0usize;
        for span in candidates {
            if is_blended && blended_covered_span_ids.contains(&span.span_id) {
                deduped_core_count += 1;
                continue;
            }
            let bm25 = lexical_map.get(&span.span_id).copied().unwrap_or(0.0);
            let bm25_norm = if bm25 > 0.0 {
                bm25 / (bm25 + 2.0)
            } else {
                0.0
            };

            let vec_sim = if let Some(slot) = span.vector_slot {
                let v = vec_store.get_vector(slot)?;
                cosine_similarity(&query_vec, &v).max(0.0)
            } else {
                0.0
            };

            let combined = if bm25 > 0.0 {
                0.55 * vec_sim + 0.45 * bm25_norm
            } else {
                vec_sim
            };
            if is_blended
                && !options.query.trim().is_empty()
                && bm25 <= 0.0
                && vec_sim < 0.15
            {
                continue;
            }
            scored.push((combined, bm25, vec_sim, span));
        }
        drop(vectors_guard);

        scored.sort_by(|a, b| {
            b.0.total_cmp(&a.0)
                .then_with(|| a.3.span_id.cmp(&b.3.span_id))
        });
        scored.truncate(top_k);

        let mut obj_cache: HashMap<(String, String), Vec<u8>> = HashMap::new();
        let mut hits = Vec::with_capacity(scored.len());
        let mut returned_span_ids = Vec::with_capacity(scored.len());

        let edge_neighbors = self.build_related_index(&options.bucket)?;
        for (score, bm25, vec_sim, span) in scored {
            let (text, evidence) = if options.hydrate_evidence {
                if let Some(ref ext) = span.extracted_text {
                    (ext.clone(), Some(ext.clone()))
                } else {
                    let cache_key = (
                        span.source_ref.key.clone(),
                        span.source_ref.version_id.clone(),
                    );
                    if !obj_cache.contains_key(&cache_key) {
                        let (_, bytes) = self.get_object(
                            &span.source_ref.bucket,
                            &span.source_ref.key,
                            Some(&span.source_ref.version_id),
                        )?;
                        obj_cache.insert(cache_key.clone(), bytes);
                    }
                    let raw = &obj_cache[&cache_key];
                    let slice = raw
                        .get(span.source_ref.byte_start..span.source_ref.byte_end)
                        .ok_or_else(|| {
                            RuminexError::CorruptData(format!(
                                "span {} offsets {}..{} out of bounds",
                                span.span_id, span.source_ref.byte_start, span.source_ref.byte_end
                            ))
                        })?;
                    let full = String::from_utf8(slice.to_vec()).map_err(|e| {
                        RuminexError::CorruptData(format!("span {} invalid utf8: {e}", span.span_id))
                    })?;
                    (full.clone(), Some(full))
                }
            } else {
                (span.preview.clone(), None)
            };

            let related_ids = edge_neighbors
                .get(&span.span_id)
                .cloned()
                .unwrap_or_default();
            returned_span_ids.push(span.span_id.clone());
            hits.push(RecallHit {
                id: span.span_id.clone(),
                tier: MemoryTier::Ingested,
                kind: "chunk".to_string(),
                score,
                lexical_score: bm25,
                vector_score: vec_sim,
                confidence: score.clamp(0.0, 1.0),
                title: span
                    .section
                    .clone()
                    .unwrap_or_else(|| span.source_ref.key.clone()),
                text,
                facts: Vec::new(),
                entities: Vec::new(),
                evidence,
                source_refs: vec![span.source_ref],
                metadata: span.metadata,
                stale: false,
                related_ids,
            });
        }

        let latency_ms = start.elapsed().as_secs_f64() * 1000.0;
        if is_blended {
            // Reciprocal Rank Fusion (RRF) calibration across Derived & Core result lists
            // preserves accuracy ordering while normalizing scale differences between tiers.
            const RRF_K: f32 = 60.0;
            let max_rrf = 1.0 / (RRF_K + 1.0);
            let mut merged = Vec::with_capacity(blended_derived_hits.len() + hits.len());
            for (rank, mut h) in blended_derived_hits.into_iter().enumerate() {
                let rrf_norm = (1.0 / (RRF_K + (rank as f32) + 1.0)) / max_rrf;
                h.score = (0.78 * h.score + 0.22 * rrf_norm * h.confidence).clamp(0.0, 1.0);
                merged.push(h);
            }
            for (rank, mut h) in hits.into_iter().enumerate() {
                let rrf_norm = (1.0 / (RRF_K + (rank as f32) + 1.0)) / max_rrf;
                h.score = (0.78 * h.score + 0.22 * rrf_norm * h.score).clamp(0.0, 1.0);
                merged.push(h);
            }
            merged.sort_by(|a, b| {
                b.score
                    .total_cmp(&a.score)
                    .then_with(|| match (a.tier, b.tier) {
                        (MemoryTier::Derived, MemoryTier::Ingested) => std::cmp::Ordering::Less,
                        (MemoryTier::Ingested, MemoryTier::Derived) => std::cmp::Ordering::Greater,
                        _ => a.id.cmp(&b.id),
                    })
            });
            merged.truncate(top_k);

            let final_derived_ids: Vec<String> = merged
                .iter()
                .filter(|h| h.tier == MemoryTier::Derived)
                .map(|h| h.id.clone())
                .collect();
            let final_core_ids: Vec<String> = merged
                .iter()
                .filter(|h| h.tier == MemoryTier::Ingested)
                .map(|h| h.id.clone())
                .collect();
            let served_tier = merged
                .first()
                .map(|h| h.tier)
                .unwrap_or(MemoryTier::Ingested);

            let resp = RecallResponse {
                query: options.query.clone(),
                bucket: options.bucket.clone(),
                epoch,
                tier_policy: options.tier_policy,
                served_tier,
                escalated: false,
                candidates_scanned: blended_t1_scanned + candidates_scanned,
                candidates_pruned,
                deduped_core_count,
                latency_ms,
                hits: merged,
            };

            if !is_replay {
                let _ = self.catalog.record_blended_recall_telemetry(
                    &options.bucket,
                    epoch,
                    &options.query,
                    &final_derived_ids,
                    &blended_active_t1_ids,
                    &final_core_ids,
                    blended_t1_scanned + candidates_scanned,
                    candidates_pruned,
                    latency_ms,
                );
                if options.log_replay {
                    let _ = self.log_query_trace(&options, &resp);
                }
            }
            return Ok(resp);
        }

        let resp = RecallResponse {
            query: options.query.clone(),
            bucket: options.bucket.clone(),
            epoch,
            tier_policy: options.tier_policy,
            served_tier: MemoryTier::Ingested,
            escalated,
            candidates_scanned,
            candidates_pruned,
            deduped_core_count: 0,
            latency_ms,
            hits,
        };

        if !is_replay {
            let _ = self.catalog.record_tier2_recall_telemetry(
                &options.bucket,
                epoch,
                escalated,
                &options.query,
                &returned_span_ids,
                &missed_tier1_ids,
                candidates_scanned,
                candidates_pruned,
                latency_ms,
            );
            if options.log_replay {
                let _ = self.log_query_trace(&options, &resp);
            }
        }

        Ok(resp)
    }

    // -----------------------------------------------------------------------
    // Schema-on-Read (Late Binding)
    // -----------------------------------------------------------------------

    pub fn register_schema(&self, reg: SchemaRegistration) -> Result<SchemaDefinition> {
        validate_bucket(&reg.bucket)?;
        if reg.name.trim().is_empty() || reg.version.trim().is_empty() {
            return Err(RuminexError::InvalidInput(
                "schema name and version must be non-empty".to_string(),
            ));
        }
        validate_schema_fields(&reg.fields)?;

        let _guard = self.write_lock.lock();
        let schema_hash = compute_schema_hash(&reg.name, &reg.version, &reg.fields)?;
        let def = SchemaDefinition {
            bucket: reg.bucket,
            name: reg.name,
            version: reg.version,
            schema_hash,
            fields: reg.fields,
            description: reg.description,
            created_at_ms: Utc::now().timestamp_millis(),
        };
        self.catalog.put_schema(&def)?;
        Ok(def)
    }

    pub fn get_schema(
        &self,
        bucket: &str,
        name: &str,
        version: &str,
    ) -> Result<SchemaDefinition> {
        validate_bucket(bucket)?;
        self.catalog.get_schema(bucket, name, version)
    }

    /// Executes schema-on-read projection/validation over immutable spans at query time,
    /// caching per `(version_hash, schema_version_hash)` without re-ingesting Tier 2 data.
    pub fn query_with_schema(&self, opts: SchemaQueryOptions) -> Result<SchemaQueryResult> {
        let start = Instant::now();
        validate_bucket(&opts.bucket)?;

        let schema = self
            .catalog
            .get_schema(&opts.bucket, &opts.schema_name, &opts.schema_version)?;

        // Retrieve candidate Tier 2 spans (bypassing Tier 1 summaries so projections ground on raw spans)
        let recall = self.recall(RecallOptions {
            query: opts.query.clone(),
            bucket: opts.bucket.clone(),
            filters: opts.filters.clone(),
            tier_policy: TierPolicy::IngestedOnly,
            min_confidence: 0.0,
            top_k: opts.top_k.max(1),
            exact: false,
            hydrate_evidence: false,
            log_replay: false,
            at_epoch: None,
            as_of_ms: None,
        })?;

        // Group candidate hits by (key, version_id) so cache entries are keyed by (version_hash, schema_hash)
        let mut version_order: Vec<(String, String)> = Vec::new();
        let mut hit_scores: HashMap<String, f32> = HashMap::new();
        let mut matched_span_ids_by_ver: HashMap<(String, String), HashSet<String>> =
            HashMap::new();

        for hit in &recall.hits {
            if let Some(sr) = hit.source_refs.first() {
                let vk = (sr.key.clone(), sr.version_id.clone());
                if !matched_span_ids_by_ver.contains_key(&vk) {
                    version_order.push(vk.clone());
                }
                matched_span_ids_by_ver
                    .entry(vk)
                    .or_default()
                    .insert(sr.span_id.clone());
                hit_scores.insert(sr.span_id.clone(), hit.score);
            }
        }

        let mut cache_hits = 0usize;
        let mut cache_misses = 0usize;
        let mut rows: Vec<ProjectedRow> = Vec::new();

        for (key, version_id) in version_order {
            let ver_rec = self
                .catalog
                .get_version_record(&opts.bucket, &key, &version_id)?;
            let version_hash = ver_rec.manifest_hash.clone();
            let matched_ids = &matched_span_ids_by_ver[&(key.clone(), version_id.clone())];

            let cached_rows = if let Some(cached) = self.catalog.get_cached_projection(
                &opts.bucket,
                &version_hash,
                &schema.schema_hash,
            )? {
                cache_hits += 1;
                cached
                    .rows
                    .into_iter()
                    .map(|mut r| {
                        r.cache_hit = true;
                        r
                    })
                    .collect::<Vec<_>>()
            } else {
                cache_misses += 1;
                let spans = self
                    .catalog
                    .get_version_spans(&opts.bucket, &key, &version_id)?;
                let any_extracted = spans.iter().any(|s| s.extracted_text.is_some());
                let raw_bytes = if any_extracted {
                    Vec::new()
                } else {
                    self.get_object(&opts.bucket, &key, Some(&version_id))?.1
                };

                let mut projected_for_ver = Vec::with_capacity(spans.len());
                for sp in spans {
                    let text_owned;
                    let text: &str = if let Some(ref ext) = sp.extracted_text {
                        ext.as_str()
                    } else {
                        let slice = raw_bytes
                            .get(sp.source_ref.byte_start..sp.source_ref.byte_end)
                            .unwrap_or(&[]);
                        text_owned = String::from_utf8_lossy(slice).into_owned();
                        text_owned.as_str()
                    };
                    let (fields, valid, validation_errors) = project_span_text(text, &schema);
                    projected_for_ver.push(ProjectedRow {
                        key: key.clone(),
                        version_id: version_id.clone(),
                        version_hash: version_hash.clone(),
                        span_id: sp.span_id.clone(),
                        score: 0.0,
                        fields,
                        valid,
                        validation_errors,
                        source_ref: sp.source_ref,
                        cache_hit: false,
                    });
                }

                let cached = CachedProjection {
                    bucket: opts.bucket.clone(),
                    key: key.clone(),
                    version_id: version_id.clone(),
                    version_hash: version_hash.clone(),
                    schema_name: schema.name.clone(),
                    schema_version: schema.version.clone(),
                    schema_hash: schema.schema_hash.clone(),
                    rows: projected_for_ver.clone(),
                    cached_at_ms: Utc::now().timestamp_millis(),
                };
                self.catalog.put_cached_projection(&cached)?;
                projected_for_ver
            };

            for mut row in cached_rows {
                if !matched_ids.contains(&row.span_id) {
                    continue;
                }
                row.score = hit_scores.get(&row.span_id).copied().unwrap_or(0.0);
                if opts.strict && !row.valid {
                    continue;
                }
                rows.push(row);
            }
        }

        rows.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.span_id.cmp(&b.span_id))
        });
        rows.truncate(opts.top_k.max(1));

        Ok(SchemaQueryResult {
            query: opts.query,
            bucket: opts.bucket,
            schema_name: schema.name,
            schema_version: schema.version,
            schema_hash: schema.schema_hash,
            strict: opts.strict,
            cache_hits,
            cache_misses,
            latency_ms: start.elapsed().as_secs_f64() * 1000.0,
            rows,
        })
    }

    // -----------------------------------------------------------------------
    // Background AI Rumination Passes
    // -----------------------------------------------------------------------

    pub fn ruminate(&self, options: RuminationOptions) -> Result<RuminationRun> {
        validate_bucket(&options.bucket)?;
        let _guard = self.write_lock.lock();

        let meta = self.catalog.meta()?;
        let parent_epoch = meta.current_epoch;
        let new_epoch = parent_epoch + 1;
        let now_ms = Utc::now().timestamp_millis();

        let mut new_memories: Vec<Tier1Memory> = Vec::new();
        let mut updated_memories: Vec<Tier1Memory> = Vec::new();
        let mut new_edges: Vec<GraphEdge> = Vec::new();
        let mut routing_clusters: Vec<RoutingCluster> = Vec::new();
        let mut reembedded_count = 0usize;

        let existing_t1 = self.catalog.list_tier1_memories(&options.bucket)?;

        match options.mode {
            RuminationMode::ConsolidateAndPrune => {
                // 1. Identify spans already covered by an active, non-stale, non-retired Tier 1 memory
                let mut covered_spans: HashSet<String> = HashSet::new();
                for mem in &existing_t1 {
                    if !mem.retired && !mem.stale {
                        for sr in &mem.source_refs {
                            covered_spans.insert(sr.span_id.clone());
                        }
                    }
                }

                // 2. Group repeated Tier 2 hit candidates via co-occurrence
                let hit_stats = self.catalog.list_span_hit_stats(&options.bucket)?;
                let groups = group_hot_spans(
                    &hit_stats,
                    options.min_hits_to_consolidate.max(1),
                    options.max_candidates.max(1),
                );

                let latest_versions = self.catalog.list_latest_version_ids(&options.bucket)?;
                self.ensure_vector_store(&options.bucket)?;

                // Pre-load active Core chunk embeddings from mmap for nearest-neighbor expansion
                let emb_arc = self.current_embedder();
                let emb_dim = emb_arc.dim();
                let active_core_spans: Vec<SpanRecord> = self
                    .catalog
                    .list_bucket_spans(&options.bucket)?
                    .into_iter()
                    .filter(|s| latest_versions.contains(&s.source_ref.version_id))
                    .collect();
                let mut active_span_vecs: Vec<(SpanRecord, Vec<f32>)> =
                    Vec::with_capacity(active_core_spans.len());
                let mut span_vec_by_id: HashMap<String, Vec<f32>> =
                    HashMap::with_capacity(active_core_spans.len());
                {
                    let vecs_guard = self.vectors.read();
                    if let Some(vs) = vecs_guard.get(&options.bucket) {
                        for sp in active_core_spans {
                            let vec = if let Some(slot) = sp.vector_slot {
                                vs.get_vector(slot).unwrap_or_else(|_| vec![0.0; emb_dim])
                            } else {
                                vec![0.0; emb_dim]
                            };
                            span_vec_by_id.insert(sp.span_id.clone(), vec.clone());
                            active_span_vecs.push((sp, vec));
                        }
                    }
                }

                let max_calls_per_run: usize = std::env::var("RUMINEX_EXTRACTOR_MAX_CALLS_PER_RUN")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .filter(|&n| n >= 1)
                    .unwrap_or(25);
                let mut extractor_calls = 0usize;

                for group in groups {
                    if extractor_calls >= max_calls_per_run {
                        break;
                    }
                    let mut group_spans = Vec::new();
                    let mut group_queries = Vec::new();
                    let mut total_hits = 0u64;

                    for st in &group {
                        if covered_spans.contains(&st.span_id) {
                            continue;
                        }
                        if let Some(sp) = self.catalog.get_span(&options.bucket, &st.span_id)? {
                            if latest_versions.contains(&sp.source_ref.version_id) {
                                group_spans.push(sp);
                                total_hits += st.hit_count;
                                for q in &st.recent_queries {
                                    if !group_queries.contains(q) {
                                        group_queries.push(q.clone());
                                    }
                                }
                            }
                        }
                    }

                    if group_spans.is_empty() {
                        continue;
                    }

                    // Compute normalized centroid of the demanded hot chunk(s)
                    let mut group_centroid = vec![0.0f32; emb_dim];
                    let mut centroid_n = 0usize;
                    for sp in &group_spans {
                        if let Some(v) = span_vec_by_id.get(&sp.span_id) {
                            if v.len() == emb_dim {
                                for (c, &x) in group_centroid.iter_mut().zip(v.iter()) {
                                    *c += x;
                                }
                                centroid_n += 1;
                            }
                        }
                    }
                    if centroid_n > 0 {
                        l2_normalize(&mut group_centroid);
                    }

                    // Demand + Nearest-Neighbor expansion: pull semantically similar uncovered Core chunks
                    // (cosine >= 0.35) into the Distill group alongside the demanded hot chunk(s).
                    if group_spans.len() < 4 && centroid_n > 0 {
                        let existing_ids: HashSet<String> =
                            group_spans.iter().map(|s| s.span_id.clone()).collect();
                        let mut neighbors: Vec<(f32, &SpanRecord)> = active_span_vecs
                            .iter()
                            .filter(|(sp, _)| {
                                !covered_spans.contains(&sp.span_id)
                                    && !existing_ids.contains(&sp.span_id)
                            })
                            .filter_map(|(sp, v)| {
                                let sim = cosine_similarity(&group_centroid, v);
                                if sim >= 0.35 {
                                    Some((sim, sp))
                                } else {
                                    None
                                }
                            })
                            .collect();
                        neighbors.sort_by(|a, b| {
                            b.0.total_cmp(&a.0)
                                .then_with(|| a.1.span_id.cmp(&b.1.span_id))
                        });
                        let slots_left = 4usize.saturating_sub(group_spans.len());
                        for (_, nb_sp) in neighbors.into_iter().take(slots_left) {
                            group_spans.push(nb_sp.clone());
                        }
                    }

                    // Hydrate exact ground-truth texts from CAS
                    let mut texts = Vec::with_capacity(group_spans.len());
                    let mut source_refs = Vec::with_capacity(group_spans.len());
                    for sp in &group_spans {
                        let txt = self
                            .hydrate_source_ref(&sp.source_ref)
                            .unwrap_or_else(|_| sp.preview.clone());
                        texts.push(txt);
                        source_refs.push(sp.source_ref.clone());
                    }

                    let (ext_cfg, _) = self
                        .effective_extractor_config()
                        .unwrap_or_else(|_| (ExtractorConfig::default(), "default".to_string()));
                    let extractor = build_knowledge_extractor(&ext_cfg)?;
                    let keys_list: Vec<String> =
                        source_refs.iter().map(|sr| sr.key.clone()).collect();
                    let unique_keys: Vec<String> = {
                        let mut u = Vec::new();
                        for k in &keys_list {
                            if !u.contains(k) {
                                u.push(k.clone());
                            }
                        }
                        u
                    };
                    self.log_job(format!(
                        "Extracting batch #{} ({} chunks from {}) via {}…",
                        extractor_calls + 1,
                        group_spans.len(),
                        unique_keys.join(", "),
                        extractor.name()
                    ));

                    // Select top-10 most semantically relevant existing Derived statements for AI linking/superseding
                    let mut scored_existing: Vec<(f32, &Tier1Memory)> = existing_t1
                        .iter()
                        .chain(new_memories.iter())
                        .filter(|m| !m.retired)
                        .map(|m| {
                            let sim = if centroid_n > 0 && m.embedding.len() == emb_dim {
                                cosine_similarity(&group_centroid, &m.embedding)
                            } else {
                                0.0
                            };
                            (sim, m)
                        })
                        .collect();
                    scored_existing.sort_by(|a, b| {
                        b.0.total_cmp(&a.0)
                            .then_with(|| a.1.memory_id.cmp(&b.1.memory_id))
                    });
                    let existing_context: Vec<(String, String, String)> = scored_existing
                        .into_iter()
                        .take(10)
                        .map(|(_, m)| (m.memory_id.clone(), m.title.clone(), m.text.clone()))
                        .collect();
                    extractor_calls += 1;
                    let extracted_stmts = extractor.extract_statements(
                        &group_queries,
                        &texts,
                        &keys_list,
                        &existing_context,
                    )?;

                    let recent_q_str = group_queries
                        .iter()
                        .rev()
                        .take(3)
                        .cloned()
                        .collect::<Vec<_>>()
                        .join(" ");

                    // Mark all hot spans in this group as distilled
                    for sr in &source_refs {
                        covered_spans.insert(sr.span_id.clone());
                    }

                    for stmt_cand in extracted_stmts {
                        // Resolve the exact Core span(s) grounding this specific Atomic Statement
                        let mut stmt_spans: Vec<&SpanRecord> = stmt_cand
                            .source_indices
                            .iter()
                            .filter_map(|&idx| group_spans.get(idx))
                            .collect();
                        if stmt_spans.is_empty() {
                            stmt_spans = group_spans.iter().collect();
                        }
                        let stmt_refs: Vec<SourceRef> =
                            stmt_spans.iter().map(|sp| sp.source_ref.clone()).collect();
                        let stmt_hash = canonical_statement_hash(&stmt_cand.statement);

                        let embed_input = format!(
                            "{} {} {}",
                            stmt_cand.title, stmt_cand.statement, recent_q_str
                        );
                        let mut embedding = emb_arc.embed(&embed_input)?;

                        // Blend with its grounded Core span embedding(s)
                        {
                            let vecs_guard = self.vectors.read();
                            if let Some(vs) = vecs_guard.get(&options.bucket) {
                                let mut avg_span_vec = vec![0.0f32; emb_dim];
                                let mut n = 0usize;
                                for sp in &stmt_spans {
                                    if let Some(slot) = sp.vector_slot {
                                        if let Ok(sv) = vs.get_vector(slot) {
                                            for (a, b) in avg_span_vec.iter_mut().zip(sv.iter()) {
                                                *a += *b;
                                            }
                                            n += 1;
                                        }
                                    }
                                }
                                if n > 0 {
                                    l2_normalize(&mut avg_span_vec);
                                    for (e, s) in embedding.iter_mut().zip(avg_span_vec.iter()) {
                                        *e = 0.65 * *e + 0.35 * *s;
                                    }
                                    l2_normalize(&mut embedding);
                                }
                            }
                        }

                        // Deduplication & Reinforcement: if an active non-stale statement already matches
                        // canonically (same statement_hash, cosine >= 0.90, or near-identical paraphrase with
                        // identical numeric values), reinforce it instead of duplicating or falsely superseding!
                        let numbers_match = |a: &str, b: &str| -> bool {
                            let nums_a: HashSet<String> = tokenize(a)
                                .into_iter()
                                .filter(|t| t.chars().any(|c| c.is_ascii_digit()))
                                .collect();
                            let nums_b: HashSet<String> = tokenize(b)
                                .into_iter()
                                .filter(|t| t.chars().any(|c| c.is_ascii_digit()))
                                .collect();
                            nums_a == nums_b
                        };
                        let token_overlap_ratio = |a: &str, b: &str| -> f32 {
                            let ta: HashSet<String> = tokenize(a).into_iter().collect();
                            let tb: HashSet<String> = tokenize(b).into_iter().collect();
                            let inter = ta.intersection(&tb).count();
                            let denom = ta.len().min(tb.len()).max(1);
                            inter as f32 / denom as f32
                        };

                        let dup_existing_idx = existing_t1.iter().position(|m| {
                            !m.retired
                                && !m.stale
                                && (m.statement_hash == stmt_hash
                                    || (numbers_match(&m.text, &stmt_cand.statement)
                                        && (token_overlap_ratio(&m.text, &stmt_cand.statement) >= 0.78
                                            || (!m.embedding.is_empty()
                                                && cosine_similarity(&m.embedding, &embedding) >= 0.90))))
                        });
                        if let Some(idx) = dup_existing_idx {
                            let target_id = existing_t1[idx].memory_id.clone();
                            let existing_ref = if let Some(u) =
                                updated_memories.iter_mut().find(|u| u.memory_id == target_id)
                            {
                                u
                            } else {
                                updated_memories.push(existing_t1[idx].clone());
                                updated_memories.last_mut().unwrap()
                            };
                            existing_ref.reinforcement_count =
                                existing_ref.reinforcement_count.max(1) + 1;
                            existing_ref.confidence = (existing_ref.confidence + 0.03).min(0.98);
                            existing_ref.vitality = (existing_ref.vitality + 0.15).min(1.0);
                            for sr in &stmt_refs {
                                if !existing_ref
                                    .source_refs
                                    .iter()
                                    .any(|r| r.span_id == sr.span_id)
                                {
                                    existing_ref.source_refs.push(sr.clone());
                                    let edge_id = format!(
                                        "ed_drv_{}",
                                        &blake3::hash(
                                            format!(
                                                "{}\0{}\0{}",
                                                options.bucket, target_id, sr.span_id
                                            )
                                            .as_bytes()
                                        )
                                        .to_hex()[..20]
                                    );
                                    new_edges.push(GraphEdge {
                                        edge_id,
                                        bucket: options.bucket.clone(),
                                        kind: EdgeKind::DerivedFrom,
                                        from_id: target_id.clone(),
                                        to_id: sr.span_id.clone(),
                                        weight: 1.0,
                                        epoch: new_epoch,
                                        created_at_ms: now_ms,
                                        metadata: {
                                            let mut m = Metadata::new();
                                            m.insert("key".to_string(), sr.key.clone());
                                            m.insert(
                                                "version_id".to_string(),
                                                sr.version_id.clone(),
                                            );
                                            m
                                        },
                                    });
                                }
                            }
                            continue;
                        }

                        // Skip duplicate within the same Distill pass
                        if new_memories.iter().any(|m| {
                            m.statement_hash == stmt_hash
                                || (numbers_match(&m.text, &stmt_cand.statement)
                                    && (token_overlap_ratio(&m.text, &stmt_cand.statement) >= 0.78
                                        || cosine_similarity(&m.embedding, &embedding) >= 0.90))
                        }) {
                            continue;
                        }

                        let confidence =
                            (0.86 + 0.02 * (total_hits.min(5) as f32)).min(0.96);
                        let memory_id =
                            format!("mem_{}", &Uuid::now_v7().simple().to_string()[..24]);
                        let owned_spans: Vec<SpanRecord> =
                            stmt_spans.iter().map(|s| (*s).clone()).collect();
                        let common_meta = intersect_metadata(&owned_spans);
                        let mut cluster_tags: Vec<String> = stmt_cand.topics;
                        for sp in &stmt_spans {
                            if let Some(ref sec) = sp.section {
                                if !cluster_tags.contains(sec) {
                                    cluster_tags.push(sec.clone());
                                }
                            }
                        }
                        for q in group_queries.iter().rev().take(3) {
                            if !q.trim().is_empty() && !cluster_tags.contains(q) {
                                cluster_tags.push(q.clone());
                            }
                        }

                        for sr in &stmt_refs {
                            let edge_id = format!(
                                "ed_drv_{}",
                                &blake3::hash(
                                    format!("{}\0{memory_id}\0{}", options.bucket, sr.span_id)
                                        .as_bytes()
                                )
                                .to_hex()[..20]
                            );
                            new_edges.push(GraphEdge {
                                edge_id,
                                bucket: options.bucket.clone(),
                                kind: EdgeKind::DerivedFrom,
                                from_id: memory_id.clone(),
                                to_id: sr.span_id.clone(),
                                weight: 1.0,
                                epoch: new_epoch,
                                created_at_ms: now_ms,
                                metadata: {
                                    let mut m = Metadata::new();
                                    m.insert("key".to_string(), sr.key.clone());
                                    m.insert("version_id".to_string(), sr.version_id.clone());
                                    m
                                },
                            });
                        }

                        // Wire AI-identified semantic SUPERSEDES (marks older conflicting statement stale!)
                        for sup_id in &stmt_cand.supersedes_ids {
                            if let Some(old_m) = existing_t1.iter().find(|m| m.memory_id == *sup_id && !m.retired) {
                                let target_ref = if let Some(u) = updated_memories.iter_mut().find(|u| u.memory_id == *sup_id) {
                                    u
                                } else {
                                    updated_memories.push(old_m.clone());
                                    updated_memories.last_mut().unwrap()
                                };
                                if !target_ref.stale {
                                    target_ref.stale = true;
                                    target_ref.stale_epoch = Some(new_epoch);
                                    target_ref.stale_reason = Some(format!("superseded by {memory_id}"));
                                    target_ref.vitality = compute_vitality(
                                        target_ref.hit_count,
                                        target_ref.miss_streak,
                                        true,
                                        target_ref.retired,
                                    );
                                }
                                let sup_edge_id = format!(
                                    "ed_sup_{}",
                                    &blake3::hash(
                                        format!("{}\0{memory_id}\0{sup_id}", options.bucket).as_bytes()
                                    )
                                    .to_hex()[..20]
                                );
                                new_edges.push(GraphEdge {
                                    edge_id: sup_edge_id,
                                    bucket: options.bucket.clone(),
                                    kind: EdgeKind::Supersedes,
                                    from_id: memory_id.clone(),
                                    to_id: sup_id.clone(),
                                    weight: 1.0,
                                    epoch: new_epoch,
                                    created_at_ms: now_ms,
                                    metadata: {
                                        let mut m = Metadata::new();
                                        m.insert("reason".to_string(), "ai_supersedes".to_string());
                                        m
                                    },
                                });
                            }
                        }

                        // Wire AI-identified semantic RELATES_TO edges
                        for rel_id in &stmt_cand.relates_to_ids {
                            if rel_id != &memory_id {
                                let (a_id, b_id) = if memory_id.as_str() <= rel_id.as_str() {
                                    (&memory_id, rel_id)
                                } else {
                                    (rel_id, &memory_id)
                                };
                                let rel_edge_id = format!(
                                    "ed_rel_{}",
                                    &blake3::hash(format!("{}\0{a_id}\0{b_id}", options.bucket).as_bytes())
                                        .to_hex()[..20]
                                );
                                new_edges.push(GraphEdge {
                                    edge_id: rel_edge_id,
                                    bucket: options.bucket.clone(),
                                    kind: EdgeKind::RelatesTo,
                                    from_id: a_id.clone(),
                                    to_id: b_id.clone(),
                                    weight: 0.90,
                                    epoch: new_epoch,
                                    created_at_ms: now_ms,
                                    metadata: {
                                        let mut m = Metadata::new();
                                        m.insert("reason".to_string(), "ai_semantic_link".to_string());
                                        m
                                    },
                                });
                            }
                        }

                        new_memories.push(Tier1Memory {
                            memory_id,
                            bucket: options.bucket.clone(),
                            kind: stmt_cand.kind,
                            title: stmt_cand.title,
                            text: stmt_cand.statement.clone(),
                            facts: vec![stmt_cand.statement],
                            entities: stmt_cand.entities,
                            extractor: stmt_cand.extractor,
                            statement_hash: stmt_hash,
                            reinforcement_count: 1,
                            vitality: 1.0,
                            embedding,
                            confidence,
                            rumination_epoch: new_epoch,
                            stale: false,
                            stale_epoch: None,
                            stale_reason: None,
                            retired: false,
                            retired_epoch: None,
                            hit_count: 0,
                            miss_streak: 0,
                            created_at_ms: now_ms,
                            last_hit_at_ms: None,
                            source_refs: stmt_refs,
                            metadata: common_meta,
                            cluster_tags,
                            pinned: false,
                            valid_from_ms: Some(now_ms),
                            valid_until_ms: None,
                        });
                    }
                }

                // 2b. Link Atomic Statements via SUPERSEDES / REFINED_BY and RELATES_TO
                let all_t1_after: Vec<&Tier1Memory> = existing_t1
                    .iter()
                    .chain(new_memories.iter())
                    .filter(|m| !m.retired)
                    .collect();

                // SUPERSEDES (new -> old) & REFINED_BY (old -> new) when new statements replace stale ones
                for new_mem in &new_memories {
                    let new_keys: HashSet<&str> =
                        new_mem.source_refs.iter().map(|r| r.key.as_str()).collect();
                    for old_mem in &existing_t1 {
                        if old_mem.stale
                            && old_mem
                                .source_refs
                                .iter()
                                .any(|r| new_keys.contains(r.key.as_str()))
                        {
                            let ref_edge_id = format!(
                                "ed_ref_{}",
                                &blake3::hash(
                                    format!(
                                        "{}\0{}\0{}",
                                        options.bucket, old_mem.memory_id, new_mem.memory_id
                                    )
                                    .as_bytes()
                                )
                                .to_hex()[..20]
                            );
                            new_edges.push(GraphEdge {
                                edge_id: ref_edge_id,
                                bucket: options.bucket.clone(),
                                kind: EdgeKind::RefinedBy,
                                from_id: old_mem.memory_id.clone(),
                                to_id: new_mem.memory_id.clone(),
                                weight: 1.0,
                                epoch: new_epoch,
                                created_at_ms: now_ms,
                                metadata: Metadata::new(),
                            });
                            let sup_edge_id = format!(
                                "ed_sup_{}",
                                &blake3::hash(
                                    format!(
                                        "{}\0{}\0{}",
                                        options.bucket, new_mem.memory_id, old_mem.memory_id
                                    )
                                    .as_bytes()
                                )
                                .to_hex()[..20]
                            );
                            new_edges.push(GraphEdge {
                                edge_id: sup_edge_id,
                                bucket: options.bucket.clone(),
                                kind: EdgeKind::Supersedes,
                                from_id: new_mem.memory_id.clone(),
                                to_id: old_mem.memory_id.clone(),
                                weight: 1.0,
                                epoch: new_epoch,
                                created_at_ms: now_ms,
                                metadata: Metadata::new(),
                            });
                        }
                    }
                }

                // RELATES_TO: connect active Tier 1 memories sharing domain/key or strong semantic affinity
                for i in 0..all_t1_after.len() {
                    for j in (i + 1)..all_t1_after.len() {
                        let a = all_t1_after[i];
                        let b = all_t1_after[j];
                        if a.stale || b.stale {
                            continue;
                        }
                        let a_keys: HashSet<&str> =
                            a.source_refs.iter().map(|r| r.key.as_str()).collect();
                        let shares_key = b
                            .source_refs
                            .iter()
                            .any(|r| a_keys.contains(r.key.as_str()));
                        let shares_domain = a
                            .metadata
                            .get("domain")
                            .zip(b.metadata.get("domain"))
                            .map(|(da, db)| da == db)
                            .unwrap_or(false);
                        let a_ents: HashSet<String> = a
                            .entities
                            .iter()
                            .map(|e| e.to_ascii_lowercase())
                            .collect();
                        let shared_entity = b
                            .entities
                            .iter()
                            .find(|e| a_ents.contains(&e.to_ascii_lowercase()))
                            .cloned();
                        let sim = cosine_similarity(&a.embedding, &b.embedding).max(0.0);

                        if shares_key || shares_domain || shared_entity.is_some() || sim >= 0.22 {
                            let (from_id, to_id) = if a.memory_id <= b.memory_id {
                                (&a.memory_id, &b.memory_id)
                            } else {
                                (&b.memory_id, &a.memory_id)
                            };
                            let edge_id = format!(
                                "ed_rel_{}",
                                &blake3::hash(
                                    format!("{}\0{from_id}\0{to_id}", options.bucket).as_bytes()
                                )
                                .to_hex()[..20]
                            );
                            if new_edges.iter().any(|e| e.edge_id == edge_id) {
                                continue;
                            }
                            let weight = (sim
                                + if shares_key { 0.4 } else { 0.0 }
                                + if shared_entity.is_some() { 0.3 } else { 0.0 }
                                + if shares_domain { 0.25 } else { 0.0 })
                            .min(1.0);
                            let mut em = Metadata::new();
                            if let Some(ent) = shared_entity {
                                em.insert("reason".to_string(), format!("shared_entity:{ent}"));
                            } else if shares_key {
                                em.insert("reason".to_string(), "shared_source".to_string());
                            } else if shares_domain {
                                em.insert("reason".to_string(), "shared_domain".to_string());
                            } else {
                                em.insert("reason".to_string(), "semantic_affinity".to_string());
                            }
                            new_edges.push(GraphEdge {
                                edge_id,
                                bucket: options.bucket.clone(),
                                kind: EdgeKind::RelatesTo,
                                from_id: from_id.clone(),
                                to_id: to_id.clone(),
                                weight,
                                epoch: new_epoch,
                                created_at_ms: now_ms,
                                metadata: em,
                            });
                        }
                    }
                }

                // 3. Build epoch-scoped routing clusters for candidate pruning
                let active_spans: Vec<SpanRecord> = self
                    .catalog
                    .list_bucket_spans(&options.bucket)?
                    .into_iter()
                    .filter(|s| latest_versions.contains(&s.source_ref.version_id))
                    .collect();
                let emb_arc = self.current_embedder();
                let emb_dim = emb_arc.dim();
                let mut spans_with_vecs = Vec::with_capacity(active_spans.len());
                {
                    let vecs_guard = self.vectors.read();
                    if let Some(vs) = vecs_guard.get(&options.bucket) {
                        for sp in active_spans {
                            let vec = if let Some(slot) = sp.vector_slot {
                                vs.get_vector(slot).unwrap_or_else(|_| vec![0.0; emb_dim])
                            } else {
                                vec![0.0; emb_dim]
                            };
                            spans_with_vecs.push((sp, vec));
                        }
                    }
                }
                routing_clusters = build_routing_clusters(
                    &options.bucket,
                    new_epoch,
                    &spans_with_vecs,
                    emb_arc.as_ref(),
                )?;

                // 4. Optionally shed stale or low-vitality / unpopular Derived leaves in the same pass
                if options.retire_unused {
                    let min_vit = self
                        .catalog
                        .get_distill_schedule()
                        .map(|s| s.min_vitality)
                        .unwrap_or(0.25);
                    for mut mem in existing_t1 {
                        let vit = compute_vitality(mem.hit_count, mem.miss_streak, mem.stale, mem.retired);
                        if !mem.retired
                            && !mem.pinned
                            && (mem.stale
                                || (mem.hit_count == 0
                                    && mem.miss_streak >= options.retire_miss_threshold)
                                || (mem.miss_streak >= options.retire_miss_threshold && vit < min_vit))
                        {
                            mem.retired = true;
                            mem.retired_epoch = Some(new_epoch);
                            mem.vitality = 0.0;
                            updated_memories.push(mem);
                        }
                    }
                }
            }
            RuminationMode::RetireStale => {
                for mut mem in existing_t1 {
                    if !mem.retired
                        && (mem.stale
                            || (mem.hit_count == 0
                                && mem.miss_streak >= options.retire_miss_threshold))
                    {
                        mem.retired = true;
                        mem.retired_epoch = Some(new_epoch);
                        updated_memories.push(mem);
                    }
                }
            }
            RuminationMode::Reembed => {
                let emb_arc = self.current_embedder();
                // Re-embed all active Tier 1 memories
                for mut mem in existing_t1 {
                    if !mem.retired {
                        mem.embedding = emb_arc.embed(&mem.text)?;
                        updated_memories.push(mem);
                        reembedded_count += 1;
                    }
                }
                // Re-embed all active Tier 2 spans
                let latest_versions = self.catalog.list_latest_version_ids(&options.bucket)?;
                let active_spans: Vec<SpanRecord> = self
                    .catalog
                    .list_bucket_spans(&options.bucket)?
                    .into_iter()
                    .filter(|s| latest_versions.contains(&s.source_ref.version_id))
                    .collect();

                if !active_spans.is_empty() {
                    let mut span_texts = Vec::with_capacity(active_spans.len());
                    for sp in &active_spans {
                        let txt = self
                            .hydrate_source_ref(&sp.source_ref)
                            .unwrap_or_else(|_| sp.preview.clone());
                        span_texts.push(txt);
                    }
                    let text_refs: Vec<&str> = span_texts.iter().map(|s| s.as_str()).collect();
                    let new_vecs = emb_arc.embed_batch(&text_refs)?;
                    self.ensure_vector_store(&options.bucket)?;
                    let new_slots = {
                        let mut vecs_guard = self.vectors.write();
                        let vs = vecs_guard.get_mut(&options.bucket).ok_or_else(|| {
                            RuminexError::Internal("vector store missing".to_string())
                        })?;
                        vs.append_batch(&new_vecs)?
                    };
                    let updates: Vec<(String, u64)> = active_spans
                        .iter()
                        .zip(new_slots.into_iter())
                        .map(|(sp, slot)| (sp.span_id.clone(), slot))
                        .collect();
                    reembedded_count += updates.len();
                    self.catalog
                        .update_span_vector_slots(&options.bucket, &updates)?;
                }
            }
        }

        let created_memory_ids: Vec<String> =
            new_memories.iter().map(|m| m.memory_id.clone()).collect();
        let retired_memory_ids: Vec<String> = updated_memories
            .iter()
            .filter(|m| m.retired)
            .map(|m| m.memory_id.clone())
            .collect();

        let epoch_record = EpochRecord {
            epoch: new_epoch,
            parent_epoch,
            bucket: options.bucket.clone(),
            mode: options.mode.as_str().to_string(),
            consolidated_memories: created_memory_ids.len(),
            retired_memories: retired_memory_ids.len(),
            clusters_updated: routing_clusters.len(),
            reembedded_count,
            created_at_ms: now_ms,
        };

        self.catalog.commit_rumination_epoch(
            &epoch_record,
            &new_memories,
            &updated_memories,
            &new_edges,
            &routing_clusters,
        )?;

        Ok(RuminationRun {
            epoch: new_epoch,
            parent_epoch,
            bucket: options.bucket,
            mode: options.mode,
            consolidated_memories: created_memory_ids.len(),
            retired_memories: retired_memory_ids.len(),
            clusters_updated: routing_clusters.len(),
            reembedded_count,
            created_memory_ids,
            retired_memory_ids,
            created_at_ms: now_ms,
        })
    }

    // -----------------------------------------------------------------------
    // Deterministic Replay Suite & Epoch Diffs
    // -----------------------------------------------------------------------

    pub fn list_query_traces(
        &self,
        bucket: &str,
        max_epoch: Option<u64>,
    ) -> Result<Vec<QueryTrace>> {
        validate_bucket(bucket)?;
        self.catalog.list_query_traces(bucket, max_epoch)
    }

    /// Exports recorded query traces from `bucket` (or all buckets if None) to a JSONL replay suite file.
    pub fn record_replay_suite(
        &self,
        bucket: Option<&str>,
        suite_path: impl AsRef<Path>,
    ) -> Result<usize> {
        let buckets = match bucket {
            Some(b) => {
                validate_bucket(b)?;
                vec![b.to_string()]
            }
            None => self.catalog.list_buckets()?,
        };

        let mut entries = Vec::new();
        let mut seen = HashSet::new();
        for b in buckets {
            for tr in self.catalog.list_query_traces(&b, None)? {
                let dedup_key = format!(
                    "{}\0{}\0{:?}\0{}",
                    tr.bucket,
                    tr.query,
                    tr.filters,
                    tr.tier_policy.as_str()
                );
                if seen.insert(dedup_key) {
                    entries.push(ReplaySuiteEntry {
                        query: tr.query,
                        bucket: tr.bucket,
                        filters: tr.filters,
                        tier_policy: tr.tier_policy,
                        min_confidence: tr.min_confidence,
                        top_k: tr.top_k,
                        exact: tr.exact,
                    });
                }
            }
        }

        if let Some(parent) = suite_path.as_ref().parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let mut file = fs::File::create(suite_path)?;
        for entry in &entries {
            let line = serde_json::to_string(entry)?;
            writeln!(file, "{line}")?;
        }
        file.sync_all()?;
        Ok(entries.len())
    }

    pub fn load_replay_suite(suite_path: impl AsRef<Path>) -> Result<Vec<ReplaySuiteEntry>> {
        let file = fs::File::open(suite_path)?;
        let reader = BufReader::new(file);
        let mut entries = Vec::new();
        for line in reader.lines() {
            let line = line?;
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            entries.push(serde_json::from_str::<ReplaySuiteEntry>(trimmed)?);
        }
        Ok(entries)
    }

    pub fn replay_run(
        &self,
        entries: &[ReplaySuiteEntry],
        epoch: u64,
    ) -> Result<ReplayRunReport> {
        let mut results = Vec::with_capacity(entries.len());
        let mut latencies = Vec::with_capacity(entries.len());
        let mut hits_positive = 0usize;
        let mut tier1_served = 0usize;
        let mut escalated_count = 0usize;
        let mut total_pruned = 0usize;
        let mut total_scanned = 0usize;

        for entry in entries {
            let resp = self.recall(RecallOptions {
                query: entry.query.clone(),
                bucket: entry.bucket.clone(),
                filters: entry.filters.clone(),
                tier_policy: entry.tier_policy,
                min_confidence: entry.min_confidence,
                top_k: entry.top_k,
                exact: entry.exact,
                hydrate_evidence: false,
                log_replay: false,
                at_epoch: Some(epoch),
                as_of_ms: None,
            })?;

            if !resp.hits.is_empty() {
                hits_positive += 1;
            }
            if resp.served_tier == MemoryTier::Derived && !resp.hits.is_empty() {
                tier1_served += 1;
            }
            if resp.escalated {
                escalated_count += 1;
            }
            total_pruned += resp.candidates_pruned;
            total_scanned += resp.candidates_scanned;
            latencies.push(resp.latency_ms);

            let hit_ids: Vec<String> = resp.hits.iter().map(|h| h.id.clone()).collect();
            let scores: Vec<f32> = resp.hits.iter().map(|h| h.score).collect();
            let source_refs: Vec<SourceRef> = resp
                .hits
                .iter()
                .flat_map(|h| h.source_refs.clone())
                .collect();

            results.push(ReplayQueryResult {
                query: entry.query.clone(),
                bucket: entry.bucket.clone(),
                epoch,
                served_tier: resp.served_tier,
                escalated: resp.escalated,
                hit_ids,
                scores,
                source_refs,
                candidates_scanned: resp.candidates_scanned,
                candidates_pruned: resp.candidates_pruned,
                latency_ms: resp.latency_ms,
            });
        }

        let n = entries.len();
        let denom = n.max(1) as f64;

        Ok(ReplayRunReport {
            epoch,
            total_queries: n,
            hit_rate: hits_positive as f64 / denom,
            tier1_hit_rate: tier1_served as f64 / denom,
            escalation_rate: escalated_count as f64 / denom,
            total_pruned_candidates: total_pruned,
            total_scanned_candidates: total_scanned,
            p50_latency_ms: percentile(&latencies, 0.50),
            p95_latency_ms: percentile(&latencies, 0.95),
            results,
        })
    }

    /// Replays a query suite (or recorded replay traces if `suite` is None) against `baseline_epoch`
    /// and `target_epoch`, returning deterministic before/after metrics, rank deltas, and citation checks.
    pub fn replay_diff(
        &self,
        baseline_epoch: u64,
        target_epoch: u64,
        bucket: Option<&str>,
        suite: Option<&[ReplaySuiteEntry]>,
    ) -> Result<ReplayDiffReport> {
        let entries: Vec<ReplaySuiteEntry> = match suite {
            Some(s) => s.to_vec(),
            None => self.build_suite_from_logs(bucket, baseline_epoch)?,
        };

        let base_run = self.replay_run(&entries, baseline_epoch)?;
        let target_run = self.replay_run(&entries, target_epoch)?;

        let mut query_diffs = Vec::with_capacity(entries.len());
        let mut all_citations_preserved = true;

        for (b, t) in base_run.results.iter().zip(target_run.results.iter()) {
            let b_set: HashSet<&str> = b.hit_ids.iter().map(|s| s.as_str()).collect();
            let t_set: HashSet<&str> = t.hit_ids.iter().map(|s| s.as_str()).collect();

            let gained_ids: Vec<String> = t
                .hit_ids
                .iter()
                .filter(|id| !b_set.contains(id.as_str()))
                .cloned()
                .collect();
            let lost_ids: Vec<String> = b
                .hit_ids
                .iter()
                .filter(|id| !t_set.contains(id.as_str()))
                .cloned()
                .collect();

            // Rank deltas across union of hit IDs
            let mut rank_deltas = Vec::new();
            let mut union_ids: Vec<String> = Vec::new();
            let mut seen_union = HashSet::new();
            for id in t.hit_ids.iter().chain(b.hit_ids.iter()) {
                if seen_union.insert(id.clone()) {
                    union_ids.push(id.clone());
                }
            }
            for id in union_ids {
                let b_idx = b.hit_ids.iter().position(|x| x == &id);
                let t_idx = t.hit_ids.iter().position(|x| x == &id);
                let delta = match (b_idx, t_idx) {
                    (Some(bi), Some(ti)) => (bi as i64) - (ti as i64), // positive = improved rank
                    (None, Some(_)) => 1,
                    (Some(_), None) => -1,
                    (None, None) => 0,
                };
                rank_deltas.push(RankDelta {
                    id,
                    baseline_rank: b_idx.map(|i| i + 1),
                    target_rank: t_idx.map(|i| i + 1),
                    rank_delta: delta,
                    baseline_score: b_idx.and_then(|i| b.scores.get(i).copied()),
                    target_score: t_idx.and_then(|i| t.scores.get(i).copied()),
                });
            }

            // Verify citation preservation: if baseline returned cited sources, target must still
            // return valid CAS-resolvable SourceRefs overlapping with baseline sources (when non-empty).
            let citations_preserved = if b.source_refs.is_empty() {
                true
            } else if t.source_refs.is_empty() {
                false
            } else {
                let b_spans: HashSet<&str> =
                    b.source_refs.iter().map(|r| r.span_id.as_str()).collect();
                let overlaps = t
                    .source_refs
                    .iter()
                    .any(|r| b_spans.contains(r.span_id.as_str()));
                let first_hydrates = self.hydrate_source_ref(&t.source_refs[0]).is_ok();
                overlaps && first_hydrates
            };

            if !citations_preserved {
                all_citations_preserved = false;
            }

            query_diffs.push(ReplayQueryDiff {
                query: b.query.clone(),
                bucket: b.bucket.clone(),
                baseline_tier: b.served_tier,
                target_tier: t.served_tier,
                baseline_escalated: b.escalated,
                target_escalated: t.escalated,
                gained_ids,
                lost_ids,
                rank_deltas,
                citations_preserved,
                baseline_source_refs: b.source_refs.clone(),
                target_source_refs: t.source_refs.clone(),
                baseline_pruned: b.candidates_pruned,
                target_pruned: t.candidates_pruned,
                baseline_latency_ms: b.latency_ms,
                target_latency_ms: t.latency_ms,
            });
        }

        Ok(ReplayDiffReport {
            baseline_epoch,
            target_epoch,
            total_queries: entries.len(),
            baseline_hit_rate: base_run.hit_rate,
            target_hit_rate: target_run.hit_rate,
            hit_rate_delta: target_run.hit_rate - base_run.hit_rate,
            baseline_tier1_hit_rate: base_run.tier1_hit_rate,
            target_tier1_hit_rate: target_run.tier1_hit_rate,
            baseline_escalation_rate: base_run.escalation_rate,
            target_escalation_rate: target_run.escalation_rate,
            escalation_rate_delta: target_run.escalation_rate - base_run.escalation_rate,
            baseline_pruned_candidates: base_run.total_pruned_candidates,
            target_pruned_candidates: target_run.total_pruned_candidates,
            pruned_candidates_delta: (target_run.total_pruned_candidates as i64)
                - (base_run.total_pruned_candidates as i64),
            baseline_p95_latency_ms: base_run.p95_latency_ms,
            target_p95_latency_ms: target_run.p95_latency_ms,
            all_citations_preserved,
            query_diffs,
        })
    }

    // -----------------------------------------------------------------------
    // Stats & Integrity Verification
    // -----------------------------------------------------------------------

    pub fn stats(&self) -> Result<StoreStats> {
        let meta = self.catalog.meta()?;
        let counts = self.catalog.counts()?;
        let (pack_segment_count, pack_bytes_on_disk) = self.cas.read().segment_stats()?;
        let catalog_bytes_on_disk = self.catalog.file_size_bytes()?;

        let emb_info = self.embedder_info();
        Ok(StoreStats {
            store_id: meta.store_id,
            format_version: meta.format_version,
            current_epoch: meta.current_epoch,
            embedder_name: emb_info.name,
            embedding_dim: emb_info.dim,
            bucket_count: counts.bucket_count,
            object_count: counts.object_count,
            version_count: counts.version_count,
            span_count: counts.span_count,
            tier1_active_count: counts.tier1_active_count,
            tier1_stale_count: counts.tier1_stale_count,
            tier1_retired_count: counts.tier1_retired_count,
            pending_index_count: counts.pending_index_count,
            candidate_queue_depth: counts.candidate_queue_depth,
            total_recalls: counts.total_recalls,
            tier1_hits: counts.tier1_hits,
            tier2_hits: counts.tier2_hits,
            escalations: counts.escalations,
            total_pruned_candidates: counts.total_pruned_candidates,
            total_scanned_candidates: counts.total_scanned_candidates,
            tier1_bytes: counts.tier1_bytes,
            tier2_bytes: counts.tier2_bytes.max(pack_bytes_on_disk),
            tier1_avg_latency_ms: counts.tier1_avg_latency_ms,
            tier2_avg_latency_ms: counts.tier2_avg_latency_ms,
            unique_chunk_count: counts.unique_chunk_count,
            pack_segment_count,
            pack_bytes_on_disk,
            catalog_bytes_on_disk,
        })
    }

    pub fn verify(&self) -> Result<VerifyReport> {
        let timer = Instant::now();
        let started_at_ms = Utc::now().timestamp_millis();
        let cas_summary = self.cas.read().verify_all_segments()?;
        let (manifests_verified, versions_checked, mut cat_errors) = self
            .catalog
            .verify_manifests_and_refs(&cas_summary.verified_locations)?;

        let mut errors = cas_summary.errors;
        errors.append(&mut cat_errors);

        let report = VerifyReport {
            ok: errors.is_empty(),
            segments_checked: cas_summary.segments_checked,
            chunks_verified: cas_summary.chunks_verified,
            manifests_verified,
            versions_checked,
            bytes_verified: cas_summary.bytes_verified,
            errors,
        };
        let _ = self.catalog.save_job(&JobRecord {
            job_id: format!("job_{}", &Uuid::now_v7().simple().to_string()[..16]),
            kind: JobKind::Verify,
            status: if report.ok { JobStatus::Succeeded } else { JobStatus::Failed },
            bucket: "*".to_string(),
            source_uri: None,
            source_id: None,
            storage_mode: None,
            started_at_ms,
            finished_at_ms: Some(Utc::now().timestamp_millis()),
            duration_ms: timer.elapsed().as_secs_f64() * 1000.0,
            total_items: report.chunks_verified + report.manifests_verified,
            succeeded_count: report.chunks_verified,
            unchanged_count: report.manifests_verified,
            skipped_count: 0,
            deleted_count: 0,
            failed_count: report.errors.len(),
            chunks_created: 0,
            summary: if report.ok {
                format!("{} chunks · {} manifests verified (0 errors)", report.chunks_verified, report.manifests_verified)
            } else {
                format!("{} integrity error(s) found", report.errors.len())
            },
            error: report.errors.first().cloned(),
            items: report
                .errors
                .iter()
                .map(|e| JobItemOutcome {
                    key: "verify".to_string(),
                    source_uri: None,
                    status: JobItemStatus::Failed,
                    chunks_created: 0,
                    byte_len: 0,
                    error: Some(e.clone()),
                })
                .collect(),
            logs: vec![format!(
                "[{}] Verified {} segments · {} chunks · {} manifests ({} errors)",
                Utc::now().format("%H:%M:%S"),
                report.segments_checked,
                report.chunks_verified,
                report.manifests_verified,
                report.errors.len()
            )],
        });
        Ok(report)
    }

    /// Analyzes live CAS pack utilization vs total on-disk bytes for compaction/GC telemetry.
    pub fn compact(&self) -> Result<CompactReport> {
        let timer = Instant::now();
        let started_at_ms = Utc::now().timestamp_millis();
        let verify = self.verify()?;
        let (pack_segments, total_pack_bytes) = self.cas.read().segment_stats()?;
        let live_bytes = verify.bytes_verified;
        let reclaimable_bytes = total_pack_bytes.saturating_sub(live_bytes);
        let report = CompactReport {
            pack_segments,
            live_chunks: verify.chunks_verified,
            live_bytes,
            total_pack_bytes,
            reclaimable_bytes,
        };
        let _ = self.catalog.save_job(&JobRecord {
            job_id: format!("job_{}", &Uuid::now_v7().simple().to_string()[..16]),
            kind: JobKind::Compact,
            status: if verify.ok { JobStatus::Succeeded } else { JobStatus::Partial },
            bucket: "*".to_string(),
            source_uri: None,
            source_id: None,
            storage_mode: None,
            started_at_ms,
            finished_at_ms: Some(Utc::now().timestamp_millis()),
            duration_ms: timer.elapsed().as_secs_f64() * 1000.0,
            total_items: report.live_chunks,
            succeeded_count: report.live_chunks,
            unchanged_count: report.pack_segments,
            skipped_count: 0,
            deleted_count: 0,
            failed_count: verify.errors.len(),
            chunks_created: 0,
            summary: format!(
                "{} segments · {} live chunks · {} B reclaimable",
                report.pack_segments, report.live_chunks, report.reclaimable_bytes
            ),
            error: verify.errors.first().cloned(),
            items: Vec::new(),
            logs: vec![format!(
                "[{}] Analyzed {} pack segments · {} live chunks · {} B reclaimable",
                Utc::now().format("%H:%M:%S"),
                report.pack_segments,
                report.live_chunks,
                report.reclaimable_bytes
            )],
        });
        Ok(report)
    }

    /// Exports a portable `.rmx` archive to bytes along with its `SnapshotSummary`.
    pub fn export_snapshot_bytes(&self) -> Result<(Vec<u8>, SnapshotSummary)> {
        use base64::Engine;
        let buckets = self.list_buckets()?;
        let mut objects_arr = Vec::new();
        let mut memories_arr = Vec::new();
        let mut edges_arr = Vec::new();

        for b in &buckets {
            for obj in self.list_objects(b)? {
                if let Ok((ver, bytes)) = self.get_object(b, &obj.key, Some(&obj.latest_version_id)) {
                    objects_arr.push(serde_json::json!({
                        "bucket": b,
                        "key": obj.key,
                        "metadata": obj.metadata,
                        "version_id": ver.version_id,
                        "data_base64": base64::engine::general_purpose::STANDARD.encode(&bytes),
                    }));
                }
            }
            for m in self.list_memories(b, true)? {
                memories_arr.push(serde_json::to_value(&m)?);
            }
            for e in self.catalog.list_bucket_edges(b)? {
                edges_arr.push(serde_json::to_value(&e)?);
            }
        }
        let schedules = self.list_distill_schedules()?;
        let sources = self.list_data_sources(None)?;

        let payload = serde_json::json!({
            "format_version": 1,
            "exported_at_ms": Utc::now().timestamp_millis(),
            "buckets": buckets,
            "objects": objects_arr,
            "memories": memories_arr,
            "edges": edges_arr,
            "schedules": schedules,
            "sources": sources,
        });
        let payload_json = serde_json::to_string(&payload)?;
        let blake3_hex = blake3::hash(payload_json.as_bytes()).to_hex().to_string();
        let envelope = serde_json::json!({
            "magic": "RUMINEX_RMX_V1",
            "blake3": blake3_hex,
            "payload_json": payload_json,
        });
        let encoded = serde_json::to_vec_pretty(&envelope)?;
        let summary = SnapshotSummary {
            format_version: 1,
            buckets: buckets.len(),
            objects: objects_arr.len(),
            memories: memories_arr.len(),
            edges: edges_arr.len(),
            schedules: schedules.len(),
            bytes: encoded.len(),
        };
        Ok((encoded, summary))
    }

    /// Exports a portable single-file `.rmx` archive containing all buckets, latest Core objects,
    /// Derived Atomic Statements, graph edges, and Distill schedules with BLAKE3 integrity hash.
    pub fn export_snapshot(&self, output_path: impl AsRef<Path>) -> Result<SnapshotSummary> {
        let (encoded, summary) = self.export_snapshot_bytes()?;
        fs::write(output_path.as_ref(), &encoded)?;
        Ok(summary)
    }

    /// Restores a portable `.rmx` archive from raw bytes, verifying its BLAKE3 checksum first.
    pub fn import_snapshot_bytes(&self, raw: &[u8]) -> Result<SnapshotSummary> {
        use base64::Engine;
        let env: serde_json::Value = serde_json::from_slice(raw)?;
        if env.get("magic").and_then(|v| v.as_str()) != Some("RUMINEX_RMX_V1") {
            return Err(RuminexError::InvalidInput(
                "invalid .rmx snapshot magic header".to_string(),
            ));
        }
        let payload_json = env
            .get("payload_json")
            .and_then(|v| v.as_str())
            .ok_or_else(|| RuminexError::InvalidInput("missing snapshot payload_json".to_string()))?;
        let actual_hash = blake3::hash(payload_json.as_bytes()).to_hex().to_string();
        if let Some(expected) = env.get("blake3").and_then(|v| v.as_str()) {
            if expected != actual_hash {
                return Err(RuminexError::CorruptData(
                    "snapshot blake3 checksum mismatch".to_string(),
                ));
            }
        }
        let payload: serde_json::Value = serde_json::from_str(payload_json)?;

        let mut obj_count = 0usize;
        if let Some(objs) = payload.get("objects").and_then(|v| v.as_array()) {
            for o in objs {
                let bucket = o.get("bucket").and_then(|v| v.as_str()).unwrap_or("default");
                let key = o.get("key").and_then(|v| v.as_str()).unwrap_or("");
                let b64 = o.get("data_base64").and_then(|v| v.as_str()).unwrap_or("");
                let meta: Metadata = o
                    .get("metadata")
                    .cloned()
                    .and_then(|v| serde_json::from_value(v).ok())
                    .unwrap_or_default();
                if !key.is_empty() {
                    let bytes = base64::engine::general_purpose::STANDARD
                        .decode(b64)
                        .map_err(|e| RuminexError::InvalidInput(format!("bad snapshot base64: {e}")))?;
                    self.put_object(bucket, key, &bytes, meta, true)?;
                    obj_count += 1;
                }
            }
        }
        let mut mem_count = 0usize;
        if let Some(mems) = payload.get("memories").and_then(|v| v.as_array()) {
            for mv in mems {
                if let Ok(mem) = serde_json::from_value::<Tier1Memory>(mv.clone()) {
                    self.catalog.insert_tier1_memory(&mem, &[])?;
                    mem_count += 1;
                }
            }
        }
        let mut edge_count = 0usize;
        if let Some(edges) = payload.get("edges").and_then(|v| v.as_array()) {
            for ev in edges {
                if let Ok(edge) = serde_json::from_value::<GraphEdge>(ev.clone()) {
                    let dummy = self.catalog.get_tier1_memory(&edge.bucket, &edge.from_id)?;
                    if let Some(m) = dummy {
                        self.catalog.insert_tier1_memory(&m, &[edge])?;
                        edge_count += 1;
                    }
                }
            }
        }
        let mut sch_count = 0usize;
        if let Some(scheds) = payload.get("schedules").and_then(|v| v.as_array()) {
            for sv in scheds {
                if let Ok(sch) = serde_json::from_value::<DistillSchedule>(sv.clone()) {
                    let _ = self.catalog.upsert_distill_schedule(sch);
                    sch_count += 1;
                }
            }
        }
        if let Some(sources) = payload.get("sources").and_then(|v| v.as_array()) {
            for sv in sources {
                if let Ok(src) = serde_json::from_value::<DataSourceRecord>(sv.clone()) {
                    let _ = self.catalog.save_data_source(&src);
                }
            }
        }

        let buckets = payload
            .get("buckets")
            .and_then(|v| v.as_array())
            .map(|a| a.len())
            .unwrap_or(1);
        Ok(SnapshotSummary {
            format_version: 1,
            buckets,
            objects: obj_count,
            memories: mem_count,
            edges: edge_count,
            schedules: sch_count,
            bytes: raw.len(),
        })
    }

    /// Restores a portable `.rmx` archive into this store, verifying its BLAKE3 checksum first.
    pub fn import_snapshot(&self, input_path: impl AsRef<Path>) -> Result<SnapshotSummary> {
        let raw = fs::read(input_path.as_ref())?;
        self.import_snapshot_bytes(&raw)
    }

    // -----------------------------------------------------------------------
    // Internal Helpers
    // -----------------------------------------------------------------------

    fn build_related_index(&self, bucket: &str) -> Result<HashMap<String, Vec<String>>> {
        let edges = self.catalog.list_bucket_edges(bucket)?;
        let mut map: HashMap<String, Vec<String>> = HashMap::new();
        for e in edges {
            if matches!(
                e.kind,
                EdgeKind::RelatesTo | EdgeKind::CoOccursInQuery | EdgeKind::RefinedBy
            ) {
                let a = map.entry(e.from_id.clone()).or_default();
                if a.len() < 5 && !a.contains(&e.to_id) {
                    a.push(e.to_id.clone());
                }
                let b = map.entry(e.to_id.clone()).or_default();
                if b.len() < 5 && !b.contains(&e.from_id) {
                    b.push(e.from_id.clone());
                }
            }
        }
        Ok(map)
    }

    fn log_query_trace(&self, options: &RecallOptions, resp: &RecallResponse) -> Result<()> {
        let trace = QueryTrace {
            trace_id: format!("tr_{}", &Uuid::now_v7().simple().to_string()[..24]),
            bucket: options.bucket.clone(),
            query: options.query.clone(),
            filters: options.filters.clone(),
            tier_policy: options.tier_policy,
            min_confidence: options.min_confidence,
            top_k: options.top_k,
            exact: options.exact,
            epoch: resp.epoch,
            served_tier: resp.served_tier,
            escalated: resp.escalated,
            hit_ids: resp.hits.iter().map(|h| h.id.clone()).collect(),
            scores: resp.hits.iter().map(|h| h.score).collect(),
            source_refs: resp
                .hits
                .iter()
                .flat_map(|h| h.source_refs.clone())
                .collect(),
            candidates_scanned: resp.candidates_scanned,
            candidates_pruned: resp.candidates_pruned,
            latency_ms: resp.latency_ms,
            timestamp_ms: Utc::now().timestamp_millis(),
        };
        self.catalog.append_query_trace(&trace)
    }

    fn build_suite_from_logs(
        &self,
        bucket: Option<&str>,
        baseline_epoch: u64,
    ) -> Result<Vec<ReplaySuiteEntry>> {
        let buckets = match bucket {
            Some(b) => {
                validate_bucket(b)?;
                vec![b.to_string()]
            }
            None => self.catalog.list_buckets()?,
        };

        let mut entries = Vec::new();
        let mut seen = HashSet::new();

        for b in &buckets {
            let mut traces = self.catalog.list_query_traces(b, Some(baseline_epoch))?;
            if traces.is_empty() {
                traces = self.catalog.list_query_traces(b, None)?;
            }
            for tr in traces {
                let dedup = format!(
                    "{}\0{}\0{:?}\0{}",
                    tr.bucket,
                    tr.query,
                    tr.filters,
                    tr.tier_policy.as_str()
                );
                if seen.insert(dedup) {
                    entries.push(ReplaySuiteEntry {
                        query: tr.query,
                        bucket: tr.bucket,
                        filters: tr.filters,
                        tier_policy: tr.tier_policy,
                        min_confidence: tr.min_confidence,
                        top_k: tr.top_k,
                        exact: tr.exact,
                    });
                }
            }
        }
        Ok(entries)
    }

    fn read_object_bytes(&self, rec: &ObjectVersionRecord) -> Result<Vec<u8>> {
        if rec.storage_mode == StorageMode::Reference {
            if let Some(ref uri) = rec.source_uri {
                return crate::storage::read_source_uri_bytes(uri);
            }
        }
        self.read_manifest_bytes(&rec.manifest_hash)
    }

    fn read_manifest_bytes(&self, manifest_hash_hex: &str) -> Result<Vec<u8>> {
        let manifest = self.catalog.get_manifest(manifest_hash_hex)?;
        let cas = self.cas.read();
        let mut out = Vec::with_capacity(manifest.byte_len as usize);

        for chunk_ref in &manifest.chunks {
            let hash = decode_hex_hash(&chunk_ref.hash)?;
            let loc = self.catalog.get_chunk_location(&hash)?.ok_or_else(|| {
                RuminexError::CorruptData(format!("missing chunk pointer {}", chunk_ref.hash))
            })?;
            let bytes = cas.read_chunk(loc, &hash)?;
            out.extend_from_slice(&bytes);
        }

        let actual_content_hash = blake3::hash(&out).to_hex().to_string();
        if actual_content_hash != manifest.content_hash {
            return Err(RuminexError::CorruptData(format!(
                "object content hash mismatch for {}/{}@{}",
                manifest.bucket, manifest.key, manifest.version_id
            )));
        }

        Ok(out)
    }

    fn index_version_locked(
        &self,
        bucket: &str,
        key: &str,
        version_id: &str,
        preloaded_data: Option<&[u8]>,
        superseded_version_id: Option<&str>,
        pre_extracted: Option<ExtractOutcome>,
    ) -> Result<()> {
        let rec = self.catalog.get_version_record(bucket, key, version_id)?;
        let outcome = match pre_extracted {
            Some(o) => o,
            None => {
                let owned_data;
                let data: &[u8] = match preloaded_data {
                    Some(d) => d,
                    None => {
                        owned_data = self.read_object_bytes(&rec)?;
                        &owned_data
                    }
                };
                let eff_cfg = self.effective_extractor_config().ok().map(|(c, _)| c);
                let opts = ExtractOptions {
                    extractor_cfg: eff_cfg.as_ref(),
                    enable_vision_ocr: true,
                    extract_archives: true,
                };
                extract_spans_with_options(key, data, &opts)
            }
        };

        match outcome {
            ExtractOutcome::Unsupported { reason, .. } | ExtractOutcome::Skipped { reason, .. } => {
                self.catalog.mark_index_status(
                    bucket,
                    key,
                    version_id,
                    IndexStatus::Unsupported,
                    Some(reason),
                )?;
                Ok(())
            }
            ExtractOutcome::Spans { spans, .. } => {
                let res: Result<()> = (|| {
                    let texts: Vec<&str> = spans.iter().map(|s| s.text.as_str()).collect();
                    let embeddings = self.current_embedder().embed_batch(&texts)?;

                    self.ensure_vector_store(bucket)?;
                    let slots = {
                        let mut vecs = self.vectors.write();
                        let store = vecs.get_mut(bucket).ok_or_else(|| {
                            RuminexError::Internal("vector store missing".to_string())
                        })?;
                        store.append_batch(&embeddings)?
                    };

                    let mut records = Vec::with_capacity(spans.len());
                    let mut lexical_batch = Vec::with_capacity(spans.len());

                    for (ext, slot) in spans.into_iter().zip(slots.into_iter()) {
                        let span_id = format!(
                            "sp_{}",
                            &blake3::hash(
                                format!(
                                    "{bucket}\0{key}\0{version_id}\0{}\0{}\0{}",
                                    ext.ordinal, ext.byte_start, ext.byte_end
                                )
                                .as_bytes()
                            )
                            .to_hex()[..24]
                        );
                        let span_hash = blake3::hash(ext.text.as_bytes()).to_hex().to_string();
                        let mut span_meta = rec.metadata.clone();
                        if let Some(ref sec) = ext.section {
                            span_meta.insert("_section".to_string(), sec.clone());
                        }
                        if let Some(pg) = ext.page {
                            span_meta.insert("_page".to_string(), pg.to_string());
                        }
                        let record = SpanRecord {
                            span_id: span_id.clone(),
                            ordinal: ext.ordinal,
                            source_ref: SourceRef {
                                bucket: bucket.to_string(),
                                key: key.to_string(),
                                version_id: version_id.to_string(),
                                span_id,
                                byte_start: ext.byte_start,
                                byte_end: ext.byte_end,
                                char_start: ext.char_start,
                                char_end: ext.char_end,
                                page: ext.page,
                                time_start_ms: None,
                                time_end_ms: None,
                            },
                            content_hash: span_hash,
                            section: ext.section,
                            preview: ext.preview,
                            metadata: span_meta,
                            vector_slot: Some(slot),
                            ingested_epoch: rec.ingested_epoch,
                            superseded_epoch: None,
                            extracted_text: if ext.is_extracted {
                                Some(ext.text.clone())
                            } else {
                                None
                            },
                        };
                        lexical_batch.push((record.clone(), ext.text));
                        records.push(record);
                    }

                    self.ensure_lexical_index(bucket)?;
                    {
                        let mut lex = self.lexical.write();
                        let idx = lex.get_mut(bucket).ok_or_else(|| {
                            RuminexError::Internal("lexical index missing".to_string())
                        })?;
                        idx.index_spans(&lexical_batch)?;
                    }

                    self.catalog.commit_indexed_spans(
                        bucket,
                        key,
                        version_id,
                        &records,
                        superseded_version_id,
                        rec.ingested_epoch,
                    )?;
                    Ok(())
                })();

                if let Err(err) = res {
                    let _ = self.catalog.mark_index_status(
                        bucket,
                        key,
                        version_id,
                        IndexStatus::Failed,
                        Some(err.to_string()),
                    );
                    return Err(err);
                }
                Ok(())
            }
        }
    }

    fn ensure_lexical_index(&self, bucket: &str) -> Result<()> {
        if self.lexical.read().contains_key(bucket) {
            return Ok(());
        }
        let mut map = self.lexical.write();
        if !map.contains_key(bucket) {
            let idx = BucketLexicalIndex::open(&self.root, bucket)?;
            map.insert(bucket.to_string(), idx);
        }
        Ok(())
    }

    fn ensure_vector_store(&self, bucket: &str) -> Result<()> {
        if self.vectors.read().contains_key(bucket) {
            return Ok(());
        }
        let dim = self.current_embedder().dim();
        let mut map = self.vectors.write();
        if !map.contains_key(bucket) {
            let store = BucketVectorStore::open(&self.root, bucket, dim)?;
            map.insert(bucket.to_string(), store);
        }
        Ok(())
    }

    fn search_lexical(
        &self,
        bucket: &str,
        query: &str,
        filters: &Metadata,
        limit: usize,
    ) -> Result<Vec<crate::lexical::LexicalHit>> {
        self.ensure_lexical_index(bucket)?;
        let map = self.lexical.read();
        let idx = map.get(bucket).ok_or_else(|| {
            RuminexError::Internal("lexical index missing after initialization".to_string())
        })?;
        idx.search(query, filters, limit)
    }
}

fn is_tier1_visible_at(mem: &Tier1Memory, epoch: u64, is_replay: bool) -> bool {
    if mem.rumination_epoch > epoch {
        return false;
    }
    if is_replay {
        let retired_at = mem.retired_epoch.map_or(mem.retired, |re| epoch >= re);
        let stale_at = mem.stale_epoch.map_or(mem.stale, |se| epoch >= se);
        !retired_at && !stale_at
    } else {
        !mem.retired && !mem.stale
    }
}

fn is_stop_word(w: &str) -> bool {
    matches!(
        w,
        "a" | "an"
            | "the"
            | "is"
            | "are"
            | "was"
            | "were"
            | "be"
            | "to"
            | "of"
            | "in"
            | "for"
            | "on"
            | "with"
            | "at"
            | "by"
            | "from"
            | "as"
            | "and"
            | "or"
            | "how"
            | "does"
            | "do"
            | "did"
            | "what"
            | "when"
            | "where"
            | "why"
            | "which"
            | "who"
            | "that"
            | "this"
            | "it"
    )
}

fn token_overlap_score(query_tokens: &[String], text: &str) -> f32 {
    if query_tokens.is_empty() {
        return 0.0;
    }
    let text_tokens: Vec<String> = tokenize(text);
    if text_tokens.is_empty() {
        return 0.0;
    }
    let text_set: HashSet<&str> = text_tokens.iter().map(|s| s.as_str()).collect();

    let content_q: Vec<&str> = query_tokens
        .iter()
        .map(|s| s.as_str())
        .filter(|w| !is_stop_word(w))
        .collect();
    let effective_q: HashSet<&str> = if content_q.is_empty() {
        query_tokens.iter().map(|s| s.as_str()).collect()
    } else {
        content_q.into_iter().collect()
    };

    let matched = effective_q
        .iter()
        .filter(|&&q| {
            if text_set.contains(q) {
                return true;
            }
            if q.len() >= 4 {
                let prefix = &q[..q.len().min(5)];
                return text_tokens
                    .iter()
                    .any(|t| t.len() >= 4 && (t.starts_with(q) || q.starts_with(t.as_str()) || t.starts_with(prefix)));
            }
            false
        })
        .count();
    matched as f32 / effective_q.len() as f32
}

fn select_routing_cluster_spans(
    clusters: &[RoutingCluster],
    query_vec: &[f32],
    query_tokens: &[String],
) -> HashSet<String> {
    let q_set: HashSet<&str> = query_tokens.iter().map(|s| s.as_str()).collect();
    let mut scored: Vec<(f32, &RoutingCluster)> = clusters
        .iter()
        .map(|cl| {
            let cos = cosine_similarity(query_vec, &cl.centroid).max(0.0);
            let kw_hits = cl
                .keywords
                .iter()
                .filter(|kw| q_set.contains(kw.as_str()))
                .count();
            let kw_score = if q_set.is_empty() {
                0.0
            } else {
                kw_hits as f32 / q_set.len() as f32
            };
            (0.65 * cos + 0.35 * kw_score, cl)
        })
        .collect();

    scored.sort_by(|a, b| {
        b.0.total_cmp(&a.0)
            .then_with(|| a.1.cluster_id.cmp(&b.1.cluster_id))
    });

    let keep = (clusters.len() / 2).clamp(1, 4);
    let mut out = HashSet::new();
    for (_, cl) in scored.into_iter().take(keep) {
        for sid in &cl.span_ids {
            out.insert(sid.clone());
        }
    }
    out
}

fn percentile(values: &[f64], p: f64) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let idx = ((sorted.len() as f64 - 1.0) * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn matches_filters(metadata: &Metadata, filters: &Metadata) -> bool {
    filters
        .iter()
        .all(|(k, v)| metadata.get(k).map(|mv| mv == v).unwrap_or(false))
}

pub fn default_embedding_dim() -> usize {
    DEFAULT_EMBEDDING_DIM
}

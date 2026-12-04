use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use chrono::Utc;
use redb::{Database, ReadableTable, ReadableTableMetadata, TableDefinition};
use uuid::Uuid;

use crate::cas::ChunkLocation;
use crate::error::{Result, RuminexError};
use crate::types::{
    compute_vitality, BucketTelemetry, CachedProjection, DistillRunRecord, DistillSchedule,
    EdgeKind, EpochRecord, ExtractorConfig, GraphEdge, IndexStatus, ObjectManifest, ObjectSummary,
    ObjectVersionRecord, QueryTrace, RoutingCluster, SchemaDefinition, SpanHitStat, SpanRecord,
    Tier1Memory,
};

pub const FORMAT_VERSION: u32 = 1;
pub const INITIAL_EPOCH: u64 = 1;

const STORE_META: TableDefinition<&str, &[u8]> = TableDefinition::new("store_meta");
const BUCKETS: TableDefinition<&str, i64> = TableDefinition::new("buckets");
const CHUNKS: TableDefinition<&[u8], &[u8]> = TableDefinition::new("chunks");
const MANIFESTS: TableDefinition<&[u8], &[u8]> = TableDefinition::new("manifests");
const OBJECTS_LATEST: TableDefinition<&str, &str> = TableDefinition::new("objects_latest");
const OBJECT_VERSIONS: TableDefinition<&str, &[u8]> = TableDefinition::new("object_versions");
const SPANS: TableDefinition<&str, &[u8]> = TableDefinition::new("spans");
const VERSION_SPANS: TableDefinition<&str, &[u8]> = TableDefinition::new("version_spans");
const PENDING_INDEX: TableDefinition<&str, i64> = TableDefinition::new("pending_index");

// Milestone 2 tables: Tier 1, Graph Lineage, Telemetry, Epochs, Routing, Schema-on-Read, Replay
const TIER1_MEMORIES: TableDefinition<&str, &[u8]> = TableDefinition::new("tier1_memories");
const GRAPH_EDGES: TableDefinition<&str, &[u8]> = TableDefinition::new("graph_edges");
const SPAN_HIT_STATS: TableDefinition<&str, &[u8]> = TableDefinition::new("span_hit_stats");
const BUCKET_TELEMETRY: TableDefinition<&str, &[u8]> = TableDefinition::new("bucket_telemetry");
const EPOCHS: TableDefinition<u64, &[u8]> = TableDefinition::new("epochs");
const ROUTING_CLUSTERS: TableDefinition<&str, &[u8]> = TableDefinition::new("routing_clusters");
const SCHEMAS: TableDefinition<&str, &[u8]> = TableDefinition::new("schemas");
const SCHEMA_CACHE: TableDefinition<&str, &[u8]> = TableDefinition::new("schema_cache");
const REPLAY_LOGS: TableDefinition<&str, &[u8]> = TableDefinition::new("replay_logs");
const DISTILL_RUNS: TableDefinition<&str, &[u8]> = TableDefinition::new("distill_runs");
const DISTILL_SCHEDULES: TableDefinition<&str, &[u8]> = TableDefinition::new("distill_schedules");
const JOBS: TableDefinition<&str, &[u8]> = TableDefinition::new("jobs");
const DATA_SOURCES: TableDefinition<&str, &[u8]> = TableDefinition::new("data_sources");

#[derive(Debug, Clone)]
pub struct CatalogMeta {
    pub store_id: String,
    pub format_version: u32,
    pub current_epoch: u64,
    pub embedder_name: String,
    pub embedding_dim: usize,
}

#[derive(Debug, Clone)]
pub struct CatalogCounts {
    pub bucket_count: usize,
    pub object_count: usize,
    pub version_count: usize,
    pub span_count: usize,
    pub tier1_active_count: usize,
    pub tier1_stale_count: usize,
    pub tier1_retired_count: usize,
    pub pending_index_count: usize,
    pub candidate_queue_depth: usize,
    pub unique_chunk_count: usize,
    pub total_recalls: u64,
    pub tier1_hits: u64,
    pub tier2_hits: u64,
    pub escalations: u64,
    pub total_pruned_candidates: u64,
    pub total_scanned_candidates: u64,
    pub tier1_bytes: u64,
    pub tier2_bytes: u64,
    pub tier1_avg_latency_ms: f64,
    pub tier2_avg_latency_ms: f64,
}

pub struct Catalog {
    db: Database,
    path: PathBuf,
}

impl Catalog {
    pub fn create(store_root: &Path, embedder_name: &str, embedding_dim: usize) -> Result<Self> {
        let path = store_root.join("catalog.redb");
        if path.exists() {
            return Err(RuminexError::StoreAlreadyExists(
                store_root.display().to_string(),
            ));
        }

        let db = Database::create(&path)?;
        let write_txn = db.begin_write()?;
        {
            let mut meta = write_txn.open_table(STORE_META)?;
            let store_id = Uuid::now_v7().to_string();
            meta.insert("store_id", store_id.as_bytes())?;
            meta.insert("format_version", FORMAT_VERSION.to_le_bytes().as_slice())?;
            meta.insert("current_epoch", INITIAL_EPOCH.to_le_bytes().as_slice())?;
            meta.insert("embedder_name", embedder_name.as_bytes())?;
            meta.insert(
                "embedding_dim",
                (embedding_dim as u64).to_le_bytes().as_slice(),
            )?;

            let genesis = EpochRecord {
                epoch: INITIAL_EPOCH,
                parent_epoch: 0,
                bucket: "*".to_string(),
                mode: "init".to_string(),
                consolidated_memories: 0,
                retired_memories: 0,
                clusters_updated: 0,
                reembedded_count: 0,
                created_at_ms: Utc::now().timestamp_millis(),
            };
            let genesis_bytes = serde_json::to_vec(&genesis)?;
            let mut epochs = write_txn.open_table(EPOCHS)?;
            epochs.insert(INITIAL_EPOCH, genesis_bytes.as_slice())?;
            drop(epochs);
            drop(meta);

            ensure_all_tables(&write_txn)?;
        }
        write_txn.commit()?;

        Ok(Self { db, path })
    }

    pub fn open(store_root: &Path) -> Result<Self> {
        let path = store_root.join("catalog.redb");
        if !path.exists() {
            return Err(RuminexError::StoreNotInitialized(
                store_root.display().to_string(),
            ));
        }
        let db = Database::open(&path)?;
        // Ensure any tables added in newer versions exist cleanly
        let write_txn = db.begin_write()?;
        ensure_all_tables(&write_txn)?;
        write_txn.commit()?;
        Ok(Self { db, path })
    }

    pub fn file_size_bytes(&self) -> Result<u64> {
        Ok(std::fs::metadata(&self.path)?.len())
    }

    pub fn meta(&self) -> Result<CatalogMeta> {
        let txn = self.db.begin_read()?;
        let table = txn.open_table(STORE_META)?;

        let store_id = table
            .get("store_id")?
            .ok_or_else(|| RuminexError::CorruptData("missing store_id".to_string()))?;
        let store_id = String::from_utf8(store_id.value().to_vec())
            .map_err(|e| RuminexError::CorruptData(format!("invalid store_id utf8: {e}")))?;

        let format_version = table
            .get("format_version")?
            .ok_or_else(|| RuminexError::CorruptData("missing format_version".to_string()))?;
        let format_version = u32::from_le_bytes(
            format_version
                .value()
                .try_into()
                .map_err(|_| RuminexError::CorruptData("bad format_version".to_string()))?,
        );

        let current_epoch = table
            .get("current_epoch")?
            .ok_or_else(|| RuminexError::CorruptData("missing current_epoch".to_string()))?;
        let current_epoch = u64::from_le_bytes(
            current_epoch
                .value()
                .try_into()
                .map_err(|_| RuminexError::CorruptData("bad current_epoch".to_string()))?,
        );

        let embedder_name = match table.get("embedder_name")? {
            Some(v) => String::from_utf8(v.value().to_vec())
                .unwrap_or_else(|_| "local-deterministic-v1".to_string()),
            None => "local-deterministic-v1".to_string(),
        };

        let embedding_dim = table
            .get("embedding_dim")?
            .ok_or_else(|| RuminexError::CorruptData("missing embedding_dim".to_string()))?;
        let embedding_dim = u64::from_le_bytes(
            embedding_dim
                .value()
                .try_into()
                .map_err(|_| RuminexError::CorruptData("bad embedding_dim".to_string()))?,
        ) as usize;

        Ok(CatalogMeta {
            store_id,
            format_version,
            current_epoch,
            embedder_name,
            embedding_dim,
        })
    }

    pub fn update_embedder_meta(&self, embedder_name: &str, embedding_dim: usize) -> Result<()> {
        let write_txn = self.db.begin_write()?;
        {
            let mut meta = write_txn.open_table(STORE_META)?;
            meta.insert("embedder_name", embedder_name.as_bytes())?;
            meta.insert(
                "embedding_dim",
                (embedding_dim as u64).to_le_bytes().as_slice(),
            )?;
        }
        write_txn.commit()?;
        Ok(())
    }

    pub fn update_tier1_memories(&self, memories: &[Tier1Memory]) -> Result<()> {
        if memories.is_empty() {
            return Ok(());
        }
        let write_txn = self.db.begin_write()?;
        {
            let mut t1 = write_txn.open_table(TIER1_MEMORIES)?;
            for mem in memories {
                let mk = bucket_item_key(&mem.bucket, &mem.memory_id);
                let bytes = serde_json::to_vec(mem)?;
                t1.insert(mk.as_str(), bytes.as_slice())?;
            }
        }
        write_txn.commit()?;
        Ok(())
    }

    pub fn list_buckets(&self) -> Result<Vec<String>> {
        let txn = self.db.begin_read()?;
        let table = txn.open_table(BUCKETS)?;
        let mut out = Vec::new();
        for item in table.iter()? {
            let (k, _) = item?;
            out.push(k.value().to_string());
        }
        Ok(out)
    }

    pub fn create_bucket(&self, bucket: &str) -> Result<bool> {
        let write_txn = self.db.begin_write()?;
        let existed = {
            let mut table = write_txn.open_table(BUCKETS)?;
            let exists = table.get(bucket)?.is_some();
            if !exists {
                table.insert(bucket, Utc::now().timestamp_millis())?;
            }
            exists
        };
        write_txn.commit()?;
        Ok(!existed)
    }

    pub fn get_chunk_location(&self, hash: &[u8; 32]) -> Result<Option<ChunkLocation>> {
        let txn = self.db.begin_read()?;
        let table = txn.open_table(CHUNKS)?;
        match table.get(hash.as_slice())? {
            Some(v) => Ok(Some(decode_chunk_loc(v.value())?)),
            None => Ok(None),
        }
    }

    /// Returns the highest committed byte end offset within `segment_id` across all committed chunks.
    pub fn committed_segment_high_water(&self, segment_id: u32) -> Result<u64> {
        let txn = self.db.begin_read()?;
        let table = txn.open_table(CHUNKS)?;
        let mut max_end = 0u64;
        for item in table.iter()? {
            let (_, v) = item?;
            let loc = decode_chunk_loc(v.value())?;
            if loc.segment_id == segment_id {
                let end = loc.offset + crate::cas::PACK_HEADER_LEN as u64 + loc.byte_len as u64;
                if end > max_end {
                    max_end = end;
                }
            }
        }
        Ok(max_end)
    }

    /// Atomically commits new chunk pointers, immutable manifest, object version record,
    /// latest pointer (superseding any prior version, recording `SUPERSEDED_BY` edge, and
    /// propagating `stale = true` to dependent Tier 1 memories), and pending index entry.
    pub fn commit_object_version(
        &self,
        new_chunks: &[([u8; 32], ChunkLocation)],
        manifest_hash: &[u8; 32],
        manifest: &ObjectManifest,
        record: &ObjectVersionRecord,
    ) -> Result<Option<String>> {
        let manifest_bytes = serde_json::to_vec(manifest)?;
        let record_bytes = serde_json::to_vec(record)?;
        let obj_key = object_key(&record.bucket, &record.key);
        let ver_key = version_key(&record.bucket, &record.key, &record.version_id);

        let write_txn = self.db.begin_write()?;
        let previous_version_id: Option<String>;
        {
            let mut buckets = write_txn.open_table(BUCKETS)?;
            if buckets.get(record.bucket.as_str())?.is_none() {
                buckets.insert(record.bucket.as_str(), Utc::now().timestamp_millis())?;
            }

            let mut chunks = write_txn.open_table(CHUNKS)?;
            for (hash, loc) in new_chunks {
                if chunks.get(hash.as_slice())?.is_none() {
                    let encoded = encode_chunk_loc(*loc);
                    chunks.insert(hash.as_slice(), encoded.as_slice())?;
                }
            }

            let mut manifests = write_txn.open_table(MANIFESTS)?;
            manifests.insert(manifest_hash.as_slice(), manifest_bytes.as_slice())?;

            let mut latest = write_txn.open_table(OBJECTS_LATEST)?;
            previous_version_id = latest
                .get(obj_key.as_str())?
                .map(|v| v.value().to_string());
            latest.insert(obj_key.as_str(), record.version_id.as_str())?;

            let mut versions = write_txn.open_table(OBJECT_VERSIONS)?;
            if let Some(ref prev_id) = previous_version_id {
                let prev_key = version_key(&record.bucket, &record.key, prev_id);
                let prev_bytes = versions.get(prev_key.as_str())?.map(|v| v.value().to_vec());
                if let Some(bytes) = prev_bytes {
                    let mut prev_rec: ObjectVersionRecord = serde_json::from_slice(&bytes)?;
                    prev_rec.superseded_epoch = Some(record.ingested_epoch);
                    prev_rec.superseded_by = Some(record.version_id.clone());
                    let updated = serde_json::to_vec(&prev_rec)?;
                    versions.insert(prev_key.as_str(), updated.as_slice())?;
                }

                // Record SUPERSEDED_BY lineage edge
                let mut edges = write_txn.open_table(GRAPH_EDGES)?;
                let edge_id = format!(
                    "ed_sup_{}",
                    &blake3::hash(
                        format!("{}\0{prev_id}\0{}", record.bucket, record.version_id).as_bytes()
                    )
                    .to_hex()[..20]
                );
                let edge = GraphEdge {
                    edge_id: edge_id.clone(),
                    bucket: record.bucket.clone(),
                    kind: EdgeKind::SupersededBy,
                    from_id: prev_id.clone(),
                    to_id: record.version_id.clone(),
                    weight: 1.0,
                    epoch: record.ingested_epoch,
                    created_at_ms: record.created_at_ms,
                    metadata: {
                        let mut m = crate::types::Metadata::new();
                        m.insert("key".to_string(), record.key.clone());
                        m
                    },
                };
                let ek = bucket_item_key(&record.bucket, &edge_id);
                let edge_bytes = serde_json::to_vec(&edge)?;
                edges.insert(ek.as_str(), edge_bytes.as_slice())?;

                // Propagate staleness to any Tier 1 memory citing the superseded version
                propagate_stale_in_txn(
                    &write_txn,
                    &record.bucket,
                    &record.key,
                    Some(prev_id.as_str()),
                    record.ingested_epoch,
                    &format!("source object {} superseded by {}", record.key, record.version_id),
                )?;
            }

            versions.insert(ver_key.as_str(), record_bytes.as_slice())?;

            let mut pending = write_txn.open_table(PENDING_INDEX)?;
            pending.insert(ver_key.as_str(), record.created_at_ms)?;
        }
        write_txn.commit()?;

        Ok(previous_version_id)
    }

    /// Soft-deletes the latest pointer for `(bucket, key)`, marks its version & spans inactive
    /// at `epoch`, and propagates `stale = true` to all dependent Tier 1 memories.
    /// Raw CAS chunks and manifests remain intact for auditability and historical replay.
    pub fn delete_object_latest(
        &self,
        bucket: &str,
        key: &str,
        epoch: u64,
    ) -> Result<(String, usize)> {
        let obj_key = object_key(bucket, key);
        let write_txn = self.db.begin_write()?;
        let deleted_vid: String;
        let stale_marked: usize;
        {
            let mut latest = write_txn.open_table(OBJECTS_LATEST)?;
            let prev = latest
                .remove(obj_key.as_str())?
                .map(|v| v.value().to_string())
                .ok_or_else(|| RuminexError::NotFound(format!("object {bucket}/{key}")))?;
            deleted_vid = prev;

            let vk = version_key(bucket, key, &deleted_vid);
            let mut versions = write_txn.open_table(OBJECT_VERSIONS)?;
            let existing_ver = versions.get(vk.as_str())?.map(|v| v.value().to_vec());
            if let Some(bytes) = existing_ver {
                let mut rec: ObjectVersionRecord = serde_json::from_slice(&bytes)?;
                rec.deleted_epoch = Some(epoch);
                rec.superseded_epoch = Some(epoch);
                let updated = serde_json::to_vec(&rec)?;
                versions.insert(vk.as_str(), updated.as_slice())?;
            }

            let ver_spans = write_txn.open_table(VERSION_SPANS)?;
            let span_ids: Vec<String> = ver_spans
                .get(vk.as_str())?
                .map(|v| serde_json::from_slice(v.value()))
                .transpose()?
                .unwrap_or_default();
            drop(ver_spans);

            let mut spans_table = write_txn.open_table(SPANS)?;
            for sid in span_ids {
                let sk = span_key(bucket, &sid);
                let existing_sp = spans_table.get(sk.as_str())?.map(|v| v.value().to_vec());
                if let Some(bytes) = existing_sp {
                    let mut sp: SpanRecord = serde_json::from_slice(&bytes)?;
                    if sp.superseded_epoch.is_none() {
                        sp.superseded_epoch = Some(epoch);
                        let updated = serde_json::to_vec(&sp)?;
                        spans_table.insert(sk.as_str(), updated.as_slice())?;
                    }
                }
            }
            drop(spans_table);

            stale_marked = propagate_stale_in_txn(
                &write_txn,
                bucket,
                key,
                Some(&deleted_vid),
                epoch,
                &format!("source object {key} deleted"),
            )?;
        }
        write_txn.commit()?;
        Ok((deleted_vid, stale_marked))
    }

    pub fn resolve_version_id(
        &self,
        bucket: &str,
        key: &str,
        version_id: Option<&str>,
    ) -> Result<String> {
        if let Some(vid) = version_id {
            return Ok(vid.to_string());
        }
        let txn = self.db.begin_read()?;
        let latest = txn.open_table(OBJECTS_LATEST)?;
        let obj_key = object_key(bucket, key);
        latest
            .get(obj_key.as_str())?
            .map(|v| v.value().to_string())
            .ok_or_else(|| RuminexError::NotFound(format!("object {bucket}/{key}")))
    }

    pub fn get_version_record(
        &self,
        bucket: &str,
        key: &str,
        version_id: &str,
    ) -> Result<ObjectVersionRecord> {
        let txn = self.db.begin_read()?;
        let table = txn.open_table(OBJECT_VERSIONS)?;
        let vk = version_key(bucket, key, version_id);
        let guard = table
            .get(vk.as_str())?
            .ok_or_else(|| RuminexError::NotFound(format!("version {bucket}/{key}@{version_id}")))?;
        Ok(serde_json::from_slice(guard.value())?)
    }

    pub fn list_object_versions(&self, bucket: &str, key: &str) -> Result<Vec<ObjectVersionRecord>> {
        let txn = self.db.begin_read()?;
        let table = txn.open_table(OBJECT_VERSIONS)?;
        let start = format!("{bucket}\0{key}\0");
        let end = format!("{bucket}\0{key}\x01");
        let mut out: Vec<ObjectVersionRecord> = Vec::new();
        for item in table.range(start.as_str()..end.as_str())? {
            let (_, val) = item?;
            out.push(serde_json::from_slice(val.value())?);
        }
        out.sort_by_key(|v| v.created_at_ms);
        Ok(out)
    }

    pub fn list_bucket_versions(&self, bucket: &str) -> Result<Vec<ObjectVersionRecord>> {
        let txn = self.db.begin_read()?;
        let table = txn.open_table(OBJECT_VERSIONS)?;
        let start = format!("{bucket}\0");
        let end = format!("{bucket}\x01");
        let mut out: Vec<ObjectVersionRecord> = Vec::new();
        for item in table.range(start.as_str()..end.as_str())? {
            let (_, val) = item?;
            out.push(serde_json::from_slice(val.value())?);
        }
        Ok(out)
    }

    pub fn list_bucket_objects(&self, bucket: &str) -> Result<Vec<ObjectSummary>> {
        let txn = self.db.begin_read()?;
        let latest = txn.open_table(OBJECTS_LATEST)?;
        let versions = txn.open_table(OBJECT_VERSIONS)?;
        let start = format!("{bucket}\0");
        let end = format!("{bucket}\x01");

        // Count versions per key in this bucket
        let mut ver_counts: HashMap<String, usize> = HashMap::new();
        for item in versions.range(start.as_str()..end.as_str())? {
            let (_, v) = item?;
            let rec: ObjectVersionRecord = serde_json::from_slice(v.value())?;
            *ver_counts.entry(rec.key).or_insert(0) += 1;
        }

        let mut out = Vec::new();
        for item in latest.range(start.as_str()..end.as_str())? {
            let (k, vid_guard) = item?;
            let Some(key) = k.value().strip_prefix(&start) else {
                continue;
            };
            let vid = vid_guard.value();
            let vk = version_key(bucket, key, vid);
            if let Some(v_guard) = versions.get(vk.as_str())? {
                let rec: ObjectVersionRecord = serde_json::from_slice(v_guard.value())?;
                let vc = ver_counts.get(&rec.key).copied().unwrap_or(1);
                out.push(ObjectSummary {
                    bucket: rec.bucket,
                    key: rec.key,
                    latest_version_id: rec.version_id,
                    version_count: vc,
                    span_count: rec.span_count,
                    byte_len: rec.byte_len,
                    content_type: rec.content_type,
                    content_hash: rec.content_hash,
                    index_status: rec.index_status,
                    metadata: rec.metadata,
                    created_at_ms: rec.created_at_ms,
                    ingested_epoch: rec.ingested_epoch,
                });
            }
        }
        out.sort_by(|a, b| a.key.cmp(&b.key));
        Ok(out)
    }

    pub fn get_manifest(&self, manifest_hash_hex: &str) -> Result<ObjectManifest> {
        let hash = decode_hex_hash(manifest_hash_hex)?;
        let txn = self.db.begin_read()?;
        let table = txn.open_table(MANIFESTS)?;
        let guard = table
            .get(hash.as_slice())?
            .ok_or_else(|| RuminexError::CorruptData(format!("missing manifest {manifest_hash_hex}")))?;
        Ok(serde_json::from_slice(guard.value())?)
    }

    pub fn commit_indexed_spans(
        &self,
        bucket: &str,
        key: &str,
        version_id: &str,
        spans: &[SpanRecord],
        superseded_version_id: Option<&str>,
        superseded_epoch: u64,
    ) -> Result<()> {
        let vk = version_key(bucket, key, version_id);
        let span_ids: Vec<String> = spans.iter().map(|s| s.span_id.clone()).collect();
        let span_ids_bytes = serde_json::to_vec(&span_ids)?;

        let write_txn = self.db.begin_write()?;
        {
            let mut spans_table = write_txn.open_table(SPANS)?;
            for span in spans {
                let sk = span_key(bucket, &span.span_id);
                let bytes = serde_json::to_vec(span)?;
                spans_table.insert(sk.as_str(), bytes.as_slice())?;
            }

            let mut ver_spans = write_txn.open_table(VERSION_SPANS)?;
            ver_spans.insert(vk.as_str(), span_ids_bytes.as_slice())?;

            if let Some(prev_vid) = superseded_version_id {
                let prev_vk = version_key(bucket, key, prev_vid);
                let prev_ids: Option<Vec<String>> = ver_spans
                    .get(prev_vk.as_str())?
                    .map(|v| serde_json::from_slice(v.value()))
                    .transpose()?;
                if let Some(ids) = prev_ids {
                    for prev_sid in ids {
                        let sk = span_key(bucket, &prev_sid);
                        let prev_bytes = spans_table.get(sk.as_str())?.map(|v| v.value().to_vec());
                        if let Some(bytes) = prev_bytes {
                            let mut s: SpanRecord = serde_json::from_slice(&bytes)?;
                            if s.superseded_epoch.is_none() {
                                s.superseded_epoch = Some(superseded_epoch);
                                let updated = serde_json::to_vec(&s)?;
                                spans_table.insert(sk.as_str(), updated.as_slice())?;
                            }
                        }
                    }
                }
            }

            let mut versions = write_txn.open_table(OBJECT_VERSIONS)?;
            let existing = versions
                .get(vk.as_str())?
                .ok_or_else(|| RuminexError::NotFound(format!("version {bucket}/{key}@{version_id}")))?
                .value()
                .to_vec();
            let mut rec: ObjectVersionRecord = serde_json::from_slice(&existing)?;
            rec.index_status = IndexStatus::Indexed;
            rec.index_error = None;
            rec.span_count = spans.len();
            let updated = serde_json::to_vec(&rec)?;
            versions.insert(vk.as_str(), updated.as_slice())?;

            let mut pending = write_txn.open_table(PENDING_INDEX)?;
            pending.remove(vk.as_str())?;
        }
        write_txn.commit()?;
        Ok(())
    }

    pub fn update_span_vector_slots(&self, bucket: &str, updates: &[(String, u64)]) -> Result<()> {
        if updates.is_empty() {
            return Ok(());
        }
        let write_txn = self.db.begin_write()?;
        {
            let mut spans_table = write_txn.open_table(SPANS)?;
            for (span_id, slot) in updates {
                let sk = span_key(bucket, span_id);
                let existing = spans_table.get(sk.as_str())?.map(|v| v.value().to_vec());
                if let Some(bytes) = existing {
                    let mut sp: SpanRecord = serde_json::from_slice(&bytes)?;
                    sp.vector_slot = Some(*slot);
                    let encoded = serde_json::to_vec(&sp)?;
                    spans_table.insert(sk.as_str(), encoded.as_slice())?;
                }
            }
        }
        write_txn.commit()?;
        Ok(())
    }

    pub fn mark_index_status(
        &self,
        bucket: &str,
        key: &str,
        version_id: &str,
        status: IndexStatus,
        error: Option<String>,
    ) -> Result<()> {
        let vk = version_key(bucket, key, version_id);
        let write_txn = self.db.begin_write()?;
        {
            let mut versions = write_txn.open_table(OBJECT_VERSIONS)?;
            let existing = versions
                .get(vk.as_str())?
                .ok_or_else(|| RuminexError::NotFound(format!("version {bucket}/{key}@{version_id}")))?
                .value()
                .to_vec();
            let mut rec: ObjectVersionRecord = serde_json::from_slice(&existing)?;
            rec.index_status = status;
            rec.index_error = error;
            let updated = serde_json::to_vec(&rec)?;
            versions.insert(vk.as_str(), updated.as_slice())?;

            if status != IndexStatus::Pending {
                let mut pending = write_txn.open_table(PENDING_INDEX)?;
                pending.remove(vk.as_str())?;
            }
        }
        write_txn.commit()?;
        Ok(())
    }

    pub fn list_pending_versions(
        &self,
        bucket_filter: Option<&str>,
    ) -> Result<Vec<(String, String, String)>> {
        let txn = self.db.begin_read()?;
        let pending = txn.open_table(PENDING_INDEX)?;
        let mut out = Vec::new();
        for item in pending.iter()? {
            let (k, _) = item?;
            let parts: Vec<&str> = k.value().split('\0').collect();
            if parts.len() == 3 {
                if let Some(b) = bucket_filter {
                    if parts[0] != b {
                        continue;
                    }
                }
                out.push((parts[0].to_string(), parts[1].to_string(), parts[2].to_string()));
            }
        }
        Ok(out)
    }

    pub fn get_version_spans(
        &self,
        bucket: &str,
        key: &str,
        version_id: &str,
    ) -> Result<Vec<SpanRecord>> {
        let txn = self.db.begin_read()?;
        let ver_spans = txn.open_table(VERSION_SPANS)?;
        let spans_table = txn.open_table(SPANS)?;

        let vk = version_key(bucket, key, version_id);
        let Some(ids_guard) = ver_spans.get(vk.as_str())? else {
            let versions = txn.open_table(OBJECT_VERSIONS)?;
            if versions.get(vk.as_str())?.is_none() {
                return Err(RuminexError::NotFound(format!(
                    "version {bucket}/{key}@{version_id}"
                )));
            }
            return Ok(Vec::new());
        };

        let ids: Vec<String> = serde_json::from_slice(ids_guard.value())?;
        let mut out = Vec::with_capacity(ids.len());
        for sid in ids {
            let sk = span_key(bucket, &sid);
            if let Some(s_guard) = spans_table.get(sk.as_str())? {
                out.push(serde_json::from_slice(s_guard.value())?);
            }
        }
        Ok(out)
    }

    pub fn get_span(&self, bucket: &str, span_id: &str) -> Result<Option<SpanRecord>> {
        let txn = self.db.begin_read()?;
        let spans_table = txn.open_table(SPANS)?;
        let sk = span_key(bucket, span_id);
        match spans_table.get(sk.as_str())? {
            Some(v) => Ok(Some(serde_json::from_slice(v.value())?)),
            None => Ok(None),
        }
    }

    pub fn get_spans_by_ids(&self, bucket: &str, span_ids: &[String]) -> Result<Vec<SpanRecord>> {
        let txn = self.db.begin_read()?;
        let spans_table = txn.open_table(SPANS)?;
        let mut out = Vec::with_capacity(span_ids.len());
        for sid in span_ids {
            let sk = span_key(bucket, sid);
            if let Some(v) = spans_table.get(sk.as_str())? {
                out.push(serde_json::from_slice(v.value())?);
            }
        }
        Ok(out)
    }

    /// Lists all spans scoped strictly to `bucket` (hard tenant isolation via NUL-delimited range).
    pub fn list_bucket_spans(&self, bucket: &str) -> Result<Vec<SpanRecord>> {
        let txn = self.db.begin_read()?;
        let spans_table = txn.open_table(SPANS)?;
        let start = format!("{bucket}\0");
        let end = format!("{bucket}\x01");
        let mut out = Vec::new();
        for item in spans_table.range(start.as_str()..end.as_str())? {
            let (_, val) = item?;
            out.push(serde_json::from_slice(val.value())?);
        }
        Ok(out)
    }

    pub fn list_latest_version_ids(&self, bucket: &str) -> Result<HashSet<String>> {
        let txn = self.db.begin_read()?;
        let latest = txn.open_table(OBJECTS_LATEST)?;
        let start = format!("{bucket}\0");
        let end = format!("{bucket}\x01");
        let mut set = HashSet::new();
        for item in latest.range(start.as_str()..end.as_str())? {
            let (_, val) = item?;
            set.insert(val.value().to_string());
        }
        Ok(set)
    }

    // -----------------------------------------------------------------------
    // Tier 1 Memories & Graph Lineage
    // -----------------------------------------------------------------------

    pub fn insert_tier1_memory(&self, mem: &Tier1Memory, edges: &[GraphEdge]) -> Result<()> {
        let mk = bucket_item_key(&mem.bucket, &mem.memory_id);
        let mem_bytes = serde_json::to_vec(mem)?;
        let write_txn = self.db.begin_write()?;
        {
            let mut buckets = write_txn.open_table(BUCKETS)?;
            if buckets.get(mem.bucket.as_str())?.is_none() {
                buckets.insert(mem.bucket.as_str(), Utc::now().timestamp_millis())?;
            }
            let mut t1 = write_txn.open_table(TIER1_MEMORIES)?;
            t1.insert(mk.as_str(), mem_bytes.as_slice())?;

            let mut edge_table = write_txn.open_table(GRAPH_EDGES)?;
            for edge in edges {
                let ek = bucket_item_key(&edge.bucket, &edge.edge_id);
                let eb = serde_json::to_vec(edge)?;
                edge_table.insert(ek.as_str(), eb.as_slice())?;
            }
        }
        write_txn.commit()?;
        Ok(())
    }

    pub fn get_tier1_memory(&self, bucket: &str, memory_id: &str) -> Result<Option<Tier1Memory>> {
        let txn = self.db.begin_read()?;
        let table = txn.open_table(TIER1_MEMORIES)?;
        let mk = bucket_item_key(bucket, memory_id);
        match table.get(mk.as_str())? {
            Some(v) => Ok(Some(serde_json::from_slice(v.value())?)),
            None => Ok(None),
        }
    }

    pub fn find_tier1_memory_any_bucket(&self, memory_id: &str) -> Result<Option<Tier1Memory>> {
        let txn = self.db.begin_read()?;
        let table = txn.open_table(TIER1_MEMORIES)?;
        let suffix = format!("\0{memory_id}");
        for item in table.iter()? {
            let (k, v) = item?;
            if k.value().ends_with(&suffix) {
                return Ok(Some(serde_json::from_slice(v.value())?));
            }
        }
        Ok(None)
    }

    pub fn list_tier1_memories(&self, bucket: &str) -> Result<Vec<Tier1Memory>> {
        let txn = self.db.begin_read()?;
        let table = txn.open_table(TIER1_MEMORIES)?;
        let start = format!("{bucket}\0");
        let end = format!("{bucket}\x01");
        let mut out = Vec::new();
        for item in table.range(start.as_str()..end.as_str())? {
            let (_, v) = item?;
            out.push(serde_json::from_slice(v.value())?);
        }
        Ok(out)
    }

    pub fn retire_tier1_memory(
        &self,
        bucket: &str,
        memory_id: &str,
        epoch: u64,
    ) -> Result<Tier1Memory> {
        let mk = bucket_item_key(bucket, memory_id);
        let write_txn = self.db.begin_write()?;
        let updated: Tier1Memory;
        {
            let mut table = write_txn.open_table(TIER1_MEMORIES)?;
            let raw = table
                .get(mk.as_str())?
                .ok_or_else(|| {
                    RuminexError::NotFound(format!("tier1 memory {bucket}/{memory_id}"))
                })?
                .value()
                .to_vec();
            let mut mem: Tier1Memory = serde_json::from_slice(&raw)?;
            mem.retired = true;
            if mem.retired_epoch.is_none() {
                mem.retired_epoch = Some(epoch);
            }
            let encoded = serde_json::to_vec(&mem)?;
            table.insert(mk.as_str(), encoded.as_slice())?;
            updated = mem;
        }
        write_txn.commit()?;
        Ok(updated)
    }

    pub fn list_bucket_edges(&self, bucket: &str) -> Result<Vec<GraphEdge>> {
        let txn = self.db.begin_read()?;
        let table = txn.open_table(GRAPH_EDGES)?;
        let start = format!("{bucket}\0");
        let end = format!("{bucket}\x01");
        let mut out = Vec::new();
        for item in table.range(start.as_str()..end.as_str())? {
            let (_, v) = item?;
            out.push(serde_json::from_slice(v.value())?);
        }
        Ok(out)
    }

    // -----------------------------------------------------------------------
    // Telemetry & Consolidation Candidate Tracking
    // -----------------------------------------------------------------------

    pub fn record_tier1_recall_telemetry(
        &self,
        bucket: &str,
        hit_memory_ids: &[String],
        active_memory_ids: &[String],
        scanned: usize,
        pruned: usize,
        latency_ms: f64,
    ) -> Result<()> {
        let hit_set: HashSet<&str> = hit_memory_ids.iter().map(|s| s.as_str()).collect();
        let now_ms = Utc::now().timestamp_millis();

        let write_txn = self.db.begin_write()?;
        {
            let mut t1 = write_txn.open_table(TIER1_MEMORIES)?;
            for mid in active_memory_ids {
                let mk = bucket_item_key(bucket, mid);
                let existing = t1.get(mk.as_str())?.map(|v| v.value().to_vec());
                if let Some(raw) = existing {
                    let mut mem: Tier1Memory = serde_json::from_slice(&raw)?;
                    if hit_set.contains(mid.as_str()) {
                        mem.hit_count += 1;
                        mem.miss_streak = 0;
                        mem.last_hit_at_ms = Some(now_ms);
                    } else {
                        mem.miss_streak += 1;
                    }
                    mem.vitality = if mem.pinned && !mem.retired {
                        1.0
                    } else {
                        compute_vitality(mem.hit_count, mem.miss_streak, mem.stale, mem.retired)
                    };
                    let encoded = serde_json::to_vec(&mem)?;
                    t1.insert(mk.as_str(), encoded.as_slice())?;
                }
            }

            let mut tel_table = write_txn.open_table(BUCKET_TELEMETRY)?;
            let mut tel: BucketTelemetry = tel_table
                .get(bucket)?
                .map(|v| serde_json::from_slice(v.value()))
                .transpose()?
                .unwrap_or_else(|| BucketTelemetry {
                    bucket: bucket.to_string(),
                    ..Default::default()
                });
            tel.total_recalls += 1;
            tel.tier1_hits += 1;
            tel.total_scanned_candidates += scanned as u64;
            tel.total_pruned_candidates += pruned as u64;
            tel.tier1_latency_sum_ms += latency_ms;
            let encoded = serde_json::to_vec(&tel)?;
            tel_table.insert(bucket, encoded.as_slice())?;
        }
        write_txn.commit()?;
        Ok(())
    }

    pub fn record_tier2_recall_telemetry(
        &self,
        bucket: &str,
        epoch: u64,
        escalated: bool,
        query: &str,
        span_ids: &[String],
        missed_tier1_ids: &[String],
        scanned: usize,
        pruned: usize,
        latency_ms: f64,
    ) -> Result<()> {
        let now_ms = Utc::now().timestamp_millis();
        let write_txn = self.db.begin_write()?;
        {
            // Increment miss_streak on active Tier 1 memories when query escalated past them
            if !missed_tier1_ids.is_empty() {
                let mut t1 = write_txn.open_table(TIER1_MEMORIES)?;
                for mid in missed_tier1_ids {
                    let mk = bucket_item_key(bucket, mid);
                    let existing = t1.get(mk.as_str())?.map(|v| v.value().to_vec());
                    if let Some(raw) = existing {
                        let mut mem: Tier1Memory = serde_json::from_slice(&raw)?;
                        mem.miss_streak += 1;
                        mem.vitality =
                            compute_vitality(mem.hit_count, mem.miss_streak, mem.stale, mem.retired);
                        let encoded = serde_json::to_vec(&mem)?;
                        t1.insert(mk.as_str(), encoded.as_slice())?;
                    }
                }
            }

            // Update per-span hit counters & co-occurrence pairs
            let mut stats_table = write_txn.open_table(SPAN_HIT_STATS)?;
            for (i, sid) in span_ids.iter().enumerate() {
                let sk = bucket_item_key(bucket, sid);
                let mut stat: SpanHitStat = stats_table
                    .get(sk.as_str())?
                    .map(|v| serde_json::from_slice(v.value()))
                    .transpose()?
                    .unwrap_or_else(|| SpanHitStat {
                        bucket: bucket.to_string(),
                        span_id: sid.clone(),
                        ..Default::default()
                    });
                stat.hit_count += 1;
                stat.last_hit_ms = now_ms;
                if !query.trim().is_empty() && !stat.recent_queries.iter().any(|q| q == query) {
                    stat.recent_queries.push(query.to_string());
                    if stat.recent_queries.len() > 16 {
                        stat.recent_queries.remove(0);
                    }
                }
                for (j, other_sid) in span_ids.iter().enumerate() {
                    if i != j {
                        *stat.co_hits.entry(other_sid.clone()).or_insert(0) += 1;
                    }
                }
                let encoded = serde_json::to_vec(&stat)?;
                stats_table.insert(sk.as_str(), encoded.as_slice())?;
            }

            // Record CO_OCCURS_IN_QUERY edges for top co-returned span pairs
            if span_ids.len() >= 2 {
                let mut edges = write_txn.open_table(GRAPH_EDGES)?;
                let cap = span_ids.len().min(4);
                for i in 0..cap {
                    for j in (i + 1)..cap {
                        let (a, b) = if span_ids[i] <= span_ids[j] {
                            (&span_ids[i], &span_ids[j])
                        } else {
                            (&span_ids[j], &span_ids[i])
                        };
                        let edge_id = format!(
                            "ed_co_{}",
                            &blake3::hash(format!("{bucket}\0{a}\0{b}").as_bytes()).to_hex()[..20]
                        );
                        let ek = bucket_item_key(bucket, &edge_id);
                        let mut edge: GraphEdge = edges
                            .get(ek.as_str())?
                            .map(|v| serde_json::from_slice(v.value()))
                            .transpose()?
                            .unwrap_or_else(|| GraphEdge {
                                edge_id: edge_id.clone(),
                                bucket: bucket.to_string(),
                                kind: EdgeKind::CoOccursInQuery,
                                from_id: a.clone(),
                                to_id: b.clone(),
                                weight: 0.0,
                                epoch,
                                created_at_ms: now_ms,
                                metadata: crate::types::Metadata::new(),
                            });
                        edge.weight += 1.0;
                        edge.epoch = epoch;
                        let eb = serde_json::to_vec(&edge)?;
                        edges.insert(ek.as_str(), eb.as_slice())?;
                    }
                }
            }

            // Update bucket telemetry
            let mut tel_table = write_txn.open_table(BUCKET_TELEMETRY)?;
            let mut tel: BucketTelemetry = tel_table
                .get(bucket)?
                .map(|v| serde_json::from_slice(v.value()))
                .transpose()?
                .unwrap_or_else(|| BucketTelemetry {
                    bucket: bucket.to_string(),
                    ..Default::default()
                });
            tel.total_recalls += 1;
            tel.tier2_hits += 1;
            if escalated {
                tel.escalations += 1;
            }
            tel.total_scanned_candidates += scanned as u64;
            tel.total_pruned_candidates += pruned as u64;
            tel.tier2_latency_sum_ms += latency_ms;
            let encoded = serde_json::to_vec(&tel)?;
            tel_table.insert(bucket, encoded.as_slice())?;
        }
        write_txn.commit()?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_blended_recall_telemetry(
        &self,
        bucket: &str,
        epoch: u64,
        query: &str,
        hit_memory_ids: &[String],
        active_memory_ids: &[String],
        span_ids: &[String],
        scanned: usize,
        pruned: usize,
        latency_ms: f64,
    ) -> Result<()> {
        let hit_set: HashSet<&str> = hit_memory_ids.iter().map(|s| s.as_str()).collect();
        let now_ms = Utc::now().timestamp_millis();

        let write_txn = self.db.begin_write()?;
        {
            if !active_memory_ids.is_empty() {
                let mut t1 = write_txn.open_table(TIER1_MEMORIES)?;
                for mid in active_memory_ids {
                    let mk = bucket_item_key(bucket, mid);
                    let existing = t1.get(mk.as_str())?.map(|v| v.value().to_vec());
                    if let Some(raw) = existing {
                        let mut mem: Tier1Memory = serde_json::from_slice(&raw)?;
                        if hit_set.contains(mid.as_str()) {
                            mem.hit_count += 1;
                            mem.miss_streak = 0;
                            mem.last_hit_at_ms = Some(now_ms);
                        } else {
                            mem.miss_streak += 1;
                        }
                        mem.vitality =
                            compute_vitality(mem.hit_count, mem.miss_streak, mem.stale, mem.retired);
                        let encoded = serde_json::to_vec(&mem)?;
                        t1.insert(mk.as_str(), encoded.as_slice())?;
                    }
                }
            }

            if !span_ids.is_empty() {
                let mut stats_table = write_txn.open_table(SPAN_HIT_STATS)?;
                for (i, sid) in span_ids.iter().enumerate() {
                    let sk = bucket_item_key(bucket, sid);
                    let mut stat: SpanHitStat = stats_table
                        .get(sk.as_str())?
                        .map(|v| serde_json::from_slice(v.value()))
                        .transpose()?
                        .unwrap_or_else(|| SpanHitStat {
                            bucket: bucket.to_string(),
                            span_id: sid.clone(),
                            ..Default::default()
                        });
                    stat.hit_count += 1;
                    stat.last_hit_ms = now_ms;
                    if !query.trim().is_empty() && !stat.recent_queries.iter().any(|q| q == query) {
                        stat.recent_queries.push(query.to_string());
                        if stat.recent_queries.len() > 16 {
                            stat.recent_queries.remove(0);
                        }
                    }
                    for (j, other_sid) in span_ids.iter().enumerate() {
                        if i != j {
                            *stat.co_hits.entry(other_sid.clone()).or_insert(0) += 1;
                        }
                    }
                    let encoded = serde_json::to_vec(&stat)?;
                    stats_table.insert(sk.as_str(), encoded.as_slice())?;
                }

                if span_ids.len() >= 2 {
                    let mut edges = write_txn.open_table(GRAPH_EDGES)?;
                    let cap = span_ids.len().min(4);
                    for i in 0..cap {
                        for j in (i + 1)..cap {
                            let (a, b) = if span_ids[i] <= span_ids[j] {
                                (&span_ids[i], &span_ids[j])
                            } else {
                                (&span_ids[j], &span_ids[i])
                            };
                            let edge_id = format!(
                                "ed_co_{}",
                                &blake3::hash(format!("{bucket}\0{a}\0{b}").as_bytes()).to_hex()[..20]
                            );
                            let ek = bucket_item_key(bucket, &edge_id);
                            let mut edge: GraphEdge = edges
                                .get(ek.as_str())?
                                .map(|v| serde_json::from_slice(v.value()))
                                .transpose()?
                                .unwrap_or_else(|| GraphEdge {
                                    edge_id: edge_id.clone(),
                                    bucket: bucket.to_string(),
                                    kind: EdgeKind::CoOccursInQuery,
                                    from_id: a.clone(),
                                    to_id: b.clone(),
                                    weight: 0.0,
                                    epoch,
                                    created_at_ms: now_ms,
                                    metadata: crate::types::Metadata::new(),
                                });
                            edge.weight += 1.0;
                            edge.epoch = epoch;
                            let eb = serde_json::to_vec(&edge)?;
                            edges.insert(ek.as_str(), eb.as_slice())?;
                        }
                    }
                }
            }

            let mut tel_table = write_txn.open_table(BUCKET_TELEMETRY)?;
            let mut tel: BucketTelemetry = tel_table
                .get(bucket)?
                .map(|v| serde_json::from_slice(v.value()))
                .transpose()?
                .unwrap_or_else(|| BucketTelemetry {
                    bucket: bucket.to_string(),
                    ..Default::default()
                });
            tel.total_recalls += 1;
            if !hit_memory_ids.is_empty() {
                tel.tier1_hits += 1;
                tel.tier1_latency_sum_ms += latency_ms;
            }
            if !span_ids.is_empty() {
                tel.tier2_hits += 1;
                tel.tier2_latency_sum_ms += latency_ms;
            }
            tel.total_scanned_candidates += scanned as u64;
            tel.total_pruned_candidates += pruned as u64;
            let encoded = serde_json::to_vec(&tel)?;
            tel_table.insert(bucket, encoded.as_slice())?;
        }
        write_txn.commit()?;
        Ok(())
    }

    pub fn list_span_hit_stats(&self, bucket: &str) -> Result<Vec<SpanHitStat>> {
        let txn = self.db.begin_read()?;
        let table = txn.open_table(SPAN_HIT_STATS)?;
        let start = format!("{bucket}\0");
        let end = format!("{bucket}\x01");
        let mut out: Vec<SpanHitStat> = Vec::new();
        for item in table.range(start.as_str()..end.as_str())? {
            let (_, v) = item?;
            out.push(serde_json::from_slice(v.value())?);
        }
        out.sort_by(|a, b| b.hit_count.cmp(&a.hit_count).then_with(|| a.span_id.cmp(&b.span_id)));
        Ok(out)
    }

    pub fn get_bucket_telemetry(&self, bucket: &str) -> Result<BucketTelemetry> {
        let txn = self.db.begin_read()?;
        let table = txn.open_table(BUCKET_TELEMETRY)?;
        match table.get(bucket)? {
            Some(v) => Ok(serde_json::from_slice(v.value())?),
            None => Ok(BucketTelemetry {
                bucket: bucket.to_string(),
                ..Default::default()
            }),
        }
    }

    // -----------------------------------------------------------------------
    // Schema-on-Read Registry & Cache
    // -----------------------------------------------------------------------

    pub fn put_schema(&self, schema: &SchemaDefinition) -> Result<()> {
        let sk = schema_key(&schema.bucket, &schema.name, &schema.version);
        let bytes = serde_json::to_vec(schema)?;
        let write_txn = self.db.begin_write()?;
        {
            let mut buckets = write_txn.open_table(BUCKETS)?;
            if buckets.get(schema.bucket.as_str())?.is_none() {
                buckets.insert(schema.bucket.as_str(), Utc::now().timestamp_millis())?;
            }
            let mut table = write_txn.open_table(SCHEMAS)?;
            table.insert(sk.as_str(), bytes.as_slice())?;
        }
        write_txn.commit()?;
        Ok(())
    }

    pub fn get_schema(
        &self,
        bucket: &str,
        name: &str,
        version: &str,
    ) -> Result<SchemaDefinition> {
        let txn = self.db.begin_read()?;
        let table = txn.open_table(SCHEMAS)?;
        let sk = schema_key(bucket, name, version);
        let guard = table.get(sk.as_str())?.ok_or_else(|| {
            RuminexError::NotFound(format!("schema {bucket}/{name}@{version}"))
        })?;
        Ok(serde_json::from_slice(guard.value())?)
    }

    pub fn list_bucket_schemas(&self, bucket: &str) -> Result<Vec<SchemaDefinition>> {
        let txn = self.db.begin_read()?;
        let table = txn.open_table(SCHEMAS)?;
        let start = format!("{bucket}\0");
        let end = format!("{bucket}\x01");
        let mut out: Vec<SchemaDefinition> = Vec::new();
        for item in table.range(start.as_str()..end.as_str())? {
            let (_, v) = item?;
            out.push(serde_json::from_slice(v.value())?);
        }
        out.sort_by(|a, b| a.name.cmp(&b.name).then_with(|| a.version.cmp(&b.version)));
        Ok(out)
    }

    pub fn get_cached_projection(
        &self,
        bucket: &str,
        version_hash: &str,
        schema_hash: &str,
    ) -> Result<Option<CachedProjection>> {
        let txn = self.db.begin_read()?;
        let table = txn.open_table(SCHEMA_CACHE)?;
        let ck = schema_cache_key(bucket, version_hash, schema_hash);
        match table.get(ck.as_str())? {
            Some(v) => Ok(Some(serde_json::from_slice(v.value())?)),
            None => Ok(None),
        }
    }

    pub fn put_cached_projection(&self, cached: &CachedProjection) -> Result<()> {
        let ck = schema_cache_key(&cached.bucket, &cached.version_hash, &cached.schema_hash);
        let bytes = serde_json::to_vec(cached)?;
        let write_txn = self.db.begin_write()?;
        {
            let mut table = write_txn.open_table(SCHEMA_CACHE)?;
            table.insert(ck.as_str(), bytes.as_slice())?;
        }
        write_txn.commit()?;
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Rumination Epoch Commits & Routing Clusters
    // -----------------------------------------------------------------------

    pub fn commit_rumination_epoch(
        &self,
        epoch_record: &EpochRecord,
        new_memories: &[Tier1Memory],
        updated_memories: &[Tier1Memory],
        new_edges: &[GraphEdge],
        routing_clusters: &[RoutingCluster],
    ) -> Result<()> {
        let epoch_bytes = serde_json::to_vec(epoch_record)?;
        let write_txn = self.db.begin_write()?;
        {
            let mut meta = write_txn.open_table(STORE_META)?;
            meta.insert("current_epoch", epoch_record.epoch.to_le_bytes().as_slice())?;

            let mut epochs = write_txn.open_table(EPOCHS)?;
            epochs.insert(epoch_record.epoch, epoch_bytes.as_slice())?;

            let mut t1 = write_txn.open_table(TIER1_MEMORIES)?;
            for mem in new_memories.iter().chain(updated_memories.iter()) {
                let mk = bucket_item_key(&mem.bucket, &mem.memory_id);
                let bytes = serde_json::to_vec(mem)?;
                t1.insert(mk.as_str(), bytes.as_slice())?;
            }

            let mut edges = write_txn.open_table(GRAPH_EDGES)?;
            for edge in new_edges {
                let ek = bucket_item_key(&edge.bucket, &edge.edge_id);
                let bytes = serde_json::to_vec(edge)?;
                edges.insert(ek.as_str(), bytes.as_slice())?;
            }

            let mut clusters = write_txn.open_table(ROUTING_CLUSTERS)?;
            for cl in routing_clusters {
                let ck = routing_cluster_key(&cl.bucket, cl.epoch, &cl.cluster_id);
                let bytes = serde_json::to_vec(cl)?;
                clusters.insert(ck.as_str(), bytes.as_slice())?;
            }
        }
        write_txn.commit()?;
        Ok(())
    }

    pub fn list_epochs(&self) -> Result<Vec<EpochRecord>> {
        let txn = self.db.begin_read()?;
        let table = txn.open_table(EPOCHS)?;
        let mut out = Vec::new();
        for item in table.iter()? {
            let (_, v) = item?;
            out.push(serde_json::from_slice(v.value())?);
        }
        Ok(out)
    }

    /// Returns the routing clusters effective at `epoch` (most recent epoch `<= epoch` that wrote clusters).
    pub fn get_routing_clusters_at_epoch(
        &self,
        bucket: &str,
        epoch: u64,
    ) -> Result<Vec<RoutingCluster>> {
        let txn = self.db.begin_read()?;
        let table = txn.open_table(ROUTING_CLUSTERS)?;
        let start = format!("{bucket}\0");
        let end = format!("{bucket}\x01");
        let mut latest_epoch: Option<u64> = None;
        let mut all: Vec<RoutingCluster> = Vec::new();
        for item in table.range(start.as_str()..end.as_str())? {
            let (_, v) = item?;
            let cl: RoutingCluster = serde_json::from_slice(v.value())?;
            if cl.epoch <= epoch {
                if latest_epoch.map_or(true, |le| cl.epoch > le) {
                    latest_epoch = Some(cl.epoch);
                }
                all.push(cl);
            }
        }
        let Some(target_ep) = latest_epoch else {
            return Ok(Vec::new());
        };
        Ok(all.into_iter().filter(|c| c.epoch == target_ep).collect())
    }

    // -----------------------------------------------------------------------
    // Replay Query Traces
    // -----------------------------------------------------------------------

    pub fn append_query_trace(&self, trace: &QueryTrace) -> Result<()> {
        let tk = bucket_item_key(&trace.bucket, &trace.trace_id);
        let bytes = serde_json::to_vec(trace)?;
        let write_txn = self.db.begin_write()?;
        {
            let mut table = write_txn.open_table(REPLAY_LOGS)?;
            table.insert(tk.as_str(), bytes.as_slice())?;
        }
        write_txn.commit()?;
        Ok(())
    }

    pub fn list_query_traces(
        &self,
        bucket: &str,
        max_epoch: Option<u64>,
    ) -> Result<Vec<QueryTrace>> {
        let txn = self.db.begin_read()?;
        let table = txn.open_table(REPLAY_LOGS)?;
        let start = format!("{bucket}\0");
        let end = format!("{bucket}\x01");
        let mut out = Vec::new();
        for item in table.range(start.as_str()..end.as_str())? {
            let (_, v) = item?;
            let tr: QueryTrace = serde_json::from_slice(v.value())?;
            if max_epoch.map_or(true, |me| tr.epoch <= me) {
                out.push(tr);
            }
        }
        out.sort_by_key(|t| t.timestamp_ms);
        Ok(out)
    }

    // -----------------------------------------------------------------------
    // Counts & Verification
    // -----------------------------------------------------------------------

    pub fn counts(&self) -> Result<CatalogCounts> {
        let txn = self.db.begin_read()?;
        let t1 = txn.open_table(TIER1_MEMORIES)?;
        let mut tier1_active_count = 0usize;
        let mut tier1_stale_count = 0usize;
        let mut tier1_retired_count = 0usize;
        let mut tier1_bytes = 0u64;
        for item in t1.iter()? {
            let (_, v) = item?;
            tier1_bytes += v.value().len() as u64;
            let mem: Tier1Memory = serde_json::from_slice(v.value())?;
            if mem.retired {
                tier1_retired_count += 1;
            } else {
                tier1_active_count += 1;
                if mem.stale {
                    tier1_stale_count += 1;
                }
            }
        }

        let versions = txn.open_table(OBJECT_VERSIONS)?;
        let mut tier2_bytes = 0u64;
        for item in versions.iter()? {
            let (_, v) = item?;
            let rec: ObjectVersionRecord = serde_json::from_slice(v.value())?;
            tier2_bytes += rec.byte_len;
        }

        let tel_table = txn.open_table(BUCKET_TELEMETRY)?;
        let mut total_recalls = 0u64;
        let mut tier1_hits = 0u64;
        let mut tier2_hits = 0u64;
        let mut escalations = 0u64;
        let mut total_pruned_candidates = 0u64;
        let mut total_scanned_candidates = 0u64;
        let mut t1_lat_sum = 0.0f64;
        let mut t2_lat_sum = 0.0f64;
        for item in tel_table.iter()? {
            let (_, v) = item?;
            let t: BucketTelemetry = serde_json::from_slice(v.value())?;
            total_recalls += t.total_recalls;
            tier1_hits += t.tier1_hits;
            tier2_hits += t.tier2_hits;
            escalations += t.escalations;
            total_pruned_candidates += t.total_pruned_candidates;
            total_scanned_candidates += t.total_scanned_candidates;
            t1_lat_sum += t.tier1_latency_sum_ms;
            t2_lat_sum += t.tier2_latency_sum_ms;
        }

        let tier1_avg_latency_ms = if tier1_hits > 0 {
            t1_lat_sum / tier1_hits as f64
        } else {
            0.0
        };
        let tier2_avg_latency_ms = if tier2_hits > 0 {
            t2_lat_sum / tier2_hits as f64
        } else {
            0.0
        };

        Ok(CatalogCounts {
            bucket_count: txn.open_table(BUCKETS)?.len()? as usize,
            object_count: txn.open_table(OBJECTS_LATEST)?.len()? as usize,
            version_count: versions.len()? as usize,
            span_count: txn.open_table(SPANS)?.len()? as usize,
            tier1_active_count,
            tier1_stale_count,
            tier1_retired_count,
            pending_index_count: txn.open_table(PENDING_INDEX)?.len()? as usize,
            candidate_queue_depth: txn.open_table(SPAN_HIT_STATS)?.len()? as usize,
            unique_chunk_count: txn.open_table(CHUNKS)?.len()? as usize,
            total_recalls,
            tier1_hits,
            tier2_hits,
            escalations,
            total_pruned_candidates,
            total_scanned_candidates,
            tier1_bytes,
            tier2_bytes,
            tier1_avg_latency_ms,
            tier2_avg_latency_ms,
        })
    }

    pub fn verify_manifests_and_refs(
        &self,
        verified_cas_chunks: &HashMap<[u8; 32], ChunkLocation>,
    ) -> Result<(usize, usize, Vec<String>)> {
        let txn = self.db.begin_read()?;
        let manifests = txn.open_table(MANIFESTS)?;
        let chunks = txn.open_table(CHUNKS)?;
        let versions = txn.open_table(OBJECT_VERSIONS)?;

        let mut manifests_verified = 0usize;
        let mut versions_checked = 0usize;
        let mut errors = Vec::new();

        for item in chunks.iter()? {
            let (k, v) = item?;
            if k.value().len() != 32 {
                errors.push("corrupt chunk key length in catalog".to_string());
                continue;
            }
            let mut hash = [0u8; 32];
            hash.copy_from_slice(k.value());
            let loc = decode_chunk_loc(v.value())?;
            match verified_cas_chunks.get(&hash) {
                Some(&cas_loc) if cas_loc == loc => {}
                Some(&cas_loc) => errors.push(format!(
                    "chunk {} location mismatch: catalog={:?}, cas={:?}",
                    hex_encode(&hash),
                    loc,
                    cas_loc
                )),
                None => errors.push(format!(
                    "chunk {} missing or corrupt in pack segments (expected {:?})",
                    hex_encode(&hash),
                    loc
                )),
            }
        }

        for item in manifests.iter()? {
            let (k, v) = item?;
            let actual = blake3::hash(v.value());
            if actual.as_bytes() != k.value() {
                errors.push(format!(
                    "manifest hash mismatch for key {}",
                    hex_encode(k.value())
                ));
                continue;
            }
            match serde_json::from_slice::<ObjectManifest>(v.value()) {
                Ok(m) => {
                    for ch in &m.chunks {
                        match decode_hex_hash(&ch.hash) {
                            Ok(ch_hash) => {
                                if chunks.get(ch_hash.as_slice())?.is_none() {
                                    errors.push(format!(
                                        "manifest {}/{}@{} references missing chunk {}",
                                        m.bucket, m.key, m.version_id, ch.hash
                                    ));
                                } else if !verified_cas_chunks.contains_key(&ch_hash) {
                                    errors.push(format!(
                                        "manifest {}/{}@{} references unverified/corrupt chunk {}",
                                        m.bucket, m.key, m.version_id, ch.hash
                                    ));
                                }
                            }
                            Err(e) => errors.push(format!("invalid chunk hash in manifest: {e}")),
                        }
                    }
                    manifests_verified += 1;
                }
                Err(e) => errors.push(format!("corrupt manifest json: {e}")),
            }
        }

        for item in versions.iter()? {
            let (_, v) = item?;
            versions_checked += 1;
            match serde_json::from_slice::<ObjectVersionRecord>(v.value()) {
                Ok(rec) => match decode_hex_hash(&rec.manifest_hash) {
                    Ok(mh) => {
                        if manifests.get(mh.as_slice())?.is_none() {
                            errors.push(format!(
                                "version {}/{}@{} references missing manifest {}",
                                rec.bucket, rec.key, rec.version_id, rec.manifest_hash
                            ));
                        }
                    }
                    Err(e) => errors.push(format!("invalid manifest hash on version: {e}")),
                },
                Err(e) => errors.push(format!("corrupt object version json: {e}")),
            }
        }

        Ok((manifests_verified, versions_checked, errors))
    }

    // -----------------------------------------------------------------------
    // Distill Schedule, Run History, Extractor Config & Leaf Restore
    // -----------------------------------------------------------------------

    pub fn get_distill_schedule(&self) -> Result<DistillSchedule> {
        let list = self.list_distill_schedules()?;
        if let Some(first) = list.into_iter().next() {
            return Ok(first);
        }
        Ok(DistillSchedule::default())
    }

    pub fn set_distill_schedule(&self, schedule: DistillSchedule) -> Result<DistillSchedule> {
        self.upsert_distill_schedule(schedule)
    }

    pub fn list_distill_schedules(&self) -> Result<Vec<DistillSchedule>> {
        let now_ms = Utc::now().timestamp_millis();
        let txn = self.db.begin_read()?;
        let tbl = txn.open_table(DISTILL_SCHEDULES)?;
        let mut out: Vec<DistillSchedule> = Vec::new();
        for item in tbl.iter()? {
            let (_, v) = item?;
            if let Ok(mut s) = serde_json::from_slice::<DistillSchedule>(v.value()) {
                if s.next_run_ms.is_none() && s.enabled && s.cadence != "manual" {
                    s.next_run_ms = s.compute_next_run_ms(now_ms);
                }
                out.push(s);
            }
        }
        drop(tbl);
        // Check legacy single schedule if table is empty and not explicitly cleared
        if out.is_empty() {
            let meta = txn.open_table(STORE_META)?;
            let cleared = meta.get("schedules_initialized")?.is_some();
            if !cleared {
                let legacy = meta
                    .get("distill_schedule")?
                    .and_then(|v| serde_json::from_slice::<DistillSchedule>(v.value()).ok())
                    .unwrap_or_default();
                drop(meta);
                drop(txn);
                let saved = self.upsert_distill_schedule(legacy)?;
                return Ok(vec![saved]);
            }
        }
        out.sort_by(|a, b| a.schedule_id.cmp(&b.schedule_id));
        Ok(out)
    }

    pub fn get_distill_schedule_by_id(&self, schedule_id: &str) -> Result<DistillSchedule> {
        let txn = self.db.begin_read()?;
        let tbl = txn.open_table(DISTILL_SCHEDULES)?;
        let raw = tbl
            .get(schedule_id)?
            .ok_or_else(|| RuminexError::NotFound(format!("schedule '{schedule_id}'")))?;
        Ok(serde_json::from_slice(raw.value())?)
    }

    pub fn upsert_distill_schedule(&self, mut schedule: DistillSchedule) -> Result<DistillSchedule> {
        let now_ms = Utc::now().timestamp_millis();
        if schedule.schedule_id.trim().is_empty() {
            schedule.schedule_id = format!("sch_{}", &Uuid::now_v7().simple().to_string()[..12]);
        }
        if schedule.name.trim().is_empty() {
            schedule.name = format!("{} Distill", schedule.cadence);
        }
        schedule.next_run_ms = schedule.compute_next_run_ms(now_ms);
        let bytes = serde_json::to_vec(&schedule)?;
        let write_txn = self.db.begin_write()?;
        {
            let mut tbl = write_txn.open_table(DISTILL_SCHEDULES)?;
            tbl.insert(schedule.schedule_id.as_str(), bytes.as_slice())?;
            let mut meta = write_txn.open_table(STORE_META)?;
            meta.insert("schedules_initialized", b"1".as_slice())?;
        }
        write_txn.commit()?;
        Ok(schedule)
    }

    pub fn delete_distill_schedule(&self, schedule_id: &str) -> Result<bool> {
        let write_txn = self.db.begin_write()?;
        let removed = {
            let mut tbl = write_txn.open_table(DISTILL_SCHEDULES)?;
            let r = tbl.remove(schedule_id)?.is_some();
            let mut meta = write_txn.open_table(STORE_META)?;
            meta.insert("schedules_initialized", b"1".as_slice())?;
            r
        };
        write_txn.commit()?;
        if !removed {
            return Err(RuminexError::NotFound(format!("schedule '{schedule_id}'")));
        }
        Ok(true)
    }

    pub fn put_distill_run(&self, record: &DistillRunRecord) -> Result<()> {
        let key = format!("{:020}\0{}", record.started_at_ms, record.run_id);
        let bytes = serde_json::to_vec(record)?;
        let write_txn = self.db.begin_write()?;
        {
            let mut tbl = write_txn.open_table(DISTILL_RUNS)?;
            tbl.insert(key.as_str(), bytes.as_slice())?;
        }
        write_txn.commit()?;
        Ok(())
    }

    pub fn list_distill_runs(&self, limit: usize) -> Result<Vec<DistillRunRecord>> {
        let txn = self.db.begin_read()?;
        let tbl = txn.open_table(DISTILL_RUNS)?;
        let mut out: Vec<DistillRunRecord> = Vec::new();
        for item in tbl.iter()? {
            let (_, v) = item?;
            out.push(serde_json::from_slice(v.value())?);
        }
        out.sort_by(|a, b| {
            b.started_at_ms
                .cmp(&a.started_at_ms)
                .then_with(|| b.epoch.cmp(&a.epoch))
        });
        out.truncate(limit.max(1));
        Ok(out)
    }

    pub fn get_extractor_config(&self) -> Result<ExtractorConfig> {
        let txn = self.db.begin_read()?;
        let table = txn.open_table(STORE_META)?;
        if let Some(v) = table.get("extractor_config")? {
            if let Ok(cfg) = serde_json::from_slice::<ExtractorConfig>(v.value()) {
                return Ok(cfg);
            }
        }
        Ok(ExtractorConfig::default())
    }

    pub fn set_extractor_config(&self, cfg: &ExtractorConfig) -> Result<()> {
        let bytes = serde_json::to_vec(cfg)?;
        let write_txn = self.db.begin_write()?;
        {
            let mut meta = write_txn.open_table(STORE_META)?;
            meta.insert("extractor_config", bytes.as_slice())?;
        }
        write_txn.commit()?;
        Ok(())
    }

    pub fn restore_tier1_memory(&self, bucket: &str, memory_id: &str) -> Result<Tier1Memory> {
        let mk = bucket_item_key(bucket, memory_id);
        let write_txn = self.db.begin_write()?;
        let restored = {
            let mut t1 = write_txn.open_table(TIER1_MEMORIES)?;
            let raw = t1
                .get(mk.as_str())?
                .ok_or_else(|| {
                    RuminexError::NotFound(format!("derived memory {bucket}/{memory_id}"))
                })?
                .value()
                .to_vec();
            let mut mem: Tier1Memory = serde_json::from_slice(&raw)?;
            mem.retired = false;
            mem.retired_epoch = None;
            mem.miss_streak = 0;
            mem.vitality = compute_vitality(mem.hit_count, 0, mem.stale, false);
            let encoded = serde_json::to_vec(&mem)?;
            t1.insert(mk.as_str(), encoded.as_slice())?;
            mem
        };
        write_txn.commit()?;
        Ok(restored)
    }

    pub fn get_latest_version_record_opt(
        &self,
        bucket: &str,
        key: &str,
    ) -> Result<Option<ObjectVersionRecord>> {
        let read_txn = self.db.begin_read()?;
        let latest = read_txn.open_table(OBJECTS_LATEST)?;
        let bk = bucket_item_key(bucket, key);
        let Some(vid) = latest.get(bk.as_str())? else {
            return Ok(None);
        };
        let vid_str = vid.value().to_string();
        let versions = read_txn.open_table(OBJECT_VERSIONS)?;
        let vk = version_key(bucket, key, &vid_str);
        let Some(raw) = versions.get(vk.as_str())? else {
            return Ok(None);
        };
        let rec: ObjectVersionRecord = serde_json::from_slice(raw.value())?;
        Ok(Some(rec))
    }

    pub fn save_job(&self, job: &crate::types::JobRecord) -> Result<()> {
        let bytes = serde_json::to_vec(job)?;
        let write_txn = self.db.begin_write()?;
        {
            let mut tbl = write_txn.open_table(JOBS)?;
            tbl.insert(job.job_id.as_str(), bytes.as_slice())?;
        }
        write_txn.commit()?;
        Ok(())
    }

    pub fn get_job(&self, job_id: &str) -> Result<crate::types::JobRecord> {
        let read_txn = self.db.begin_read()?;
        let tbl = read_txn.open_table(JOBS)?;
        let raw = tbl
            .get(job_id)?
            .ok_or_else(|| RuminexError::NotFound(format!("job {job_id}")))?;
        Ok(serde_json::from_slice(raw.value())?)
    }

    pub fn list_jobs(
        &self,
        kind: Option<crate::types::JobKind>,
        limit: usize,
    ) -> Result<Vec<crate::types::JobRecord>> {
        let read_txn = self.db.begin_read()?;
        let tbl = read_txn.open_table(JOBS)?;
        let mut out = Vec::new();
        for entry in tbl.iter()? {
            let (_, val) = entry?;
            if let Ok(rec) = serde_json::from_slice::<crate::types::JobRecord>(val.value()) {
                if let Some(k) = kind {
                    if rec.kind != k {
                        continue;
                    }
                }
                out.push(rec);
            }
        }
        out.sort_by(|a, b| b.started_at_ms.cmp(&a.started_at_ms));
        out.truncate(limit.max(1));
        Ok(out)
    }

    // -----------------------------------------------------------------------
    // Persistent Data Sources Registry
    // -----------------------------------------------------------------------

    pub fn save_data_source(&self, src: &crate::types::DataSourceRecord) -> Result<()> {
        let bytes = serde_json::to_vec(src)?;
        let write_txn = self.db.begin_write()?;
        {
            let mut buckets = write_txn.open_table(BUCKETS)?;
            if buckets.get(src.bucket.as_str())?.is_none() {
                buckets.insert(src.bucket.as_str(), Utc::now().timestamp_millis())?;
            }
            let mut table = write_txn.open_table(DATA_SOURCES)?;
            table.insert(src.source_id.as_str(), bytes.as_slice())?;
        }
        write_txn.commit()?;
        Ok(())
    }

    pub fn get_data_source(&self, source_id: &str) -> Result<crate::types::DataSourceRecord> {
        let txn = self.db.begin_read()?;
        let table = txn.open_table(DATA_SOURCES)?;
        let raw = table
            .get(source_id)?
            .ok_or_else(|| RuminexError::NotFound(format!("data source {source_id}")))?;
        Ok(serde_json::from_slice(raw.value())?)
    }

    pub fn list_data_sources(
        &self,
        bucket: Option<&str>,
    ) -> Result<Vec<crate::types::DataSourceRecord>> {
        let txn = self.db.begin_read()?;
        let table = txn.open_table(DATA_SOURCES)?;
        let mut out = Vec::new();
        for item in table.iter()? {
            let (_, v) = item?;
            if let Ok(rec) = serde_json::from_slice::<crate::types::DataSourceRecord>(v.value()) {
                if let Some(b) = bucket {
                    if rec.bucket != b {
                        continue;
                    }
                }
                out.push(rec);
            }
        }
        out.sort_by(|a, b| b.created_at_ms.cmp(&a.created_at_ms));
        Ok(out)
    }

    pub fn delete_data_source(&self, source_id: &str) -> Result<bool> {
        let write_txn = self.db.begin_write()?;
        let removed = {
            let mut table = write_txn.open_table(DATA_SOURCES)?;
            let existed = table.remove(source_id)?.is_some();
            existed
        };
        write_txn.commit()?;
        Ok(removed)
    }

    /// Returns `(key, source_uri, span_count)` for every active latest object in `bucket`
    /// that was ingested under `source_id`.
    pub fn list_active_objects_for_source(
        &self,
        bucket: &str,
        source_id: &str,
    ) -> Result<Vec<(String, Option<String>, usize)>> {
        let txn = self.db.begin_read()?;
        let latest = txn.open_table(OBJECTS_LATEST)?;
        let versions = txn.open_table(OBJECT_VERSIONS)?;
        let start = format!("{bucket}\0");
        let end = format!("{bucket}\x01");
        let mut out = Vec::new();
        for item in latest.range(start.as_str()..end.as_str())? {
            let (k, vid) = item?;
            let key_str = k.value().strip_prefix(&start).unwrap_or("");
            let vkey = version_key(bucket, key_str, vid.value());
            if let Some(raw) = versions.get(vkey.as_str())? {
                if let Ok(rec) = serde_json::from_slice::<ObjectVersionRecord>(raw.value()) {
                    if rec.deleted_epoch.is_none()
                        && rec.source_id.as_deref() == Some(source_id)
                    {
                        out.push((rec.key, rec.source_uri, rec.span_count));
                    }
                }
            }
        }
        Ok(out)
    }
}

fn ensure_all_tables(write_txn: &redb::WriteTransaction) -> Result<()> {
    let _ = write_txn.open_table(BUCKETS)?;
    let _ = write_txn.open_table(CHUNKS)?;
    let _ = write_txn.open_table(MANIFESTS)?;
    let _ = write_txn.open_table(OBJECTS_LATEST)?;
    let _ = write_txn.open_table(OBJECT_VERSIONS)?;
    let _ = write_txn.open_table(SPANS)?;
    let _ = write_txn.open_table(VERSION_SPANS)?;
    let _ = write_txn.open_table(PENDING_INDEX)?;
    let _ = write_txn.open_table(TIER1_MEMORIES)?;
    let _ = write_txn.open_table(GRAPH_EDGES)?;
    let _ = write_txn.open_table(SPAN_HIT_STATS)?;
    let _ = write_txn.open_table(BUCKET_TELEMETRY)?;
    let _ = write_txn.open_table(EPOCHS)?;
    let _ = write_txn.open_table(ROUTING_CLUSTERS)?;
    let _ = write_txn.open_table(SCHEMAS)?;
    let _ = write_txn.open_table(SCHEMA_CACHE)?;
    let _ = write_txn.open_table(REPLAY_LOGS)?;
    let _ = write_txn.open_table(DISTILL_RUNS)?;
    let _ = write_txn.open_table(DISTILL_SCHEDULES)?;
    let _ = write_txn.open_table(JOBS)?;
    let _ = write_txn.open_table(DATA_SOURCES)?;
    Ok(())
}

fn propagate_stale_in_txn(
    write_txn: &redb::WriteTransaction,
    bucket: &str,
    key: &str,
    version_id: Option<&str>,
    epoch: u64,
    reason: &str,
) -> Result<usize> {
    let mut t1 = write_txn.open_table(TIER1_MEMORIES)?;
    let start = format!("{bucket}\0");
    let end = format!("{bucket}\x01");

    let mut to_update: Vec<(String, Tier1Memory)> = Vec::new();
    for item in t1.range(start.as_str()..end.as_str())? {
        let (k, v) = item?;
        let mut mem: Tier1Memory = serde_json::from_slice(v.value())?;
        let affected = mem.source_refs.iter().any(|sr| {
            sr.bucket == bucket
                && sr.key == key
                && version_id.map_or(true, |vid| sr.version_id == vid)
        });
        if affected && !mem.stale {
            mem.stale = true;
            mem.stale_epoch = Some(epoch);
            mem.stale_reason = Some(reason.to_string());
            mem.vitality = compute_vitality(mem.hit_count, mem.miss_streak, true, mem.retired);
            to_update.push((k.value().to_string(), mem));
        }
    }

    let count = to_update.len();
    for (k, mem) in to_update {
        let encoded = serde_json::to_vec(&mem)?;
        t1.insert(k.as_str(), encoded.as_slice())?;
    }
    Ok(count)
}

fn object_key(bucket: &str, key: &str) -> String {
    format!("{bucket}\0{key}")
}

fn version_key(bucket: &str, key: &str, version_id: &str) -> String {
    format!("{bucket}\0{key}\0{version_id}")
}

fn span_key(bucket: &str, span_id: &str) -> String {
    format!("{bucket}\0{span_id}")
}

fn bucket_item_key(bucket: &str, id: &str) -> String {
    format!("{bucket}\0{id}")
}

fn schema_key(bucket: &str, name: &str, version: &str) -> String {
    format!("{bucket}\0{name}\0{version}")
}

fn schema_cache_key(bucket: &str, version_hash: &str, schema_hash: &str) -> String {
    format!("{bucket}\0{version_hash}\0{schema_hash}")
}

fn routing_cluster_key(bucket: &str, epoch: u64, cluster_id: &str) -> String {
    format!("{bucket}\0{epoch:020}\0{cluster_id}")
}

fn encode_chunk_loc(loc: ChunkLocation) -> [u8; 16] {
    let mut buf = [0u8; 16];
    buf[0..4].copy_from_slice(&loc.segment_id.to_le_bytes());
    buf[4..12].copy_from_slice(&loc.offset.to_le_bytes());
    buf[12..16].copy_from_slice(&loc.byte_len.to_le_bytes());
    buf
}

fn decode_chunk_loc(bytes: &[u8]) -> Result<ChunkLocation> {
    if bytes.len() != 16 {
        return Err(RuminexError::CorruptData(
            "invalid chunk location encoding".to_string(),
        ));
    }
    Ok(ChunkLocation {
        segment_id: u32::from_le_bytes(bytes[0..4].try_into().unwrap()),
        offset: u64::from_le_bytes(bytes[4..12].try_into().unwrap()),
        byte_len: u32::from_le_bytes(bytes[12..16].try_into().unwrap()),
    })
}

pub fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0x0f) as usize] as char);
    }
    s
}

pub fn decode_hex_hash(hex: &str) -> Result<[u8; 32]> {
    if hex.len() != 64 {
        return Err(RuminexError::CorruptData(format!(
            "expected 64-char blake3 hex hash, got len {}",
            hex.len()
        )));
    }
    let mut out = [0u8; 32];
    let bytes = hex.as_bytes();
    for i in 0..32 {
        let hi = hex_nibble(bytes[i * 2])?;
        let lo = hex_nibble(bytes[i * 2 + 1])?;
        out[i] = (hi << 4) | lo;
    }
    Ok(out)
}

fn hex_nibble(b: u8) -> Result<u8> {
    match b {
        b'0'..=b'9' => Ok(b - b'0'),
        b'a'..=b'f' => Ok(b - b'a' + 10),
        b'A'..=b'F' => Ok(b - b'A' + 10),
        _ => Err(RuminexError::CorruptData(format!(
            "invalid hex byte: {b}"
        ))),
    }
}

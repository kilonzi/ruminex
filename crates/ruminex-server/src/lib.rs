pub mod mcp;
pub mod openapi;
pub mod proxy;

use std::collections::VecDeque;
use std::convert::Infallible;
use std::net::SocketAddr;
use std::sync::Arc;

use axum::body::Body;
use axum::extract::{Path as AxumPath, Query, State};
use axum::http::{header, HeaderMap, HeaderValue, Request, StatusCode};
use axum::middleware::{self, Next};
use axum::response::sse::{Event as SseEvent, KeepAlive, Sse};
use axum::response::{Html, IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use base64::Engine;
use futures_util::stream;
use parking_lot::Mutex;
use ruminex_core::{
    CreateDataSourceRequest, CreateDerivedMemoryRequest, DataSourceRecord, DistillRunRecord,
    DistillSchedule, EmbedderConfig, EmbedderInfo, EpisodeResult, ExtractorConfig, ExtractorInfo,
    IngestSourceRequest, JobKind, JobRecord, JobStatus, MemoryStore, Metadata, PutEpisodeRequest,
    RecallOptions, ReplaySuiteEntry, RuminationOptions, RuminexError, SchemaQueryOptions,
    SchemaRegistration, ShedStaleReport, SnapshotSummary, StorageMode, TierPolicy,
    UpdateDataSourceRequest, UpdateDerivedMemoryRequest,
};
use serde::{Deserialize, Serialize};
use tokio::sync::{broadcast, mpsc, oneshot};
use tower_http::cors::CorsLayer;

#[cfg(feature = "ui")]
const INSPECTOR_UI_HTML: &str = include_str!("ui/index.html");

#[derive(Debug, Clone)]
pub struct ServerConfig {
    pub bind: SocketAddr,
    pub workers: usize,
    pub token: Option<String>,
    pub enable_ui: bool,
    /// Optional root directory jail for `/v1/fs/browse` and local file browsing.
    pub fs_root: Option<std::path::PathBuf>,
    /// When true, `/v1/fs/browse` returns `403 Forbidden` (recommended for untrusted public hosts).
    pub disable_fs_browse: bool,
    /// Optional display path of the backing store (printed in the startup banner).
    pub store_path: Option<std::path::PathBuf>,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            bind: "127.0.0.1:7420".parse().unwrap(),
            workers: 4,
            token: None,
            enable_ui: true,
            fs_root: None,
            disable_fs_browse: false,
            store_path: None,
        }
    }
}

enum WriteCmd {
    PutObject {
        bucket: String,
        key: String,
        data: Vec<u8>,
        metadata: Metadata,
        index_now: bool,
        reply: oneshot::Sender<ruminex_core::Result<ruminex_core::ObjectVersion>>,
    },
    DeleteObject {
        bucket: String,
        key: String,
        reply: oneshot::Sender<ruminex_core::Result<(String, usize)>>,
    },
    RegisterSchema {
        reg: SchemaRegistration,
        reply: oneshot::Sender<ruminex_core::Result<ruminex_core::SchemaDefinition>>,
    },
    CreateDerivedMemory {
        req: CreateDerivedMemoryRequest,
        reply: oneshot::Sender<ruminex_core::Result<ruminex_core::Tier1Memory>>,
    },
    RetireMemory {
        bucket: String,
        memory_id: String,
        reply: oneshot::Sender<ruminex_core::Result<ruminex_core::Tier1Memory>>,
    },
    RestoreMemory {
        bucket: String,
        memory_id: String,
        reply: oneshot::Sender<ruminex_core::Result<ruminex_core::Tier1Memory>>,
    },
    Ruminate {
        options: RuminationOptions,
        reply: oneshot::Sender<ruminex_core::Result<ruminex_core::RuminationRun>>,
    },
    Distill {
        bucket: String,
        trigger: String,
        min_core_hits: Option<u64>,
        shed_after_misses: Option<u64>,
        max_candidates: Option<usize>,
        retire_unused: bool,
        reply: oneshot::Sender<ruminex_core::Result<DistillRunRecord>>,
    },
    SetDistillSchedule {
        schedule: DistillSchedule,
        reply: oneshot::Sender<ruminex_core::Result<DistillSchedule>>,
    },
    CreateDistillSchedule {
        schedule: DistillSchedule,
        reply: oneshot::Sender<ruminex_core::Result<DistillSchedule>>,
    },
    UpdateDistillSchedule {
        schedule_id: String,
        schedule: DistillSchedule,
        reply: oneshot::Sender<ruminex_core::Result<DistillSchedule>>,
    },
    DeleteDistillSchedule {
        schedule_id: String,
        reply: oneshot::Sender<ruminex_core::Result<bool>>,
    },
    RunDistillSchedule {
        schedule_id: String,
        trigger: String,
        reply: oneshot::Sender<ruminex_core::Result<JobRecord>>,
    },
    CreateBucket {
        bucket: String,
        reply: oneshot::Sender<ruminex_core::Result<bool>>,
    },
    CreateDataSource {
        req: CreateDataSourceRequest,
        reply: oneshot::Sender<ruminex_core::Result<(DataSourceRecord, Option<JobRecord>)>>,
    },
    UpdateDataSource {
        source_id: String,
        req: UpdateDataSourceRequest,
        reply: oneshot::Sender<ruminex_core::Result<DataSourceRecord>>,
    },
    DeleteDataSource {
        source_id: String,
        reply: oneshot::Sender<ruminex_core::Result<bool>>,
    },
    SyncDataSource {
        source_id: String,
        force_reingest: bool,
        reply: oneshot::Sender<ruminex_core::Result<JobRecord>>,
    },
    ShedStaleMemories {
        bucket: String,
        reply: oneshot::Sender<ruminex_core::Result<ShedStaleReport>>,
    },
    ImportSnapshot {
        bytes: Vec<u8>,
        reply: oneshot::Sender<ruminex_core::Result<SnapshotSummary>>,
    },
    SetExtractor {
        config: ExtractorConfig,
        reply: oneshot::Sender<ruminex_core::Result<ExtractorInfo>>,
    },
    IndexPending {
        bucket: Option<String>,
        reply: oneshot::Sender<ruminex_core::Result<usize>>,
    },
    SetEmbedder {
        config: EmbedderConfig,
        reembed: bool,
        reply: oneshot::Sender<ruminex_core::Result<EmbedderInfo>>,
    },
    SeedDemo {
        bucket: String,
        reply: oneshot::Sender<ruminex_core::Result<serde_json::Value>>,
    },
    UpdateMemory {
        bucket: String,
        memory_id: String,
        req: UpdateDerivedMemoryRequest,
        reply: oneshot::Sender<ruminex_core::Result<ruminex_core::Tier1Memory>>,
    },
    PutEpisode {
        req: PutEpisodeRequest,
        reply: oneshot::Sender<ruminex_core::Result<EpisodeResult>>,
    },
    IngestSource {
        req: IngestSourceRequest,
        reply: oneshot::Sender<ruminex_core::Result<JobRecord>>,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ServerEvent {
    pub kind: String,
    pub bucket: String,
    pub summary: String,
    pub meta: serde_json::Value,
    pub ts_ms: i64,
}

#[derive(Clone)]
pub struct AppState {
    store: Arc<MemoryStore>,
    writer_tx: mpsc::Sender<WriteCmd>,
    events_tx: broadcast::Sender<ServerEvent>,
    watch_reload_tx: broadcast::Sender<()>,
    recent_events: Arc<Mutex<VecDeque<ServerEvent>>>,
    active_jobs: Arc<Mutex<Vec<JobRecord>>>,
    webhook_url: Option<String>,
    token: Option<String>,
    ui_enabled: bool,
    fs_root: Option<std::path::PathBuf>,
    disable_fs_browse: bool,
}

impl AppState {
    pub fn start_active_job(
        &self,
        kind: JobKind,
        bucket: &str,
        source_uri: Option<String>,
        summary: impl Into<String>,
    ) -> String {
        let now_ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis() as i64)
            .unwrap_or(0);
        let live_id = format!("live_{}_{}", kind.as_str(), now_ms);
        let sum_str = summary.into();
        let rec = JobRecord {
            job_id: live_id.clone(),
            kind,
            status: JobStatus::Running,
            bucket: bucket.to_string(),
            source_uri,
            source_id: None,
            storage_mode: None,
            started_at_ms: now_ms,
            finished_at_ms: None,
            duration_ms: 0.0,
            total_items: 0,
            succeeded_count: 0,
            unchanged_count: 0,
            skipped_count: 0,
            deleted_count: 0,
            failed_count: 0,
            chunks_created: 0,
            summary: sum_str.clone(),
            error: None,
            items: Vec::new(),
            logs: vec![format!("[started] {sum_str}")],
        };
        {
            let mut active = self.active_jobs.lock();
            active.insert(0, rec.clone());
            if active.len() > 16 {
                active.truncate(16);
            }
        }
        // Stream every core `log_job(...)` line into this active job + live SSE `job_log`
        let active_ref = Arc::clone(&self.active_jobs);
        let events_ref = self.events_tx.clone();
        let lid_clone = live_id.clone();
        let b_clone = bucket.to_string();
        let kind_str = kind.as_str().to_string();
        self.store.set_job_log_sink(Some(Arc::new(move |line: &str| {
            let ts_ms = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_millis() as i64)
                .unwrap_or(0);
            {
                let mut active = active_ref.lock();
                if let Some(j) = active.iter_mut().find(|x| x.job_id == lid_clone) {
                    if j.logs.len() < 400 {
                        j.logs.push(line.to_string());
                    }
                    j.summary = line.to_string();
                    j.duration_ms = (ts_ms - j.started_at_ms).max(0) as f64;
                }
            }
            let _ = events_ref.send(ServerEvent {
                kind: "job_log".to_string(),
                bucket: b_clone.clone(),
                summary: line.to_string(),
                meta: serde_json::json!({
                    "job_id": lid_clone,
                    "job_kind": kind_str,
                    "line": line
                }),
                ts_ms,
            });
        })));
        self.emit_event(
            "job_start",
            bucket,
            sum_str,
            serde_json::to_value(&rec).unwrap_or_default(),
        );
        live_id
    }

    pub fn finish_active_job(&self, live_id: &str, final_job: Option<&JobRecord>) {
        self.store.set_job_log_sink(None);
        {
            let mut active = self.active_jobs.lock();
            active.retain(|x| x.job_id != live_id);
        }
        let meta = serde_json::json!({
            "live_id": live_id,
            "job": final_job
        });
        if let Some(j) = final_job {
            self.emit_event("job_done", &j.bucket, j.summary.clone(), meta);
        } else {
            self.emit_event("job_done", "default", "Job finished", meta);
        }
    }

    pub fn emit_event(&self, kind: &str, bucket: &str, summary: impl Into<String>, meta: serde_json::Value) {
        let ts_ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis() as i64)
            .unwrap_or(0);
        let ev = ServerEvent {
            kind: kind.to_string(),
            bucket: bucket.to_string(),
            summary: summary.into(),
            meta,
            ts_ms,
        };
        {
            let mut buf = self.recent_events.lock();
            buf.push_front(ev.clone());
            while buf.len() > 40 {
                buf.pop_back();
            }
        }
        let _ = self.events_tx.send(ev.clone());
        if let Some(ref url) = self.webhook_url {
            let target = url.clone();
            tokio::task::spawn_blocking(move || {
                let _ = ureq::post(&target)
                    .set("Content-Type", "application/json")
                    .timeout(std::time::Duration::from_secs(5))
                    .send_json(serde_json::to_value(&ev).unwrap_or_default());
            });
        }
    }

    pub fn new(store: Arc<MemoryStore>, token: Option<String>, ui_enabled: bool) -> Self {
        let fs_root = std::env::var("RUMINEX_FS_ROOT")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .map(std::path::PathBuf::from);
        let disable_fs_browse = std::env::var("RUMINEX_DISABLE_FS_BROWSE")
            .ok()
            .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
            .unwrap_or(false);
        Self::with_fs_policy(store, token, ui_enabled, fs_root, disable_fs_browse)
    }

    pub fn with_fs_policy(
        store: Arc<MemoryStore>,
        token: Option<String>,
        ui_enabled: bool,
        fs_root: Option<std::path::PathBuf>,
        disable_fs_browse: bool,
    ) -> Self {
        let (writer_tx, mut writer_rx) = mpsc::channel::<WriteCmd>(1024);
        let (events_tx, _) = broadcast::channel::<ServerEvent>(256);
        let (watch_reload_tx, _) = broadcast::channel::<()>(32);
        let recent_events = Arc::new(Mutex::new(VecDeque::with_capacity(48)));
        let active_jobs = Arc::new(Mutex::new(Vec::new()));
        let webhook_url = std::env::var("RUMINEX_WEBHOOK_URL")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let writer_store = Arc::clone(&store);

        // Dedicated serialized writer actor thread: prevents redb write lock collisions
        // across concurrent HTTP clients while keeping Tokio worker threads non-blocking.
        std::thread::Builder::new()
            .name("ruminex-writer-actor".to_string())
            .spawn(move || {
                while let Some(cmd) = writer_rx.blocking_recv() {
                    match cmd {
                        WriteCmd::PutObject {
                            bucket,
                            key,
                            data,
                            metadata,
                            index_now,
                            reply,
                        } => {
                            let res =
                                writer_store.put_object(&bucket, &key, &data, metadata, index_now);
                            let _ = reply.send(res);
                        }
                        WriteCmd::DeleteObject { bucket, key, reply } => {
                            let res = writer_store.delete_object(&bucket, &key);
                            let _ = reply.send(res);
                        }
                        WriteCmd::RegisterSchema { reg, reply } => {
                            let res = writer_store.register_schema(reg);
                            let _ = reply.send(res);
                        }
                        WriteCmd::CreateDerivedMemory { req, reply } => {
                            let res = writer_store.create_derived_memory(req);
                            let _ = reply.send(res);
                        }
                        WriteCmd::RetireMemory {
                            bucket,
                            memory_id,
                            reply,
                        } => {
                            let res = writer_store.retire_memory(&bucket, &memory_id);
                            let _ = reply.send(res);
                        }
                        WriteCmd::RestoreMemory {
                            bucket,
                            memory_id,
                            reply,
                        } => {
                            let res = writer_store.restore_memory(&bucket, &memory_id);
                            let _ = reply.send(res);
                        }
                        WriteCmd::Ruminate { options, reply } => {
                            let res = writer_store.ruminate(options);
                            let _ = reply.send(res);
                        }
                        WriteCmd::Distill {
                            bucket,
                            trigger,
                            min_core_hits,
                            shed_after_misses,
                            max_candidates,
                            retire_unused,
                            reply,
                        } => {
                            let res = writer_store.distill(
                                &bucket,
                                &trigger,
                                min_core_hits,
                                shed_after_misses,
                                max_candidates,
                                retire_unused,
                            );
                            let _ = reply.send(res);
                        }
                        WriteCmd::SetDistillSchedule { schedule, reply } => {
                            let res = writer_store.set_distill_schedule(schedule);
                            let _ = reply.send(res);
                        }
                        WriteCmd::CreateDistillSchedule { schedule, reply } => {
                            let res = writer_store.create_distill_schedule(schedule);
                            let _ = reply.send(res);
                        }
                        WriteCmd::UpdateDistillSchedule {
                            schedule_id,
                            schedule,
                            reply,
                        } => {
                            let res = writer_store.update_distill_schedule(&schedule_id, schedule);
                            let _ = reply.send(res);
                        }
                        WriteCmd::DeleteDistillSchedule { schedule_id, reply } => {
                            let res = writer_store.delete_distill_schedule(&schedule_id);
                            let _ = reply.send(res);
                        }
                        WriteCmd::RunDistillSchedule {
                            schedule_id,
                            trigger,
                            reply,
                        } => {
                            let res = writer_store.run_schedule(&schedule_id, &trigger);
                            let _ = reply.send(res);
                        }
                        WriteCmd::CreateBucket { bucket, reply } => {
                            let res = writer_store.create_bucket(&bucket);
                            let _ = reply.send(res);
                        }
                        WriteCmd::CreateDataSource { req, reply } => {
                            let res = writer_store.create_data_source(req);
                            let _ = reply.send(res);
                        }
                        WriteCmd::UpdateDataSource {
                            source_id,
                            req,
                            reply,
                        } => {
                            let res = writer_store.update_data_source(&source_id, req);
                            let _ = reply.send(res);
                        }
                        WriteCmd::DeleteDataSource { source_id, reply } => {
                            let res = writer_store.delete_data_source(&source_id);
                            let _ = reply.send(res);
                        }
                        WriteCmd::SyncDataSource {
                            source_id,
                            force_reingest,
                            reply,
                        } => {
                            let res =
                                writer_store.sync_data_source_with_options(&source_id, force_reingest);
                            let _ = reply.send(res);
                        }
                        WriteCmd::ShedStaleMemories { bucket, reply } => {
                            let res = writer_store.shed_stale_memories(&bucket);
                            let _ = reply.send(res);
                        }
                        WriteCmd::ImportSnapshot { bytes, reply } => {
                            let res = writer_store.import_snapshot_bytes(&bytes);
                            let _ = reply.send(res);
                        }
                        WriteCmd::SetExtractor { config, reply } => {
                            let res = writer_store.set_extractor_config(config);
                            let _ = reply.send(res);
                        }
                        WriteCmd::IndexPending { bucket, reply } => {
                            let res = writer_store.index_pending(bucket.as_deref());
                            let _ = reply.send(res);
                        }
                        WriteCmd::SetEmbedder {
                            config,
                            reembed,
                            reply,
                        } => {
                            let res = config
                                .build()
                                .and_then(|emb| writer_store.set_embedder(emb, reembed));
                            let _ = reply.send(res);
                        }
                        WriteCmd::SeedDemo { bucket, reply } => {
                            let res = seed_demo_bucket(&writer_store, &bucket);
                            let _ = reply.send(res);
                        }
                        WriteCmd::UpdateMemory {
                            bucket,
                            memory_id,
                            req,
                            reply,
                        } => {
                            let res = writer_store.update_memory(&bucket, &memory_id, req);
                            let _ = reply.send(res);
                        }
                        WriteCmd::PutEpisode { req, reply } => {
                            let res = writer_store.put_episode(req);
                            let _ = reply.send(res);
                        }
                        WriteCmd::IngestSource { req, reply } => {
                            let res = writer_store.ingest_source(req);
                            let _ = reply.send(res);
                        }
                    }
                }
            })
            .expect("failed to spawn ruminex writer actor thread");

        Self {
            store,
            writer_tx,
            events_tx,
            watch_reload_tx,
            recent_events,
            active_jobs,
            webhook_url,
            token,
            ui_enabled,
            fs_root,
            disable_fs_browse,
        }
    }
}

pub fn build_router(state: AppState) -> Router {
    let api_routes = Router::new()
        .route("/stats", get(handle_stats))
        .route("/embedder", get(handle_get_embedder).post(handle_set_embedder))
        .route("/embedder/test", post(handle_test_embedder))
        .route("/embedder/discover", get(handle_discover_embedder))
        .route("/buckets", get(handle_buckets).post(handle_create_bucket))
        .route("/fs/browse", get(handle_fs_browse))
        .route("/sources", get(handle_list_sources).post(handle_create_source))
        .route("/sources/resync-all", post(handle_resync_all_sources))
        .route(
            "/sources/{source_id}",
            axum::routing::patch(handle_update_source).delete(handle_delete_source),
        )
        .route("/sources/{source_id}/sync", post(handle_sync_source))
        .route("/snapshot/export", get(handle_export_snapshot))
        .route("/snapshot/import", post(handle_import_snapshot))
        .route("/epochs", get(handle_epochs))
        .route("/epochs/{epoch}/snapshot", get(handle_epoch_snapshot))
        .route("/verify", post(handle_verify))
        .route("/index/pending", post(handle_index_pending))
        .route("/objects", post(handle_put_object))
        .route("/objects/{bucket}", get(handle_list_objects))
        .route("/chunks/{bucket}", get(handle_list_chunks))
        .route(
            "/objects/{bucket}/{*rest}",
            get(handle_get_object_or_subresource).delete(handle_delete_object),
        )
        .route("/spans/expand", post(handle_expand_span))
        .route("/graph/{bucket}", get(handle_bucket_graph))
        .route("/neighbors/{bucket}/{node_id}", get(handle_neighbors))
        .route("/recall", post(handle_recall))
        .route("/schemas", post(handle_register_schema))
        .route("/schemas/{bucket}", get(handle_list_schemas))
        .route("/schema/query", post(handle_schema_query))
        .route("/ruminate", post(handle_ruminate))
        .route(
            "/distill/schedule",
            get(handle_get_distill_schedule)
                .put(handle_set_distill_schedule)
                .post(handle_set_distill_schedule),
        )
        .route(
            "/distill/schedules",
            get(handle_list_distill_schedules).post(handle_create_distill_schedule),
        )
        .route(
            "/distill/schedules/{schedule_id}",
            axum::routing::put(handle_update_distill_schedule)
                .delete(handle_delete_distill_schedule),
        )
        .route(
            "/distill/schedules/{schedule_id}/run",
            post(handle_run_distill_schedule),
        )
        .route("/distill/runs", get(handle_list_distill_runs))
        .route("/distill/run", post(handle_run_distill))
        .route("/distill/preview", post(handle_distill_preview))
        .route("/episodes", post(handle_put_episode))
        .route("/jobs", get(handle_list_jobs))
        .route("/jobs/ingest", post(handle_ingest_source))
        .route("/jobs/{job_id}", get(handle_get_job))
        .route("/compact", post(handle_compact))
        .route(
            "/extractor",
            get(handle_get_extractor).post(handle_set_extractor),
        )
        .route("/extractor/test", post(handle_test_extractor))
        .route("/candidates/{bucket}", get(handle_candidates))
        .route("/memories", post(handle_create_memory))
        .route("/memories/{bucket}", get(handle_list_memories))
        .route(
            "/memories/{bucket}/shed-stale",
            post(handle_shed_stale_memories),
        )
        .route(
            "/memories/{bucket}/{memory_id}",
            axum::routing::patch(handle_update_memory),
        )
        .route(
            "/memories/{bucket}/{memory_id}/retire",
            post(handle_retire_memory),
        )
        .route(
            "/memories/{bucket}/{memory_id}/restore",
            post(handle_restore_memory),
        )
        .route("/lineage/{memory_id}", get(handle_lineage))
        .route("/replay/diff", post(handle_replay_diff))
        .route("/events", get(handle_events_sse))
        .route("/events/recent", get(handle_events_recent))
        .route("/demo/seed", post(handle_demo_seed))
        .route_layer(middleware::from_fn_with_state(state.clone(), auth_middleware));

    let mcp_routes = Router::new()
        .route("/mcp", get(mcp::handle_mcp_info).post(mcp::handle_mcp_post))
        .route_layer(middleware::from_fn_with_state(state.clone(), auth_middleware));

    Router::new()
        .route("/", get(handle_ui))
        .route("/ui", get(handle_ui))
        .route("/docs", get(handle_ui))
        .route("/openapi.json", get(handle_openapi))
        .route("/health", get(handle_health))
        .route("/metrics", get(handle_metrics))
        .merge(mcp_routes)
        .nest("/v1", api_routes)
        .layer(CorsLayer::permissive())
        .with_state(state)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunningServerInfo {
    pub url: String,
    pub mcp_url: String,
    pub pid: u32,
    pub store_id: String,
    pub auth_required: bool,
    pub started_at_ms: i64,
}

/// RAII guard that removes `<store>/server.json` on graceful shutdown if this process owns it.
pub struct ServerLockfileGuard {
    path: std::path::PathBuf,
    pid: u32,
}

impl Drop for ServerLockfileGuard {
    fn drop(&mut self) {
        if let Ok(raw) = std::fs::read_to_string(&self.path) {
            if let Ok(info) = serde_json::from_str::<RunningServerInfo>(&raw) {
                if info.pid == self.pid {
                    let _ = std::fs::remove_file(&self.path);
                }
            }
        }
    }
}

pub fn write_server_lockfile(
    store_path: &std::path::Path,
    local_addr: SocketAddr,
    store_id: &str,
    auth_required: bool,
) -> Option<ServerLockfileGuard> {
    let url = if local_addr.ip().is_unspecified() {
        format!("http://127.0.0.1:{}", local_addr.port())
    } else {
        format!("http://{local_addr}")
    };
    let pid = std::process::id();
    let started_at_ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0);
    let info = RunningServerInfo {
        mcp_url: format!("{url}/mcp"),
        url,
        pid,
        store_id: store_id.to_string(),
        auth_required,
        started_at_ms,
    };
    let final_path = store_path.join("server.json");
    let tmp_path = store_path.join(format!("server.json.tmp.{pid}"));
    if let Ok(bytes) = serde_json::to_vec_pretty(&info) {
        if std::fs::write(&tmp_path, bytes).is_ok() && std::fs::rename(&tmp_path, &final_path).is_ok() {
            return Some(ServerLockfileGuard {
                path: final_path,
                pid,
            });
        }
        let _ = std::fs::remove_file(&tmp_path);
    }
    None
}

/// Checks whether a live `ruminex serve` instance is currently serving `store_path`
/// by reading `<store_path>/server.json` and verifying `GET <url>/health` matches `store_id`.
/// Cleans up stale `server.json` files left behind by crashed processes.
pub fn discover_running_server(store_path: &std::path::Path) -> Option<RunningServerInfo> {
    let lock_path = store_path.join("server.json");
    let raw = std::fs::read_to_string(&lock_path).ok()?;
    let info: RunningServerInfo = serde_json::from_str(&raw).ok()?;
    let health_url = format!("{}/health", info.url.trim_end_matches('/'));
    match ureq::get(&health_url)
        .timeout(std::time::Duration::from_millis(350))
        .call()
    {
        Ok(resp) => {
            if let Ok(val) = resp.into_json::<serde_json::Value>() {
                let remote_sid = val.get("store_id").and_then(|v| v.as_str()).unwrap_or("");
                if info.store_id.is_empty() || remote_sid == info.store_id {
                    return Some(info);
                }
            }
            let _ = std::fs::remove_file(&lock_path);
            None
        }
        Err(_) => {
            let _ = std::fs::remove_file(&lock_path);
            None
        }
    }
}

/// Runs the HTTP server until shutdown signal (Ctrl-C) or error.
pub fn run_server_blocking(
    store: Arc<MemoryStore>,
    config: ServerConfig,
) -> std::result::Result<(), String> {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(config.workers.max(1))
        .enable_all()
        .build()
        .map_err(|e| format!("failed to create tokio runtime: {e}"))?;

    rt.block_on(async move {
        let listener = tokio::net::TcpListener::bind(config.bind)
            .await
            .map_err(|e| format!("failed to bind {}: {e}", config.bind))?;
        let local_addr = listener.local_addr().unwrap_or(config.bind);
        let auth_required = config.token.is_some()
            || std::env::var("RUMINEX_API_KEYS")
                .ok()
                .filter(|s| !s.trim().is_empty())
                .is_some();
        let auth_mode = if auth_required {
            "Bearer token required"
        } else {
            "Open (local dev — pass --token for auth)"
        };
        let store_id = store
            .stats()
            .map(|s| s.store_id)
            .unwrap_or_default();
        let _server_lock_guard = config.store_path.as_deref().and_then(|p| {
            write_server_lockfile(p, local_addr, &store_id, auth_required)
        });
        let fs_mode = if config.disable_fs_browse {
            "Disabled (--disable-fs-browse)".to_string()
        } else if let Some(ref root) = config.fs_root {
            format!("Scoped to {}", root.display())
        } else {
            "Local machine (pass --fs-root to restrict)".to_string()
        };
        let mcp_hint = match config.store_path {
            Some(ref p) => format!("ruminex mcp --path {}", p.display()),
            None => "ruminex mcp".to_string(),
        };
        eprintln!();
        eprintln!("╭──────────────────────────────────────────────────────────────────╮");
        eprintln!("│  Ruminex Server v{:<47} │", env!("CARGO_PKG_VERSION"));
        eprintln!("╰──────────────────────────────────────────────────────────────────╯");
        if config.enable_ui {
            eprintln!("  Web UI       http://{local_addr}");
            eprintln!("  Docs         http://{local_addr}/docs");
        } else {
            eprintln!("  Web UI       disabled (--ui false)");
        }
        eprintln!("  HTTP API     http://{local_addr}/v1");
        eprintln!("  OpenAPI      http://{local_addr}/openapi.json");
        eprintln!("  MCP (HTTP)   http://{local_addr}/mcp");
        eprintln!("  Events SSE   http://{local_addr}/v1/events");
        eprintln!("  Health       http://{local_addr}/health");
        eprintln!("  MCP (stdio)  {mcp_hint}  (or --url http://{local_addr}/mcp)");
        if let Some(ref p) = config.store_path {
            eprintln!("  Store        {}", p.display());
        }
        eprintln!("  Auth         {auth_mode}");
        eprintln!("  FS Browse    {fs_mode}");
        eprintln!("  Workers      {}", config.workers);
        // Non-blocking quick check for local Ollama semantic embeddings
        if store.embedder_info().name.starts_with("local") {
            let discovered = probe_local_ollama();
            if discovered.ollama_running {
                if let Some(ref emb_model) = discovered.recommended_embedder {
                    eprintln!("  Tip          Ollama detected ({emb_model}) — upgrade semantic search in Settings → AI & Keys");
                }
            }
        }
        eprintln!();
        let state = AppState::with_fs_policy(
            store,
            config.token,
            config.enable_ui,
            config.fs_root,
            config.disable_fs_browse,
        );
        spawn_distill_scheduler(state.clone());
        spawn_source_watcher(state.clone());
        let app = build_router(state);
        axum::serve(listener, app)
            .with_graceful_shutdown(async {
                let _ = tokio::signal::ctrl_c().await;
            })
            .await
            .map_err(|e| format!("server error: {e}"))?;
        Ok(())
    })
}

async fn auth_middleware(
    State(state): State<AppState>,
    req: Request<Body>,
    next: Next,
) -> Response {
    // Optional multi-tenant scoped API keys via RUMINEX_API_KEYS="tok_ro:read:default,tok_rw:write:*"
    let scoped_keys = std::env::var("RUMINEX_API_KEYS").ok().filter(|s| !s.trim().is_empty());
    if state.token.is_some() || scoped_keys.is_some() {
        let presented = req
            .headers()
            .get(header::AUTHORIZATION)
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.strip_prefix("Bearer "))
            .map(|s| s.to_string())
            .or_else(|| {
                req.uri()
                    .query()
                    .and_then(|q| q.split('&').find_map(|kv| kv.strip_prefix("token=")))
                    .map(|s| s.to_string())
            });
        let master_ok = match (&state.token, &presented) {
            (Some(exp), Some(tok)) => tok == exp,
            _ => false,
        };
        let mut scoped_ok = false;
        if let (Some(ref rules), Some(ref tok)) = (&scoped_keys, &presented) {
            let is_write = !matches!(req.method().as_str(), "GET" | "HEAD" | "OPTIONS")
                && !req.uri().path().ends_with("/recall");
            for rule in rules.split(',') {
                let parts: Vec<&str> = rule.trim().split(':').collect();
                if parts.len() >= 2 && parts[0] == tok {
                    let scope = parts[1];
                    if scope == "admin" || scope == "write" || (!is_write && scope == "read") {
                        scoped_ok = true;
                        break;
                    }
                }
            }
        }
        if !master_ok && !scoped_ok {
            return error_response(
                StatusCode::UNAUTHORIZED,
                "unauthorized: invalid or missing bearer token",
            );
        }
    }
    next.run(req).await
}

// ---------------------------------------------------------------------------
// Handlers
// ---------------------------------------------------------------------------

async fn handle_ui(State(state): State<AppState>) -> Response {
    #[cfg(feature = "ui")]
    {
        if state.ui_enabled {
            return Html(INSPECTOR_UI_HTML).into_response();
        }
    }
    let _ = state;
    (
        StatusCode::NOT_FOUND,
        "Inspector UI is disabled (start server with --ui)",
    )
        .into_response()
}

#[derive(Serialize)]
struct HealthResponse {
    status: &'static str,
    store_id: String,
    current_epoch: u64,
    embedder_name: String,
    embedding_dim: usize,
    ui_enabled: bool,
    version: &'static str,
}

async fn handle_health(State(state): State<AppState>) -> Response {
    let store = Arc::clone(&state.store);
    let ui_enabled = state.ui_enabled;
    match tokio::task::spawn_blocking(move || store.stats()).await {
        Ok(Ok(stats)) => Json(HealthResponse {
            status: "ok",
            store_id: stats.store_id,
            current_epoch: stats.current_epoch,
            embedder_name: stats.embedder_name,
            embedding_dim: stats.embedding_dim,
            ui_enabled,
            version: env!("CARGO_PKG_VERSION"),
        })
        .into_response(),
        Ok(Err(e)) => map_core_err(e),
        Err(e) => error_response(StatusCode::INTERNAL_SERVER_ERROR, &e.to_string()),
    }
}

async fn handle_openapi() -> Response {
    Json(openapi::openapi_spec()).into_response()
}

#[derive(Debug, Clone, Serialize)]
pub struct LocalAiDiscovery {
    pub ollama_running: bool,
    pub ollama_base_url: String,
    pub embedding_models: Vec<String>,
    pub chat_models: Vec<String>,
    pub recommended_embedder: Option<String>,
    pub recommended_chat_model: Option<String>,
}

pub fn probe_local_ollama() -> LocalAiDiscovery {
    let base = std::env::var("OLLAMA_HOST")
        .ok()
        .map(|s| s.trim().trim_end_matches('/').to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "http://127.0.0.1:11434".to_string());
    let base_url = if base.starts_with("http://") || base.starts_with("https://") {
        base
    } else {
        format!("http://{base}")
    };
    let tags_url = format!("{base_url}/api/tags");
    let mut embedding_models = Vec::new();
    let mut chat_models = Vec::new();
    let mut ollama_running = false;

    if let Ok(resp) = ureq::get(&tags_url)
        .timeout(std::time::Duration::from_millis(350))
        .call()
    {
        if let Ok(val) = resp.into_json::<serde_json::Value>() {
            ollama_running = true;
            if let Some(arr) = val.get("models").and_then(|v| v.as_array()) {
                for m in arr {
                    let Some(name) = m.get("name").and_then(|v| v.as_str()) else {
                        continue;
                    };
                    let lc = name.to_ascii_lowercase();
                    let is_embed = lc.contains("embed")
                        || lc.contains("minilm")
                        || lc.contains("bge-")
                        || lc.contains("e5-")
                        || lc.contains("gte-");
                    if is_embed {
                        embedding_models.push(name.to_string());
                    } else {
                        chat_models.push(name.to_string());
                    }
                }
            }
        }
    }

    let recommended_embedder = embedding_models
        .iter()
        .find(|m| m.to_ascii_lowercase().contains("nomic-embed"))
        .or_else(|| embedding_models.first())
        .cloned();
    let recommended_chat_model = chat_models
        .iter()
        .find(|m| m.to_ascii_lowercase().contains("llama3") || m.to_ascii_lowercase().contains("qwen"))
        .or_else(|| chat_models.first())
        .cloned();

    LocalAiDiscovery {
        ollama_running,
        ollama_base_url: format!("{base_url}/v1"),
        embedding_models,
        chat_models,
        recommended_embedder,
        recommended_chat_model,
    }
}

async fn handle_discover_embedder() -> Response {
    match tokio::task::spawn_blocking(probe_local_ollama).await {
        Ok(report) => Json(report).into_response(),
        Err(e) => error_response(StatusCode::INTERNAL_SERVER_ERROR, &e.to_string()),
    }
}

async fn handle_get_embedder(State(state): State<AppState>) -> Response {
    let store = Arc::clone(&state.store);
    run_blocking_json(move || Ok(store.embedder_info())).await
}

fn parse_embedder_request(mut raw: serde_json::Value) -> std::result::Result<(EmbedderConfig, bool), String> {
    let reembed = raw
        .get("reembed")
        .and_then(|v| v.as_bool())
        .unwrap_or(true);
    // Support both flat `{ provider: "...", ... }` and legacy `{ config: { ... }, reembed }`
    if let Some(inner) = raw.as_object_mut().and_then(|m| m.remove("config")) {
        raw = inner;
    }
    if let Some(obj) = raw.as_object_mut() {
        obj.remove("reembed");
        // Gracefully accept legacy `"kind"` alias alongside canonical `"provider"`
        if !obj.contains_key("provider") {
            if let Some(k) = obj.remove("kind") {
                obj.insert("provider".to_string(), k);
            }
        }
        // Treat empty dim / api_key strings as absent
        if obj.get("dim").map(|v| v.is_null() || v.as_str().map(|s| s.trim().is_empty()).unwrap_or(false)).unwrap_or(false) {
            obj.remove("dim");
        }
        if obj.get("api_key").and_then(|v| v.as_str()).map(|s| s.trim().is_empty()).unwrap_or(false) {
            obj.remove("api_key");
        }
    }
    let config: EmbedderConfig = serde_json::from_value(raw)
        .map_err(|e| format!("invalid embedder config: {e}"))?;
    Ok((config, reembed))
}

async fn handle_set_embedder(
    State(state): State<AppState>,
    Json(raw): Json<serde_json::Value>,
) -> Response {
    let (config, reembed) = match parse_embedder_request(raw) {
        Ok(v) => v,
        Err(msg) => return error_response(StatusCode::BAD_REQUEST, &msg),
    };
    let (reply, rx) = oneshot::channel();
    if state
        .writer_tx
        .send(WriteCmd::SetEmbedder {
            config,
            reembed,
            reply,
        })
        .await
        .is_err()
    {
        return error_response(StatusCode::SERVICE_UNAVAILABLE, "writer actor closed");
    }
    match rx.await {
        Ok(Ok(info)) => Json(info).into_response(),
        Ok(Err(e)) => map_core_err(e),
        Err(_) => error_response(StatusCode::INTERNAL_SERVER_ERROR, "writer actor dropped reply"),
    }
}

async fn handle_test_embedder(
    State(state): State<AppState>,
    Json(raw): Json<serde_json::Value>,
) -> Response {
    let (config, _) = match parse_embedder_request(raw) {
        Ok(v) => v,
        Err(msg) => return error_response(StatusCode::BAD_REQUEST, &msg),
    };
    let store = Arc::clone(&state.store);
    run_blocking_json(move || store.test_embedder_config(&config)).await
}

async fn handle_test_extractor(
    State(state): State<AppState>,
    Json(cfg): Json<ExtractorConfig>,
) -> Response {
    let store = Arc::clone(&state.store);
    run_blocking_json(move || store.test_extractor_config(cfg)).await
}

async fn handle_stats(State(state): State<AppState>) -> Response {
    let store = Arc::clone(&state.store);
    run_blocking_json(move || store.stats()).await
}

async fn handle_buckets(State(state): State<AppState>) -> Response {
    let store = Arc::clone(&state.store);
    run_blocking_json(move || store.list_buckets()).await
}

async fn handle_epochs(State(state): State<AppState>) -> Response {
    let store = Arc::clone(&state.store);
    run_blocking_json(move || store.list_epochs()).await
}

#[derive(Deserialize)]
struct EpochSnapshotQuery {
    #[serde(default = "default_bucket")]
    bucket: String,
}

async fn handle_epoch_snapshot(
    State(state): State<AppState>,
    AxumPath(epoch): AxumPath<u64>,
    Query(q): Query<EpochSnapshotQuery>,
) -> Response {
    let store = Arc::clone(&state.store);
    run_blocking_json(move || store.get_epoch_snapshot(&q.bucket, epoch)).await
}

#[derive(Deserialize)]
struct ChunksQuery {
    #[serde(default = "default_chunks_limit")]
    limit: usize,
}

fn default_chunks_limit() -> usize {
    200
}

async fn handle_list_chunks(
    State(state): State<AppState>,
    AxumPath(bucket): AxumPath<String>,
    Query(q): Query<ChunksQuery>,
) -> Response {
    let store = Arc::clone(&state.store);
    run_blocking_json(move || store.list_chunks(&bucket, q.limit)).await
}

async fn handle_list_objects(
    State(state): State<AppState>,
    AxumPath(bucket): AxumPath<String>,
) -> Response {
    let store = Arc::clone(&state.store);
    run_blocking_json(move || store.list_objects(&bucket)).await
}

async fn handle_list_schemas(
    State(state): State<AppState>,
    AxumPath(bucket): AxumPath<String>,
) -> Response {
    let store = Arc::clone(&state.store);
    run_blocking_json(move || store.list_schemas(&bucket)).await
}

#[derive(Deserialize)]
struct ExpandSpanBody {
    #[serde(default = "default_bucket")]
    bucket: String,
    key: String,
    version_id: String,
    span_id: String,
    #[serde(default = "default_expand_radius")]
    before: usize,
    #[serde(default = "default_expand_radius")]
    after: usize,
}

fn default_expand_radius() -> usize {
    1
}

async fn handle_expand_span(
    State(state): State<AppState>,
    Json(body): Json<ExpandSpanBody>,
) -> Response {
    let store = Arc::clone(&state.store);
    run_blocking_json(move || {
        store.expand_span(
            &body.bucket,
            &body.key,
            &body.version_id,
            &body.span_id,
            body.before,
            body.after,
        )
    })
    .await
}

async fn handle_bucket_graph(
    State(state): State<AppState>,
    AxumPath(bucket): AxumPath<String>,
) -> Response {
    let store = Arc::clone(&state.store);
    run_blocking_json(move || store.get_bucket_graph(&bucket)).await
}

#[derive(Deserialize)]
struct NeighborsQuery {
    #[serde(default = "default_neighbors_limit")]
    limit: usize,
}

fn default_neighbors_limit() -> usize {
    12
}

async fn handle_neighbors(
    State(state): State<AppState>,
    AxumPath((bucket, node_id)): AxumPath<(String, String)>,
    Query(q): Query<NeighborsQuery>,
) -> Response {
    let store = Arc::clone(&state.store);
    run_blocking_json(move || store.neighbors(&bucket, &node_id, q.limit)).await
}

async fn handle_verify(State(state): State<AppState>) -> Response {
    let store = Arc::clone(&state.store);
    run_blocking_json(move || store.verify()).await
}

#[derive(Deserialize)]
struct IndexPendingBody {
    #[serde(default)]
    bucket: Option<String>,
}

async fn handle_index_pending(
    State(state): State<AppState>,
    Json(body): Json<IndexPendingBody>,
) -> Response {
    let (reply, rx) = oneshot::channel();
    if state
        .writer_tx
        .send(WriteCmd::IndexPending {
            bucket: body.bucket,
            reply,
        })
        .await
        .is_err()
    {
        return error_response(StatusCode::SERVICE_UNAVAILABLE, "writer actor closed");
    }
    match rx.await {
        Ok(Ok(indexed)) => Json(serde_json::json!({ "indexed": indexed })).into_response(),
        Ok(Err(e)) => map_core_err(e),
        Err(_) => error_response(StatusCode::INTERNAL_SERVER_ERROR, "writer actor dropped reply"),
    }
}

#[derive(Deserialize)]
struct PutObjectBody {
    #[serde(default = "default_bucket")]
    bucket: String,
    key: String,
    #[serde(default)]
    data_base64: Option<String>,
    #[serde(default)]
    data_utf8: Option<String>,
    #[serde(default)]
    metadata: Metadata,
    #[serde(default = "default_true")]
    index_now: bool,
}

fn default_bucket() -> String {
    "default".to_string()
}

fn default_true() -> bool {
    true
}

async fn handle_put_object(
    State(state): State<AppState>,
    Json(body): Json<PutObjectBody>,
) -> Response {
    let data = if let Some(b64) = body.data_base64 {
        match base64::engine::general_purpose::STANDARD.decode(&b64) {
            Ok(bytes) => bytes,
            Err(e) => {
                return error_response(
                    StatusCode::BAD_REQUEST,
                    &format!("invalid data_base64: {e}"),
                );
            }
        }
    } else if let Some(text) = body.data_utf8 {
        text.into_bytes()
    } else {
        return error_response(
            StatusCode::BAD_REQUEST,
            "either data_base64 or data_utf8 must be provided",
        );
    };

    let (reply, rx) = oneshot::channel();
    if state
        .writer_tx
        .send(WriteCmd::PutObject {
            bucket: body.bucket,
            key: body.key,
            data,
            metadata: body.metadata,
            index_now: body.index_now,
            reply,
        })
        .await
        .is_err()
    {
        return error_response(StatusCode::SERVICE_UNAVAILABLE, "writer actor closed");
    }

    match rx.await {
        Ok(Ok(ver)) => {
            state.emit_event(
                "ingest",
                &ver.bucket,
                format!("Ingested {} ({} chunks)", ver.key, ver.span_count),
                serde_json::json!({
                    "key": ver.key,
                    "version_id": ver.version_id,
                    "spans": ver.span_count,
                    "bytes": ver.byte_len
                }),
            );
            (StatusCode::CREATED, Json(ver)).into_response()
        }
        Ok(Err(e)) => map_core_err(e),
        Err(_) => error_response(StatusCode::INTERNAL_SERVER_ERROR, "writer actor dropped reply"),
    }
}

#[derive(Deserialize)]
struct ObjectQueryParams {
    version: Option<String>,
    meta: Option<bool>,
    versions: Option<bool>,
    spans: Option<bool>,
    extracted: Option<bool>,
}

async fn handle_get_object_or_subresource(
    State(state): State<AppState>,
    AxumPath((bucket, rest)): AxumPath<(String, String)>,
    Query(q): Query<ObjectQueryParams>,
) -> Response {
    let store = Arc::clone(&state.store);

    // Check `/versions/{version_id}/status` or `/versions/{version_id}/spans` suffix
    if let Some((key, version_id)) = split_version_subpath(&rest, "/status") {
        return run_blocking_json(move || {
            store.get_index_status(&bucket, &key, Some(&version_id))
        })
        .await;
    }
    if let Some((key, version_id)) = split_version_subpath(&rest, "/spans") {
        return run_blocking_json(move || store.get_spans(&bucket, &key, Some(&version_id))).await;
    }

    let key = rest;
    if q.versions.unwrap_or(false) {
        return run_blocking_json(move || store.list_object_versions(&bucket, &key)).await;
    }
    if q.spans.unwrap_or(false) {
        let ver = q.version;
        return run_blocking_json(move || store.get_spans(&bucket, &key, ver.as_deref())).await;
    }
    if q.meta.unwrap_or(false) {
        let ver = q.version;
        return run_blocking_json(move || {
            store
                .get_object(&bucket, &key, ver.as_deref())
                .map(|(v, _)| v)
        })
        .await;
    }

    if q.extracted.unwrap_or(false) {
        let ver = q.version;
        return match tokio::task::spawn_blocking(move || {
            store.get_object_display_text(&bucket, &key, ver.as_deref())
        })
        .await
        {
            Ok(Ok((obj_ver, text, is_extracted, drifted))) => {
                let mut headers = HeaderMap::new();
                headers.insert(
                    header::CONTENT_TYPE,
                    HeaderValue::from_static("text/plain; charset=utf-8"),
                );
                if let Ok(v) = HeaderValue::from_str(&obj_ver.version_id) {
                    headers.insert("x-ruminex-version-id", v);
                }
                if let Ok(v) = HeaderValue::from_str(&obj_ver.content_hash) {
                    headers.insert("x-ruminex-content-hash", v);
                }
                let mode_str = match obj_ver.storage_mode {
                    StorageMode::Reference => "reference",
                    StorageMode::Cas => "cas",
                };
                headers.insert("x-ruminex-storage-mode", HeaderValue::from_static(mode_str));
                headers.insert(
                    "x-ruminex-extracted",
                    HeaderValue::from_static(if is_extracted { "true" } else { "false" }),
                );
                headers.insert(
                    "x-ruminex-drift",
                    HeaderValue::from_static(if drifted { "true" } else { "false" }),
                );
                if let Some(ref suri) = obj_ver.source_uri {
                    if let Ok(v) = HeaderValue::from_str(suri) {
                        headers.insert("x-ruminex-source-uri", v);
                    }
                }
                if let Some(ref sid) = obj_ver.source_id {
                    if let Ok(v) = HeaderValue::from_str(sid) {
                        headers.insert("x-ruminex-source-id", v);
                    }
                }
                headers.insert(
                    header::ACCESS_CONTROL_EXPOSE_HEADERS,
                    HeaderValue::from_static("x-ruminex-version-id,x-ruminex-content-hash,x-ruminex-storage-mode,x-ruminex-extracted,x-ruminex-drift,x-ruminex-source-uri,x-ruminex-source-id"),
                );
                (StatusCode::OK, headers, text.into_bytes()).into_response()
            }
            Ok(Err(e)) => map_core_err(e),
            Err(e) => error_response(StatusCode::INTERNAL_SERVER_ERROR, &e.to_string()),
        };
    }

    let ver = q.version;
    match tokio::task::spawn_blocking(move || store.get_object(&bucket, &key, ver.as_deref())).await
    {
        Ok(Ok((obj_ver, bytes))) => {
            let mut headers = HeaderMap::new();
            let ct = HeaderValue::from_str(&obj_ver.content_type)
                .unwrap_or_else(|_| HeaderValue::from_static("application/octet-stream"));
            headers.insert(header::CONTENT_TYPE, ct);
            if let Ok(v) = HeaderValue::from_str(&obj_ver.version_id) {
                headers.insert("x-ruminex-version-id", v);
            }
            if let Ok(v) = HeaderValue::from_str(&obj_ver.content_hash) {
                headers.insert("x-ruminex-content-hash", v);
            }
            if let Ok(v) = HeaderValue::from_str(&obj_ver.manifest_hash) {
                headers.insert("x-ruminex-manifest-hash", v);
            }
            if let Ok(v) = HeaderValue::from_str(&serde_json::to_string(&obj_ver).unwrap_or_default())
            {
                headers.insert("x-ruminex-version-json", v);
            }
            let mode_str = match obj_ver.storage_mode {
                StorageMode::Reference => "reference",
                StorageMode::Cas => "cas",
            };
            headers.insert("x-ruminex-storage-mode", HeaderValue::from_static(mode_str));
            let drifted = obj_ver.storage_mode == StorageMode::Reference
                && blake3::hash(&bytes).to_hex().as_str() != obj_ver.content_hash.as_str();
            headers.insert(
                "x-ruminex-drift",
                HeaderValue::from_static(if drifted { "true" } else { "false" }),
            );
            if let Some(ref suri) = obj_ver.source_uri {
                if let Ok(v) = HeaderValue::from_str(suri) {
                    headers.insert("x-ruminex-source-uri", v);
                }
            }
            if let Some(ref sid) = obj_ver.source_id {
                if let Ok(v) = HeaderValue::from_str(sid) {
                    headers.insert("x-ruminex-source-id", v);
                }
            }
            headers.insert(
                header::ACCESS_CONTROL_EXPOSE_HEADERS,
                HeaderValue::from_static("x-ruminex-version-id,x-ruminex-content-hash,x-ruminex-storage-mode,x-ruminex-drift,x-ruminex-source-uri,x-ruminex-source-id"),
            );
            (StatusCode::OK, headers, bytes).into_response()
        }
        Ok(Err(e)) => map_core_err(e),
        Err(e) => error_response(StatusCode::INTERNAL_SERVER_ERROR, &e.to_string()),
    }
}

async fn handle_delete_object(
    State(state): State<AppState>,
    AxumPath((bucket, key)): AxumPath<(String, String)>,
) -> Response {
    let ev_bucket = bucket.clone();
    let ev_key = key.clone();
    let (reply, rx) = oneshot::channel();
    if state
        .writer_tx
        .send(WriteCmd::DeleteObject { bucket, key, reply })
        .await
        .is_err()
    {
        return error_response(StatusCode::SERVICE_UNAVAILABLE, "writer actor closed");
    }
    match rx.await {
        Ok(Ok((deleted_version_id, stale_memories_marked))) => {
            state.emit_event(
                "delete",
                &ev_bucket,
                format!("Soft-deleted {} ({} stale)", ev_key, stale_memories_marked),
                serde_json::json!({
                    "key": ev_key,
                    "deleted_version_id": deleted_version_id,
                    "stale_memories_marked": stale_memories_marked
                }),
            );
            Json(serde_json::json!({
                "deleted_version_id": deleted_version_id,
                "stale_memories_marked": stale_memories_marked,
            }))
            .into_response()
        }
        Ok(Err(e)) => map_core_err(e),
        Err(_) => error_response(StatusCode::INTERNAL_SERVER_ERROR, "writer actor dropped reply"),
    }
}

async fn handle_recall(
    State(state): State<AppState>,
    Json(options): Json<RecallOptions>,
) -> Response {
    let store = Arc::clone(&state.store);
    let q_preview = options.query.clone();
    let bucket = options.bucket.clone();
    match tokio::task::spawn_blocking(move || store.recall(options)).await {
        Ok(Ok(resp)) => {
            let derived_hits = resp
                .hits
                .iter()
                .filter(|h| h.tier == ruminex_core::MemoryTier::Derived)
                .count();
            let core_hits = resp.hits.len().saturating_sub(derived_hits);
            state.emit_event(
                "recall",
                &bucket,
                format!(
                    "\"{}\" → {}D + {}C ({:.1}ms)",
                    q_preview.chars().take(42).collect::<String>(),
                    derived_hits,
                    core_hits,
                    resp.latency_ms
                ),
                serde_json::json!({
                    "query": q_preview,
                    "policy": resp.tier_policy.as_str(),
                    "derived_hits": derived_hits,
                    "core_hits": core_hits,
                    "deduped_core": resp.deduped_core_count,
                    "latency_ms": resp.latency_ms
                }),
            );
            Json(resp).into_response()
        }
        Ok(Err(e)) => map_core_err(e),
        Err(e) => error_response(StatusCode::INTERNAL_SERVER_ERROR, &e.to_string()),
    }
}

async fn handle_register_schema(
    State(state): State<AppState>,
    Json(reg): Json<SchemaRegistration>,
) -> Response {
    let (reply, rx) = oneshot::channel();
    if state
        .writer_tx
        .send(WriteCmd::RegisterSchema { reg, reply })
        .await
        .is_err()
    {
        return error_response(StatusCode::SERVICE_UNAVAILABLE, "writer actor closed");
    }
    match rx.await {
        Ok(Ok(def)) => (StatusCode::CREATED, Json(def)).into_response(),
        Ok(Err(e)) => map_core_err(e),
        Err(_) => error_response(StatusCode::INTERNAL_SERVER_ERROR, "writer actor dropped reply"),
    }
}

async fn handle_schema_query(
    State(state): State<AppState>,
    Json(options): Json<SchemaQueryOptions>,
) -> Response {
    let store = Arc::clone(&state.store);
    run_blocking_json(move || store.query_with_schema(options)).await
}

async fn handle_ruminate(
    State(state): State<AppState>,
    Json(options): Json<RuminationOptions>,
) -> Response {
    let (reply, rx) = oneshot::channel();
    if state
        .writer_tx
        .send(WriteCmd::Ruminate { options, reply })
        .await
        .is_err()
    {
        return error_response(StatusCode::SERVICE_UNAVAILABLE, "writer actor closed");
    }
    match rx.await {
        Ok(Ok(run)) => Json(run).into_response(),
        Ok(Err(e)) => map_core_err(e),
        Err(_) => error_response(StatusCode::INTERNAL_SERVER_ERROR, "writer actor dropped reply"),
    }
}

#[derive(Deserialize)]
struct CandidatesQuery {
    #[serde(default = "default_candidates_limit")]
    limit: usize,
}

fn default_candidates_limit() -> usize {
    50
}

async fn handle_candidates(
    State(state): State<AppState>,
    AxumPath(bucket): AxumPath<String>,
    Query(q): Query<CandidatesQuery>,
) -> Response {
    let store = Arc::clone(&state.store);
    run_blocking_json(move || store.list_candidates(&bucket, q.limit)).await
}

async fn handle_create_memory(
    State(state): State<AppState>,
    Json(req): Json<CreateDerivedMemoryRequest>,
) -> Response {
    let (reply, rx) = oneshot::channel();
    if state
        .writer_tx
        .send(WriteCmd::CreateDerivedMemory { req, reply })
        .await
        .is_err()
    {
        return error_response(StatusCode::SERVICE_UNAVAILABLE, "writer actor closed");
    }
    match rx.await {
        Ok(Ok(mem)) => (StatusCode::CREATED, Json(mem)).into_response(),
        Ok(Err(e)) => map_core_err(e),
        Err(_) => error_response(StatusCode::INTERNAL_SERVER_ERROR, "writer actor dropped reply"),
    }
}

#[derive(Deserialize)]
struct ListMemoriesQuery {
    #[serde(default)]
    include_retired: bool,
}

async fn handle_list_memories(
    State(state): State<AppState>,
    AxumPath(bucket): AxumPath<String>,
    Query(q): Query<ListMemoriesQuery>,
) -> Response {
    let store = Arc::clone(&state.store);
    run_blocking_json(move || store.list_memories(&bucket, q.include_retired)).await
}

async fn handle_retire_memory(
    State(state): State<AppState>,
    AxumPath((bucket, memory_id)): AxumPath<(String, String)>,
) -> Response {
    let (reply, rx) = oneshot::channel();
    if state
        .writer_tx
        .send(WriteCmd::RetireMemory {
            bucket,
            memory_id,
            reply,
        })
        .await
        .is_err()
    {
        return error_response(StatusCode::SERVICE_UNAVAILABLE, "writer actor closed");
    }
    match rx.await {
        Ok(Ok(mem)) => {
            state.emit_event(
                "shed",
                &mem.bucket,
                format!("Shed leaf \"{}\"", mem.title),
                serde_json::json!({ "memory_id": mem.memory_id, "title": mem.title }),
            );
            Json(mem).into_response()
        }
        Ok(Err(e)) => map_core_err(e),
        Err(_) => error_response(StatusCode::INTERNAL_SERVER_ERROR, "writer actor dropped reply"),
    }
}

async fn handle_restore_memory(
    State(state): State<AppState>,
    AxumPath((bucket, memory_id)): AxumPath<(String, String)>,
) -> Response {
    let (reply, rx) = oneshot::channel();
    if state
        .writer_tx
        .send(WriteCmd::RestoreMemory {
            bucket,
            memory_id,
            reply,
        })
        .await
        .is_err()
    {
        return error_response(StatusCode::SERVICE_UNAVAILABLE, "writer actor closed");
    }
    match rx.await {
        Ok(Ok(mem)) => {
            state.emit_event(
                "restore",
                &mem.bucket,
                format!("Restored leaf \"{}\"", mem.title),
                serde_json::json!({ "memory_id": mem.memory_id, "title": mem.title }),
            );
            Json(mem).into_response()
        }
        Ok(Err(e)) => map_core_err(e),
        Err(_) => error_response(StatusCode::INTERNAL_SERVER_ERROR, "writer actor dropped reply"),
    }
}

fn spawn_distill_scheduler(state: AppState) {
    tokio::spawn(async move {
        let mut interval = tokio::time::interval(std::time::Duration::from_secs(30));
        loop {
            interval.tick().await;
            let store = Arc::clone(&state.store);
            let list_res =
                tokio::task::spawn_blocking(move || store.list_distill_schedules()).await;
            let Ok(Ok(schedules)) = list_res else {
                continue;
            };
            let now_ms = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_millis() as i64)
                .unwrap_or(0);
            for sched in schedules {
                if !sched.enabled || sched.cadence == "manual" {
                    continue;
                }
                if let Some(next_ms) = sched.next_run_ms {
                    if now_ms >= next_ms {
                        let live_id = state.start_active_job(
                            sched.job_kind,
                            &sched.bucket,
                            Some(sched.name.clone()),
                            format!("Scheduled {} ({})…", sched.job_kind.as_str(), sched.name),
                        );
                        let (reply, rx) = oneshot::channel();
                        let _ = state
                            .writer_tx
                            .send(WriteCmd::RunDistillSchedule {
                                schedule_id: sched.schedule_id.clone(),
                                trigger: "scheduled".to_string(),
                                reply,
                            })
                            .await;
                        if let Ok(Ok(job)) = rx.await {
                            state.finish_active_job(&live_id, Some(&job));
                            eprintln!(
                                "ruminex scheduled job complete: schedule={} kind={} job={} summary={}",
                                sched.name, job.kind.as_str(), job.job_id, job.summary
                            );
                        } else {
                            state.finish_active_job(&live_id, None);
                        }
                    }
                }
            }
        }
    });
}

fn spawn_source_watcher(state: AppState) {
    use notify::{EventKind, RecursiveMode, Watcher};
    use std::collections::HashMap;
    use std::path::PathBuf;
    use std::time::{Duration, Instant};

    tokio::spawn(async move {
        let mut reload_rx = state.watch_reload_tx.subscribe();
        let (fs_tx, mut fs_rx) = mpsc::unbounded_channel::<Vec<PathBuf>>();

        let mut watcher_opt = notify::recommended_watcher(move |res: notify::Result<notify::Event>| {
            if let Ok(ev) = res {
                let interesting = matches!(
                    ev.kind,
                    EventKind::Create(_) | EventKind::Modify(_) | EventKind::Remove(_)
                );
                if interesting && !ev.paths.is_empty() {
                    let _ = fs_tx.send(ev.paths);
                }
            }
        })
        .ok();

        let mut watched_dirs: Vec<(PathBuf, String, String, String)> = Vec::new(); // (root_path, source_id, bucket, name)

        let load_watches = |watcher_opt: &mut Option<notify::RecommendedWatcher>,
                            watched_dirs: &mut Vec<(PathBuf, String, String, String)>,
                            sources: Vec<DataSourceRecord>| {
            if let Some(ref mut w) = watcher_opt {
                for (old_p, _, _, _) in watched_dirs.drain(..) {
                    let _ = w.unwatch(&old_p);
                }
                for ds in sources {
                    if !ds.watch_enabled || ds.connector != "file" {
                        continue;
                    }
                    if let Ok(p) = ruminex_core::uri_to_local_path(&ds.source_uri) {
                        if p.exists() {
                            let canonical = p.canonicalize().unwrap_or(p);
                            if w.watch(&canonical, RecursiveMode::Recursive).is_ok() {
                                watched_dirs.push((canonical, ds.source_id, ds.bucket, ds.name));
                            }
                        }
                    }
                }
            }
        };

        // Initial load of watched local sources
        {
            let store = Arc::clone(&state.store);
            if let Ok(Ok(sources)) =
                tokio::task::spawn_blocking(move || store.list_data_sources(None)).await
            {
                load_watches(&mut watcher_opt, &mut watched_dirs, sources);
            }
        }

        let mut dirty_sources: HashMap<String, (Instant, String, String)> = HashMap::new();
        let mut debounce_tick = tokio::time::interval(Duration::from_millis(750));

        loop {
            tokio::select! {
                _ = reload_rx.recv() => {
                    let store = Arc::clone(&state.store);
                    if let Ok(Ok(sources)) = tokio::task::spawn_blocking(move || store.list_data_sources(None)).await {
                        load_watches(&mut watcher_opt, &mut watched_dirs, sources);
                    }
                }
                Some(paths) = fs_rx.recv() => {
                    let now = Instant::now();
                    for p in paths {
                        // Ignore dotfiles/temp swap files
                        if p.file_name()
                            .and_then(|n| n.to_str())
                            .map(|n| n.starts_with('.') || n.ends_with('~') || n.ends_with(".tmp"))
                            .unwrap_or(false)
                        {
                            continue;
                        }
                        for (root, sid, bucket, name) in &watched_dirs {
                            if p.starts_with(root) {
                                dirty_sources.insert(sid.clone(), (now, bucket.clone(), name.clone()));
                            }
                        }
                    }
                }
                _ = debounce_tick.tick() => {
                    let now = Instant::now();
                    let ready: Vec<(String, String, String)> = dirty_sources
                        .iter()
                        .filter(|(_, (t, _, _))| now.duration_since(*t) >= Duration::from_millis(1200))
                        .map(|(sid, (_, b, n))| (sid.clone(), b.clone(), n.clone()))
                        .collect();
                    for (sid, bucket, name) in ready {
                        dirty_sources.remove(&sid);
                        let live_id = state.start_active_job(
                            JobKind::Ingest,
                            &bucket,
                            Some(name.clone()),
                            format!("Watcher syncing '{name}'…"),
                        );
                        let (reply, rx) = oneshot::channel();
                        if state.writer_tx.send(WriteCmd::SyncDataSource { source_id: sid.clone(), force_reingest: false, reply }).await.is_ok() {
                            if let Ok(Ok(job)) = rx.await {
                                state.finish_active_job(&live_id, Some(&job));
                                state.emit_event(
                                    "ingest",
                                    &job.bucket,
                                    format!("Watcher synced '{name}': {}", job.summary),
                                    serde_json::to_value(&job).unwrap_or_default(),
                                );
                            } else {
                                state.finish_active_job(&live_id, None);
                            }
                        } else {
                            state.finish_active_job(&live_id, None);
                        }
                    }
                }
            }
        }
    });
}

async fn handle_list_distill_schedules(State(state): State<AppState>) -> Response {
    let store = Arc::clone(&state.store);
    run_blocking_json(move || store.list_distill_schedules()).await
}

async fn handle_create_distill_schedule(
    State(state): State<AppState>,
    Json(schedule): Json<DistillSchedule>,
) -> Response {
    let (reply, rx) = oneshot::channel();
    if state
        .writer_tx
        .send(WriteCmd::CreateDistillSchedule { schedule, reply })
        .await
        .is_err()
    {
        return error_response(StatusCode::SERVICE_UNAVAILABLE, "writer actor closed");
    }
    match rx.await {
        Ok(Ok(saved)) => (StatusCode::CREATED, Json(saved)).into_response(),
        Ok(Err(e)) => map_core_err(e),
        Err(_) => error_response(StatusCode::INTERNAL_SERVER_ERROR, "writer actor dropped reply"),
    }
}

async fn handle_update_distill_schedule(
    State(state): State<AppState>,
    AxumPath(schedule_id): AxumPath<String>,
    Json(schedule): Json<DistillSchedule>,
) -> Response {
    let (reply, rx) = oneshot::channel();
    if state
        .writer_tx
        .send(WriteCmd::UpdateDistillSchedule {
            schedule_id,
            schedule,
            reply,
        })
        .await
        .is_err()
    {
        return error_response(StatusCode::SERVICE_UNAVAILABLE, "writer actor closed");
    }
    match rx.await {
        Ok(Ok(saved)) => Json(saved).into_response(),
        Ok(Err(e)) => map_core_err(e),
        Err(_) => error_response(StatusCode::INTERNAL_SERVER_ERROR, "writer actor dropped reply"),
    }
}

async fn handle_delete_distill_schedule(
    State(state): State<AppState>,
    AxumPath(schedule_id): AxumPath<String>,
) -> Response {
    let (reply, rx) = oneshot::channel();
    if state
        .writer_tx
        .send(WriteCmd::DeleteDistillSchedule { schedule_id, reply })
        .await
        .is_err()
    {
        return error_response(StatusCode::SERVICE_UNAVAILABLE, "writer actor closed");
    }
    match rx.await {
        Ok(Ok(_)) => Json(serde_json::json!({ "deleted": true })).into_response(),
        Ok(Err(e)) => map_core_err(e),
        Err(_) => error_response(StatusCode::INTERNAL_SERVER_ERROR, "writer actor dropped reply"),
    }
}

async fn handle_run_distill_schedule(
    State(state): State<AppState>,
    AxumPath(schedule_id): AxumPath<String>,
) -> Response {
    state.emit_event(
        "job_start",
        "default",
        format!("Running schedule {schedule_id}…"),
        serde_json::json!({ "schedule_id": schedule_id, "trigger": "manual" }),
    );
    let (reply, rx) = oneshot::channel();
    if state
        .writer_tx
        .send(WriteCmd::RunDistillSchedule {
            schedule_id,
            trigger: "manual".to_string(),
            reply,
        })
        .await
        .is_err()
    {
        return error_response(StatusCode::SERVICE_UNAVAILABLE, "writer actor closed");
    }
    match rx.await {
        Ok(Ok(job)) => {
            let ev_kind = if job.kind == JobKind::Distill {
                "distill_done"
            } else {
                "job_done"
            };
            let mut val = serde_json::to_value(&job).unwrap_or_default();
            if let Some(obj) = val.as_object_mut() {
                obj.insert("trigger".to_string(), serde_json::json!("manual"));
                obj.insert("run_id".to_string(), serde_json::json!(job.job_id));
                obj.insert("promoted_count".to_string(), serde_json::json!(job.succeeded_count));
                obj.insert("shed_count".to_string(), serde_json::json!(job.unchanged_count));
            }
            state.emit_event(
                ev_kind,
                &job.bucket,
                format!("Schedule {} → {}", job.kind.as_str(), job.summary),
                val.clone(),
            );
            Json(val).into_response()
        }
        Ok(Err(e)) => map_core_err(e),
        Err(_) => error_response(StatusCode::INTERNAL_SERVER_ERROR, "writer actor dropped reply"),
    }
}

async fn handle_get_distill_schedule(State(state): State<AppState>) -> Response {
    let store = Arc::clone(&state.store);
    run_blocking_json(move || store.get_distill_schedule()).await
}

async fn handle_set_distill_schedule(
    State(state): State<AppState>,
    Json(schedule): Json<DistillSchedule>,
) -> Response {
    let (reply, rx) = oneshot::channel();
    if state
        .writer_tx
        .send(WriteCmd::SetDistillSchedule { schedule, reply })
        .await
        .is_err()
    {
        return error_response(StatusCode::SERVICE_UNAVAILABLE, "writer actor closed");
    }
    match rx.await {
        Ok(Ok(saved)) => Json(saved).into_response(),
        Ok(Err(e)) => map_core_err(e),
        Err(_) => error_response(StatusCode::INTERNAL_SERVER_ERROR, "writer actor dropped reply"),
    }
}

#[derive(Deserialize)]
struct DistillRunsQuery {
    #[serde(default = "default_distill_runs_limit")]
    limit: usize,
}

fn default_distill_runs_limit() -> usize {
    30
}

async fn handle_list_distill_runs(
    State(state): State<AppState>,
    Query(q): Query<DistillRunsQuery>,
) -> Response {
    let store = Arc::clone(&state.store);
    run_blocking_json(move || store.list_distill_runs(q.limit)).await
}

#[derive(Deserialize)]
struct RunDistillBody {
    #[serde(default = "default_bucket")]
    bucket: String,
    #[serde(default)]
    min_core_hits: Option<u64>,
    #[serde(default)]
    shed_after_misses: Option<u64>,
    #[serde(default)]
    max_candidates: Option<usize>,
    #[serde(default = "default_true")]
    retire_unused: bool,
}

async fn handle_run_distill(
    State(state): State<AppState>,
    Json(body): Json<RunDistillBody>,
) -> Response {
    let ev_bucket = body.bucket.clone();
    let live_id = state.start_active_job(
        JobKind::Distill,
        &ev_bucket,
        state.store.extractor_info().ok().map(|e| e.name),
        format!("Distilling bucket '{ev_bucket}'…"),
    );
    let (reply, rx) = oneshot::channel();
    if state
        .writer_tx
        .send(WriteCmd::Distill {
            bucket: body.bucket,
            trigger: "manual".to_string(),
            min_core_hits: body.min_core_hits,
            shed_after_misses: body.shed_after_misses,
            max_candidates: body.max_candidates,
            retire_unused: body.retire_unused,
            reply,
        })
        .await
        .is_err()
    {
        state.finish_active_job(&live_id, None);
        return error_response(StatusCode::SERVICE_UNAVAILABLE, "writer actor closed");
    }
    match rx.await {
        Ok(Ok(rec)) => {
            let final_job = state.store.get_job(&rec.run_id).ok();
            state.finish_active_job(&live_id, final_job.as_ref());
            state.emit_event(
                "distill_done",
                &rec.bucket,
                format!(
                    "Distill ({}) → +{} statements, -{} shed, +{} links ({}ms)",
                    rec.extractor, rec.promoted_count, rec.shed_count, rec.edges_linked, rec.duration_ms
                ),
                serde_json::to_value(&rec).unwrap_or_default(),
            );
            Json(rec).into_response()
        }
        Ok(Err(e)) => {
            state.finish_active_job(&live_id, None);
            map_core_err(e)
        }
        Err(_) => {
            state.finish_active_job(&live_id, None);
            error_response(StatusCode::INTERNAL_SERVER_ERROR, "writer actor dropped reply")
        }
    }
}

async fn handle_events_sse(
    State(state): State<AppState>,
) -> Sse<impl futures_util::Stream<Item = std::result::Result<SseEvent, Infallible>>> {
    let rx = state.events_tx.subscribe();
    let st = stream::unfold(rx, |mut rx| async move {
        loop {
            match rx.recv().await {
                Ok(ev) => {
                    let payload = serde_json::to_string(&ev).unwrap_or_default();
                    let sse = SseEvent::default().event(ev.kind).data(payload);
                    return Some((Ok::<SseEvent, Infallible>(sse), rx));
                }
                Err(broadcast::error::RecvError::Lagged(_)) => continue,
                Err(broadcast::error::RecvError::Closed) => return None,
            }
        }
    });
    Sse::new(st).keep_alive(KeepAlive::new().interval(std::time::Duration::from_secs(15)))
}

async fn handle_events_recent(State(state): State<AppState>) -> Response {
    let items: Vec<ServerEvent> = state.recent_events.lock().iter().cloned().collect();
    Json(items).into_response()
}

#[derive(Deserialize)]
struct DemoSeedBody {
    #[serde(default = "default_bucket")]
    bucket: String,
}

async fn handle_demo_seed(
    State(state): State<AppState>,
    body: Option<Json<DemoSeedBody>>,
) -> Response {
    let bucket = body.map(|b| b.0.bucket).unwrap_or_else(default_bucket);
    let (reply, rx) = oneshot::channel();
    if state
        .writer_tx
        .send(WriteCmd::SeedDemo {
            bucket: bucket.clone(),
            reply,
        })
        .await
        .is_err()
    {
        return error_response(StatusCode::SERVICE_UNAVAILABLE, "writer actor closed");
    }
    match rx.await {
        Ok(Ok(summary)) => {
            state.emit_event(
                "demo_loaded",
                &bucket,
                format!("Loaded sample agent memory dataset into '{bucket}'"),
                summary.clone(),
            );
            (StatusCode::CREATED, Json(summary)).into_response()
        }
        Ok(Err(e)) => map_core_err(e),
        Err(_) => error_response(StatusCode::INTERNAL_SERVER_ERROR, "writer actor dropped reply"),
    }
}

fn seed_demo_bucket(store: &MemoryStore, bucket: &str) -> ruminex_core::Result<serde_json::Value> {
    let docs: [(&str, &str, &str, &str); 5] = [
        (
            "docs/architecture.md",
            "memory",
            "core-eng",
            "# Ruminex Architecture\n\nRuminex pairs fast AI-distilled Derived statements with immutable BLAKE3-verified Core chunks.\n\n## Exact Byte Grounding\n\nEvery Derived statement holds immutable SourceRef byte offsets pointing straight into Core pack segments.\n",
        ),
        (
            "docs/escalation-runbook.md",
            "memory",
            "core-eng",
            "# Escalation Runbook\n\nWhen Derived memory confidence drops below min_confidence, escalate to Core spans and verify SourceRef byte citations directly from CAS pack segments.\n",
        ),
        (
            "docs/cas-storage.md",
            "storage",
            "storage-eng",
            "# CAS Storage & Recovery\n\nOn startup after SIGKILL, Ruminex recovers the tail pack segment using committed high-water offsets in redb, guaranteeing zero silent data loss.\n",
        ),
        (
            "policies/billing.md",
            "billing",
            "finance",
            "# Billing Policy v1\n\nEnterprise customers may request a full refund for unused storage credits within 30 days of invoice date.\n",
        ),
        (
            "incidents/inc-402.md",
            "ops",
            "sre",
            "# Incident Report INC-402\n\nSeverity: P1\nService: payments-api\nDurationMinutes: 47\n\n## Root Cause\n\nConnection pool exhaustion in payments-api after regional failover caused 503 errors.\n\n## Mitigation\n\nRaised max pool size from 64 to 256 with jittered circuit-breaker reconnects.\n",
        ),
    ];

    for (key, domain, owner, body) in docs {
        let mut meta = Metadata::new();
        meta.insert("domain".to_string(), domain.to_string());
        meta.insert("owner".to_string(), owner.to_string());
        store.put_object(bucket, key, body.as_bytes(), meta, true)?;
    }

    for (q, dom) in [
        ("escalate to Core spans verify SourceRef byte citations", "memory"),
        ("SIGKILL tail pack segment high-water offsets redb", "storage"),
        ("Enterprise billing refund window unused storage credits", "billing"),
    ] {
        let mut f = Metadata::new();
        f.insert("domain".to_string(), dom.to_string());
        for _ in 0..2 {
            let _ = store.recall(RecallOptions {
                query: q.to_string(),
                bucket: bucket.to_string(),
                filters: f.clone(),
                tier_policy: TierPolicy::DerivedThenIngested,
                top_k: 4,
                ..Default::default()
            })?;
        }
    }

    let run1 = store.distill(bucket, "demo", Some(2), Some(3), Some(50), false)?;

    // Update billing policy v1 -> v2 so SUPERSEDES + Falling Leaves appear immediately
    let mut bmeta = Metadata::new();
    bmeta.insert("domain".to_string(), "billing".to_string());
    bmeta.insert("owner".to_string(), "finance".to_string());
    bmeta.insert("revision".to_string(), "v2".to_string());
    store.put_object(
        bucket,
        "policies/billing.md",
        b"# Billing Policy v2\n\nEnterprise customers have an expanded 60-day refund window for unused storage credits with automatic prorated reconciliation.\n",
        bmeta.clone(),
        true,
    )?;
    for _ in 0..2 {
        let _ = store.recall(RecallOptions {
            query: "Enterprise billing 60-day refund window unused storage credits".to_string(),
            bucket: bucket.to_string(),
            filters: bmeta.clone(),
            tier_policy: TierPolicy::IngestedOnly,
            top_k: 4,
            ..Default::default()
        })?;
    }
    let run2 = store.distill(bucket, "demo", Some(2), Some(3), Some(50), false)?;

    // Heat INC-402 so Blended search & Hot Core queue show live undistilled Core hits
    for _ in 0..2 {
        let _ = store.recall(RecallOptions {
            query: "INC-402 payments-api connection pool exhaustion 503".to_string(),
            bucket: bucket.to_string(),
            tier_policy: TierPolicy::Blended,
            top_k: 6,
            ..Default::default()
        })?;
    }

    let stats = store.stats()?;
    Ok(serde_json::json!({
        "bucket": bucket,
        "objects": stats.object_count,
        "spans": stats.span_count,
        "derived_active": stats.tier1_active_count,
        "derived_stale": stats.tier1_stale_count,
        "promoted": run1.promoted_count + run2.promoted_count
    }))
}

async fn handle_metrics(State(state): State<AppState>) -> Response {
    let store = Arc::clone(&state.store);
    match tokio::task::spawn_blocking(move || store.stats()).await {
        Ok(Ok(s)) => {
            let body = format!(
                "# HELP ruminex_objects_total Total Core objects\n\
                 # TYPE ruminex_objects_total gauge\n\
                 ruminex_objects_total {}\n\
                 # HELP ruminex_spans_total Total Core chunks\n\
                 # TYPE ruminex_spans_total gauge\n\
                 ruminex_spans_total {}\n\
                 # HELP ruminex_derived_active Total active Derived Atomic Statements\n\
                 # TYPE ruminex_derived_active gauge\n\
                 ruminex_derived_active {}\n\
                 # HELP ruminex_derived_stale Total stale/fading Derived statements\n\
                 # TYPE ruminex_derived_stale gauge\n\
                 ruminex_derived_stale {}\n\
                 # HELP ruminex_derived_retired Total shed Derived leaves\n\
                 # TYPE ruminex_derived_retired gauge\n\
                 ruminex_derived_retired {}\n\
                 # HELP ruminex_recalls_total Total recall queries\n\
                 # TYPE ruminex_recalls_total counter\n\
                 ruminex_recalls_total {}\n\
                 # HELP ruminex_derived_hits_total Total Derived hits\n\
                 # TYPE ruminex_derived_hits_total counter\n\
                 ruminex_derived_hits_total {}\n\
                 # HELP ruminex_core_hits_total Total Core hits\n\
                 # TYPE ruminex_core_hits_total counter\n\
                 ruminex_core_hits_total {}\n\
                 # HELP ruminex_candidates_pruned_total Total pruned Core candidates\n\
                 # TYPE ruminex_candidates_pruned_total counter\n\
                 ruminex_candidates_pruned_total {}\n\
                 # HELP ruminex_pack_bytes_total Core CAS pack bytes on disk\n\
                 # TYPE ruminex_pack_bytes_total gauge\n\
                 ruminex_pack_bytes_total {}\n\
                 # HELP ruminex_derived_bytes_total Derived memory bytes\n\
                 # TYPE ruminex_derived_bytes_total gauge\n\
                 ruminex_derived_bytes_total {}\n",
                s.object_count,
                s.span_count,
                s.tier1_active_count,
                s.tier1_stale_count,
                s.tier1_retired_count,
                s.total_recalls,
                s.tier1_hits,
                s.tier2_hits,
                s.total_pruned_candidates,
                s.pack_bytes_on_disk,
                s.tier1_bytes
            );
            (
                StatusCode::OK,
                [(header::CONTENT_TYPE, "text/plain; version=0.0.4")],
                body,
            )
                .into_response()
        }
        Ok(Err(e)) => map_core_err(e),
        Err(e) => error_response(StatusCode::INTERNAL_SERVER_ERROR, &e.to_string()),
    }
}

async fn handle_update_memory(
    State(state): State<AppState>,
    AxumPath((bucket, memory_id)): AxumPath<(String, String)>,
    Json(req): Json<UpdateDerivedMemoryRequest>,
) -> Response {
    let (reply, rx) = oneshot::channel();
    if state
        .writer_tx
        .send(WriteCmd::UpdateMemory {
            bucket,
            memory_id,
            req,
            reply,
        })
        .await
        .is_err()
    {
        return error_response(StatusCode::SERVICE_UNAVAILABLE, "writer actor closed");
    }
    match rx.await {
        Ok(Ok(mem)) => {
            state.emit_event(
                "update",
                &mem.bucket,
                format!("Updated statement \"{}\" (pinned={})", mem.title, mem.pinned),
                serde_json::json!({ "memory_id": mem.memory_id, "pinned": mem.pinned }),
            );
            Json(mem).into_response()
        }
        Ok(Err(e)) => map_core_err(e),
        Err(_) => error_response(StatusCode::INTERNAL_SERVER_ERROR, "writer actor dropped reply"),
    }
}

async fn handle_put_episode(
    State(state): State<AppState>,
    Json(req): Json<PutEpisodeRequest>,
) -> Response {
    let session = req.session_id.clone();
    let bucket = req.bucket.clone();
    let (reply, rx) = oneshot::channel();
    if state
        .writer_tx
        .send(WriteCmd::PutEpisode { req, reply })
        .await
        .is_err()
    {
        return error_response(StatusCode::SERVICE_UNAVAILABLE, "writer actor closed");
    }
    match rx.await {
        Ok(Ok(res)) => {
            state.emit_event(
                "ingest",
                &bucket,
                format!("Recorded episode '{session}' ({} chunks)", res.version.span_count),
                serde_json::json!({ "session_id": session, "key": res.version.key }),
            );
            (StatusCode::CREATED, Json(res)).into_response()
        }
        Ok(Err(e)) => map_core_err(e),
        Err(_) => error_response(StatusCode::INTERNAL_SERVER_ERROR, "writer actor dropped reply"),
    }
}

#[derive(Deserialize)]
struct ListJobsQuery {
    kind: Option<String>,
    limit: Option<usize>,
}

async fn handle_list_jobs(
    State(state): State<AppState>,
    Query(q): Query<ListJobsQuery>,
) -> Response {
    let kind = match q.kind.as_deref() {
        Some("ingest") => Some(JobKind::Ingest),
        Some("distill") => Some(JobKind::Distill),
        Some("verify") => Some(JobKind::Verify),
        Some("compact") => Some(JobKind::Compact),
        Some("reembed") => Some(JobKind::Reembed),
        _ => None,
    };
    let limit = q.limit.unwrap_or(50).clamp(1, 200);
    let now_ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0);
    let running: Vec<JobRecord> = {
        let active = state.active_jobs.lock();
        active
            .iter()
            .filter(|j| kind.map_or(true, |k| j.kind == k))
            .cloned()
            .map(|mut j| {
                j.duration_ms = (now_ms - j.started_at_ms).max(0) as f64;
                j
            })
            .collect()
    };
    let store = Arc::clone(&state.store);
    match tokio::task::spawn_blocking(move || store.list_jobs(kind, limit)).await {
        Ok(Ok(mut persisted)) => {
            let mut combined = running;
            combined.append(&mut persisted);
            combined.truncate(limit);
            Json(combined).into_response()
        }
        Ok(Err(e)) => map_core_err(e),
        Err(e) => error_response(StatusCode::INTERNAL_SERVER_ERROR, &e.to_string()),
    }
}

async fn handle_get_job(
    State(state): State<AppState>,
    AxumPath(job_id): AxumPath<String>,
) -> Response {
    {
        let active = state.active_jobs.lock();
        if let Some(mut j) = active.iter().find(|x| x.job_id == job_id).cloned() {
            let now_ms = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_millis() as i64)
                .unwrap_or(0);
            j.duration_ms = (now_ms - j.started_at_ms).max(0) as f64;
            return Json(j).into_response();
        }
    }
    let store = Arc::clone(&state.store);
    run_blocking_json(move || store.get_job(&job_id)).await
}

async fn handle_ingest_source(
    State(state): State<AppState>,
    Json(req): Json<IngestSourceRequest>,
) -> Response {
    let bucket = req.bucket.clone();
    let uri = req.source_uri.clone();
    let live_id = state.start_active_job(
        JobKind::Ingest,
        &bucket,
        Some(uri.clone()),
        format!("Ingesting '{uri}'…"),
    );
    let (reply, rx) = oneshot::channel();
    if state
        .writer_tx
        .send(WriteCmd::IngestSource { req, reply })
        .await
        .is_err()
    {
        state.finish_active_job(&live_id, None);
        return error_response(StatusCode::SERVICE_UNAVAILABLE, "writer actor closed");
    }
    match rx.await {
        Ok(Ok(job)) => {
            state.finish_active_job(&live_id, Some(&job));
            state.emit_event(
                "ingest",
                &bucket,
                format!("Ingest '{}': {}", uri, job.summary),
                serde_json::to_value(&job).unwrap_or_default(),
            );
            (StatusCode::CREATED, Json(job)).into_response()
        }
        Ok(Err(e)) => {
            state.finish_active_job(&live_id, None);
            map_core_err(e)
        }
        Err(_) => {
            state.finish_active_job(&live_id, None);
            error_response(StatusCode::INTERNAL_SERVER_ERROR, "writer actor dropped reply")
        }
    }
}

#[derive(Deserialize)]
struct DistillPreviewBody {
    #[serde(default = "default_bucket")]
    bucket: String,
    #[serde(default)]
    min_core_hits: Option<u64>,
    #[serde(default)]
    max_candidates: Option<usize>,
}

async fn handle_distill_preview(
    State(state): State<AppState>,
    body: Option<Json<DistillPreviewBody>>,
) -> Response {
    let b = body.map(|x| x.0).unwrap_or(DistillPreviewBody {
        bucket: default_bucket(),
        min_core_hits: None,
        max_candidates: None,
    });
    let store = Arc::clone(&state.store);
    run_blocking_json(move || store.preview_distill(&b.bucket, b.min_core_hits, b.max_candidates))
        .await
}

async fn handle_compact(State(state): State<AppState>) -> Response {
    let store = Arc::clone(&state.store);
    run_blocking_json(move || store.compact()).await
}

async fn handle_get_extractor(State(state): State<AppState>) -> Response {
    let store = Arc::clone(&state.store);
    run_blocking_json(move || store.extractor_info()).await
}

async fn handle_set_extractor(
    State(state): State<AppState>,
    Json(config): Json<ExtractorConfig>,
) -> Response {
    let (reply, rx) = oneshot::channel();
    if state
        .writer_tx
        .send(WriteCmd::SetExtractor { config, reply })
        .await
        .is_err()
    {
        return error_response(StatusCode::SERVICE_UNAVAILABLE, "writer actor closed");
    }
    match rx.await {
        Ok(Ok(info)) => Json(info).into_response(),
        Ok(Err(e)) => map_core_err(e),
        Err(_) => error_response(StatusCode::INTERNAL_SERVER_ERROR, "writer actor dropped reply"),
    }
}

#[derive(Deserialize)]
struct LineageQuery {
    bucket: Option<String>,
}

async fn handle_lineage(
    State(state): State<AppState>,
    AxumPath(memory_id): AxumPath<String>,
    Query(q): Query<LineageQuery>,
) -> Response {
    let store = Arc::clone(&state.store);
    run_blocking_json(move || store.get_lineage(q.bucket.as_deref(), &memory_id)).await
}

#[derive(Deserialize)]
struct ReplayDiffBody {
    baseline_epoch: u64,
    target_epoch: u64,
    #[serde(default)]
    bucket: Option<String>,
    #[serde(default)]
    suite: Option<Vec<ReplaySuiteEntry>>,
}

async fn handle_replay_diff(
    State(state): State<AppState>,
    Json(body): Json<ReplayDiffBody>,
) -> Response {
    let store = Arc::clone(&state.store);
    run_blocking_json(move || {
        store.replay_diff(
            body.baseline_epoch,
            body.target_epoch,
            body.bucket.as_deref(),
            body.suite.as_deref(),
        )
    })
    .await
}

fn split_version_subpath(rest: &str, suffix: &str) -> Option<(String, String)> {
    let without_suffix = rest.strip_suffix(suffix)?;
    let idx = without_suffix.rfind("/versions/")?;
    let key = &without_suffix[..idx];
    let version_id = &without_suffix[idx + "/versions/".len()..];
    if key.is_empty() || version_id.is_empty() || version_id.contains('/') {
        return None;
    }
    Some((key.to_string(), version_id.to_string()))
}

async fn run_blocking_json<F, T>(f: F) -> Response
where
    F: FnOnce() -> ruminex_core::Result<T> + Send + 'static,
    T: Serialize + Send + 'static,
{
    match tokio::task::spawn_blocking(f).await {
        Ok(Ok(val)) => Json(val).into_response(),
        Ok(Err(e)) => map_core_err(e),
        Err(e) => error_response(StatusCode::INTERNAL_SERVER_ERROR, &e.to_string()),
    }
}

fn map_core_err(err: RuminexError) -> Response {
    let status = match &err {
        RuminexError::NotFound(_) => StatusCode::NOT_FOUND,
        RuminexError::InvalidInput(_) => StatusCode::BAD_REQUEST,
        RuminexError::CorruptData(_) => StatusCode::INTERNAL_SERVER_ERROR,
        RuminexError::StoreAlreadyExists(_) => StatusCode::CONFLICT,
        _ => StatusCode::INTERNAL_SERVER_ERROR,
    };
    error_response(status, &err.to_string())
}

fn error_response(status: StatusCode, msg: &str) -> Response {
    (status, Json(serde_json::json!({ "error": msg }))).into_response()
}

// ---------------------------------------------------------------------------
// Local Filesystem Browser, Buckets, Data Sources, Shed Stale, Snapshot APIs
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct FsBrowseQuery {
    path: Option<String>,
}

#[derive(Serialize)]
struct FsBrowseEntry {
    name: String,
    path: String,
    is_dir: bool,
    size: u64,
    modified_ms: i64,
}

async fn handle_fs_browse(
    State(state): State<AppState>,
    Query(q): Query<FsBrowseQuery>,
) -> Response {
    if state.disable_fs_browse {
        return error_response(
            StatusCode::FORBIDDEN,
            "local filesystem browsing is disabled on this server (--disable-fs-browse)",
        );
    }

    let jail_root = state
        .fs_root
        .as_ref()
        .and_then(|r| r.canonicalize().ok().or_else(|| Some(r.clone())));

    let target = q
        .path
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| {
            if let Some(rest) = s.strip_prefix("~/") {
                if let Ok(home) = std::env::var("HOME") {
                    return std::path::PathBuf::from(home).join(rest);
                }
            } else if s == "~" {
                if let Ok(home) = std::env::var("HOME") {
                    return std::path::PathBuf::from(home);
                }
            }
            std::path::PathBuf::from(s)
        })
        .unwrap_or_else(|| {
            jail_root
                .clone()
                .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| std::path::PathBuf::from(".")))
        });

    match tokio::task::spawn_blocking(move || -> std::result::Result<serde_json::Value, (StatusCode, String)> {
        let canonical = target
            .canonicalize()
            .map_err(|e| (StatusCode::BAD_REQUEST, format!("cannot access {}: {e}", target.display())))?;
        if let Some(ref root) = jail_root {
            if !canonical.starts_with(root) {
                return Err((
                    StatusCode::FORBIDDEN,
                    format!("access denied: path outside allowed fs_root ({})", root.display()),
                ));
            }
        }
        if !canonical.is_dir() {
            return Err((StatusCode::BAD_REQUEST, format!("not a directory: {}", canonical.display())));
        }
        let parent = canonical
            .parent()
            .filter(|p| jail_root.as_ref().map_or(true, |r| p.starts_with(r)))
            .map(|p| p.to_string_lossy().to_string());
        let mut entries = Vec::new();
        let read_dir = std::fs::read_dir(&canonical)
            .map_err(|e| (StatusCode::BAD_REQUEST, format!("read_dir failed: {e}")))?;
        for item in read_dir.flatten() {
            let name = item.file_name().to_string_lossy().to_string();
            if name.starts_with('.') {
                continue;
            }
            let p = item.path();
            let Ok(meta) = item.metadata() else {
                continue;
            };
            let is_dir = meta.is_dir();
            if !is_dir && !meta.is_file() {
                continue;
            }
            let modified_ms = meta
                .modified()
                .ok()
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .map(|d| d.as_millis() as i64)
                .unwrap_or(0);
            entries.push(FsBrowseEntry {
                name,
                path: p.to_string_lossy().to_string(),
                is_dir,
                size: if is_dir { 0 } else { meta.len() },
                modified_ms,
            });
        }
        entries.sort_by(|a, b| {
            b.is_dir
                .cmp(&a.is_dir)
                .then_with(|| a.name.to_lowercase().cmp(&b.name.to_lowercase()))
        });
        let home = if jail_root.is_some() {
            jail_root.as_ref().map(|r| r.to_string_lossy().to_string())
        } else {
            std::env::var("HOME").ok()
        };
        let cwd = if jail_root.is_some() {
            jail_root.as_ref().map(|r| r.to_string_lossy().to_string())
        } else {
            std::env::current_dir()
                .ok()
                .map(|p| p.to_string_lossy().to_string())
        };
        Ok(serde_json::json!({
            "path": canonical.to_string_lossy().to_string(),
            "parent": parent,
            "home": home,
            "cwd": cwd,
            "entries": entries,
        }))
    })
    .await
    {
        Ok(Ok(val)) => Json(val).into_response(),
        Ok(Err((code, msg))) => error_response(code, &msg),
        Err(e) => error_response(StatusCode::INTERNAL_SERVER_ERROR, &e.to_string()),
    }
}

#[derive(Deserialize)]
struct CreateBucketBody {
    bucket: String,
}

async fn handle_create_bucket(
    State(state): State<AppState>,
    Json(body): Json<CreateBucketBody>,
) -> Response {
    let bucket = body.bucket.trim().to_string();
    let (reply, rx) = oneshot::channel();
    if state
        .writer_tx
        .send(WriteCmd::CreateBucket {
            bucket: bucket.clone(),
            reply,
        })
        .await
        .is_err()
    {
        return error_response(StatusCode::SERVICE_UNAVAILABLE, "writer actor closed");
    }
    match rx.await {
        Ok(Ok(created)) => (
            if created { StatusCode::CREATED } else { StatusCode::OK },
            Json(serde_json::json!({ "bucket": bucket, "created": created })),
        )
            .into_response(),
        Ok(Err(e)) => map_core_err(e),
        Err(_) => error_response(StatusCode::INTERNAL_SERVER_ERROR, "writer actor dropped reply"),
    }
}

#[derive(Deserialize)]
struct ListSourcesQuery {
    bucket: Option<String>,
}

async fn handle_list_sources(
    State(state): State<AppState>,
    Query(q): Query<ListSourcesQuery>,
) -> Response {
    let store = Arc::clone(&state.store);
    run_blocking_json(move || store.list_data_sources(q.bucket.as_deref())).await
}

async fn handle_create_source(
    State(state): State<AppState>,
    Json(req): Json<CreateDataSourceRequest>,
) -> Response {
    let bucket = req.bucket.clone();
    let name = req.name.clone().unwrap_or_else(|| req.source_uri.clone());
    let live_id = if req.sync_now {
        Some(state.start_active_job(
            JobKind::Ingest,
            &bucket,
            Some(req.source_uri.clone()),
            format!("Syncing source '{name}'…"),
        ))
    } else {
        None
    };
    let (reply, rx) = oneshot::channel();
    if state
        .writer_tx
        .send(WriteCmd::CreateDataSource { req, reply })
        .await
        .is_err()
    {
        if let Some(ref lid) = live_id {
            state.finish_active_job(lid, None);
        }
        return error_response(StatusCode::SERVICE_UNAVAILABLE, "writer actor closed");
    }
    match rx.await {
        Ok(Ok((source, job))) => {
            let _ = state.watch_reload_tx.send(());
            if let Some(ref lid) = live_id {
                state.finish_active_job(lid, job.as_ref());
            }
            if let Some(ref j) = job {
                state.emit_event(
                    "ingest",
                    &j.bucket,
                    format!("Source '{}': {}", source.name, j.summary),
                    serde_json::to_value(j).unwrap_or_default(),
                );
            }
            (
                StatusCode::CREATED,
                Json(serde_json::json!({ "source": source, "job": job })),
            )
                .into_response()
        }
        Ok(Err(e)) => {
            if let Some(ref lid) = live_id {
                state.finish_active_job(lid, None);
            }
            map_core_err(e)
        }
        Err(_) => {
            if let Some(ref lid) = live_id {
                state.finish_active_job(lid, None);
            }
            error_response(StatusCode::INTERNAL_SERVER_ERROR, "writer actor dropped reply")
        }
    }
}

async fn handle_update_source(
    State(state): State<AppState>,
    AxumPath(source_id): AxumPath<String>,
    Json(req): Json<UpdateDataSourceRequest>,
) -> Response {
    let (reply, rx) = oneshot::channel();
    if state
        .writer_tx
        .send(WriteCmd::UpdateDataSource {
            source_id,
            req,
            reply,
        })
        .await
        .is_err()
    {
        return error_response(StatusCode::SERVICE_UNAVAILABLE, "writer actor closed");
    }
    match rx.await {
        Ok(Ok(source)) => {
            let _ = state.watch_reload_tx.send(());
            Json(source).into_response()
        }
        Ok(Err(e)) => map_core_err(e),
        Err(_) => error_response(StatusCode::INTERNAL_SERVER_ERROR, "writer actor dropped reply"),
    }
}

async fn handle_delete_source(
    State(state): State<AppState>,
    AxumPath(source_id): AxumPath<String>,
) -> Response {
    let (reply, rx) = oneshot::channel();
    if state
        .writer_tx
        .send(WriteCmd::DeleteDataSource { source_id, reply })
        .await
        .is_err()
    {
        return error_response(StatusCode::SERVICE_UNAVAILABLE, "writer actor closed");
    }
    match rx.await {
        Ok(Ok(deleted)) => {
            let _ = state.watch_reload_tx.send(());
            Json(serde_json::json!({ "deleted": deleted })).into_response()
        }
        Ok(Err(e)) => map_core_err(e),
        Err(_) => error_response(StatusCode::INTERNAL_SERVER_ERROR, "writer actor dropped reply"),
    }
}

#[derive(Deserialize, Default)]
struct SyncSourceBody {
    #[serde(default)]
    force_reingest: bool,
}

async fn handle_sync_source(
    State(state): State<AppState>,
    AxumPath(source_id): AxumPath<String>,
    body: Option<Json<SyncSourceBody>>,
) -> Response {
    let force_reingest = body.map(|b| b.0.force_reingest).unwrap_or(false);
    let ds_info = state.store.get_data_source(&source_id).ok();
    let live_id = state.start_active_job(
        JobKind::Ingest,
        ds_info.as_ref().map(|d| d.bucket.as_str()).unwrap_or("default"),
        ds_info.as_ref().map(|d| d.source_uri.clone()),
        format!(
            "{} '{}'…",
            if force_reingest { "Force re-ingesting" } else { "Syncing" },
            ds_info.as_ref().map(|d| d.name.as_str()).unwrap_or(&source_id)
        ),
    );
    let (reply, rx) = oneshot::channel();
    if state
        .writer_tx
        .send(WriteCmd::SyncDataSource {
            source_id,
            force_reingest,
            reply,
        })
        .await
        .is_err()
    {
        state.finish_active_job(&live_id, None);
        return error_response(StatusCode::SERVICE_UNAVAILABLE, "writer actor closed");
    }
    match rx.await {
        Ok(Ok(job)) => {
            state.finish_active_job(&live_id, Some(&job));
            state.emit_event(
                "ingest",
                &job.bucket,
                format!("Synced source: {}", job.summary),
                serde_json::to_value(&job).unwrap_or_default(),
            );
            Json(job).into_response()
        }
        Ok(Err(e)) => {
            state.finish_active_job(&live_id, None);
            map_core_err(e)
        }
        Err(_) => {
            state.finish_active_job(&live_id, None);
            error_response(StatusCode::INTERNAL_SERVER_ERROR, "writer actor dropped reply")
        }
    }
}

#[derive(Deserialize)]
struct ResyncAllBody {
    #[serde(default = "default_bucket")]
    bucket: String,
    #[serde(default = "default_true")]
    force_reingest: bool,
}

async fn handle_resync_all_sources(
    State(state): State<AppState>,
    body: Option<Json<ResyncAllBody>>,
) -> Response {
    let req = body.map(|b| b.0).unwrap_or(ResyncAllBody {
        bucket: "default".to_string(),
        force_reingest: true,
    });
    let sources = match state.store.list_data_sources(Some(&req.bucket)) {
        Ok(list) => list,
        Err(e) => return map_core_err(e),
    };
    let mut jobs = Vec::with_capacity(sources.len());
    for ds in &sources {
        let live_id = state.start_active_job(
            JobKind::Ingest,
            &ds.bucket,
            Some(ds.source_uri.clone()),
            format!(
                "{} '{}'…",
                if req.force_reingest { "Force re-ingesting" } else { "Syncing" },
                ds.name
            ),
        );
        let (reply, rx) = oneshot::channel();
        if state
            .writer_tx
            .send(WriteCmd::SyncDataSource {
                source_id: ds.source_id.clone(),
                force_reingest: req.force_reingest,
                reply,
            })
            .await
            .is_err()
        {
            state.finish_active_job(&live_id, None);
            return error_response(StatusCode::SERVICE_UNAVAILABLE, "writer actor closed");
        }
        match rx.await {
            Ok(Ok(job)) => {
                state.finish_active_job(&live_id, Some(&job));
                state.emit_event(
                    "ingest",
                    &job.bucket,
                    format!("Re-ingested source '{}': {}", ds.name, job.summary),
                    serde_json::to_value(&job).unwrap_or_default(),
                );
                jobs.push(job);
            }
            Ok(Err(e)) => {
                state.finish_active_job(&live_id, None);
                return map_core_err(e);
            }
            Err(_) => {
                state.finish_active_job(&live_id, None);
                return error_response(StatusCode::INTERNAL_SERVER_ERROR, "writer actor dropped reply");
            }
        }
    }
    Json(serde_json::json!({
        "bucket": req.bucket,
        "force_reingest": req.force_reingest,
        "sources_synced": jobs.len(),
        "jobs": jobs
    }))
    .into_response()
}

async fn handle_shed_stale_memories(
    State(state): State<AppState>,
    AxumPath(bucket): AxumPath<String>,
) -> Response {
    let (reply, rx) = oneshot::channel();
    if state
        .writer_tx
        .send(WriteCmd::ShedStaleMemories { bucket, reply })
        .await
        .is_err()
    {
        return error_response(StatusCode::SERVICE_UNAVAILABLE, "writer actor closed");
    }
    match rx.await {
        Ok(Ok(report)) => Json(report).into_response(),
        Ok(Err(e)) => map_core_err(e),
        Err(_) => error_response(StatusCode::INTERNAL_SERVER_ERROR, "writer actor dropped reply"),
    }
}

async fn handle_export_snapshot(State(state): State<AppState>) -> Response {
    let store = Arc::clone(&state.store);
    match tokio::task::spawn_blocking(move || store.export_snapshot_bytes()).await {
        Ok(Ok((bytes, _summary))) => {
            let mut headers = HeaderMap::new();
            headers.insert(
                header::CONTENT_TYPE,
                HeaderValue::from_static("application/octet-stream"),
            );
            headers.insert(
                header::CONTENT_DISPOSITION,
                HeaderValue::from_static("attachment; filename=\"ruminex-backup.rmx\""),
            );
            (StatusCode::OK, headers, bytes).into_response()
        }
        Ok(Err(e)) => map_core_err(e),
        Err(e) => error_response(StatusCode::INTERNAL_SERVER_ERROR, &e.to_string()),
    }
}

async fn handle_import_snapshot(
    State(state): State<AppState>,
    body: axum::body::Bytes,
) -> Response {
    let (reply, rx) = oneshot::channel();
    if state
        .writer_tx
        .send(WriteCmd::ImportSnapshot {
            bytes: body.to_vec(),
            reply,
        })
        .await
        .is_err()
    {
        return error_response(StatusCode::SERVICE_UNAVAILABLE, "writer actor closed");
    }
    match rx.await {
        Ok(Ok(summary)) => {
            let _ = state.watch_reload_tx.send(());
            Json(summary).into_response()
        }
        Ok(Err(e)) => map_core_err(e),
        Err(_) => error_response(StatusCode::INTERNAL_SERVER_ERROR, "writer actor dropped reply"),
    }
}

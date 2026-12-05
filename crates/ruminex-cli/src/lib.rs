pub mod mcp;

use std::ffi::OsString;
use std::fs;
use std::io::{self, Write};
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use clap::{Parser, Subcommand, ValueEnum};
use globset::Glob;
use ruminex_core::{
    EmbedderConfig, MemoryStore, Metadata, ObjectVersion, RecallOptions, RuminationMode,
    RuminationOptions, SchemaFieldSpec, SchemaQueryOptions, SchemaRegistration, TierPolicy,
    DEFAULT_EMBEDDING_DIM,
};
use ruminex_server::{
    discover_running_server,
    proxy::{run_proxy_blocking, ProxyConfig},
    run_server_blocking, ServerConfig,
};
use walkdir::WalkDir;

#[derive(Debug, Parser)]
#[command(
    name = "ruminex",
    version,
    about = "Local-first, Rust-backed tiered agentic memory and hybrid retrieval engine"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliTierPolicy {
    #[value(name = "blended", alias = "b")]
    Blended,
    #[value(name = "derived_then_ingested")]
    DerivedThenIngested,
    #[value(name = "derived_only", alias = "derived", alias = "d")]
    DerivedOnly,
    #[value(name = "ingested_only", alias = "core", alias = "c")]
    IngestedOnly,
}

impl From<CliTierPolicy> for TierPolicy {
    fn from(v: CliTierPolicy) -> Self {
        match v {
            CliTierPolicy::Blended => TierPolicy::Blended,
            CliTierPolicy::DerivedThenIngested => TierPolicy::DerivedThenIngested,
            CliTierPolicy::DerivedOnly => TierPolicy::DerivedOnly,
            CliTierPolicy::IngestedOnly => TierPolicy::IngestedOnly,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliRuminationMode {
    #[value(name = "consolidate_and_prune")]
    ConsolidateAndPrune,
    #[value(name = "retire_stale")]
    RetireStale,
    #[value(name = "reembed")]
    Reembed,
}

impl From<CliRuminationMode> for RuminationMode {
    fn from(m: CliRuminationMode) -> Self {
        match m {
            CliRuminationMode::ConsolidateAndPrune => RuminationMode::ConsolidateAndPrune,
            CliRuminationMode::RetireStale => RuminationMode::RetireStale,
            CliRuminationMode::Reembed => RuminationMode::Reembed,
        }
    }
}

fn env_auth_token() -> Option<String> {
    std::env::var("RUMINEX_TOKEN")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

fn http_get_json<T: serde::de::DeserializeOwned>(
    base_url: &str,
    path: &str,
    token: Option<&str>,
) -> Result<T, String> {
    let url = format!("{}{}", base_url.trim_end_matches('/'), path);
    let mut req = ureq::get(&url).timeout(std::time::Duration::from_secs(60));
    if let Some(tok) = token {
        req = req.set("Authorization", &format!("Bearer {tok}"));
    }
    let resp = req.call().map_err(|e| format!("HTTP GET {url} failed: {e}"))?;
    resp.into_json::<T>()
        .map_err(|e| format!("invalid JSON from {url}: {e}"))
}

fn http_post_json<T: serde::de::DeserializeOwned>(
    base_url: &str,
    path: &str,
    body: serde_json::Value,
    token: Option<&str>,
) -> Result<T, String> {
    let url = format!("{}{}", base_url.trim_end_matches('/'), path);
    let mut req = ureq::post(&url)
        .set("Content-Type", "application/json")
        .timeout(std::time::Duration::from_secs(300));
    if let Some(tok) = token {
        req = req.set("Authorization", &format!("Bearer {tok}"));
    }
    let resp = req
        .send_json(body)
        .map_err(|e| format!("HTTP POST {url} failed: {e}"))?;
    resp.into_json::<T>()
        .map_err(|e| format!("invalid JSON from {url}: {e}"))
}

fn default_store_path() -> PathBuf {
    std::env::var("RUMINEX_STORE_PATH")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("./ruminex_store"))
}

fn display_abs_path(path: &Path) -> PathBuf {
    fs::canonicalize(path).unwrap_or_else(|_| {
        if path.is_absolute() {
            path.to_path_buf()
        } else {
            std::env::current_dir()
                .map(|cwd| cwd.join(path))
                .unwrap_or_else(|_| path.to_path_buf())
        }
    })
}

fn is_default_store_path(path: &Path) -> bool {
    path == Path::new("./ruminex_store") || path == Path::new("ruminex_store")
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Initialize a new ruminex store directory (default: ./ruminex_store)
    Init {
        #[arg(long, default_value_os_t = default_store_path())]
        path: PathBuf,
        #[arg(long)]
        json: bool,
    },
    /// Show store statistics, telemetry, and disk usage
    Stats {
        #[arg(long, default_value_os_t = default_store_path())]
        path: PathBuf,
        #[arg(long)]
        json: bool,
    },
    /// Verify CAS chunk blake3 checksums and manifest integrity
    Verify {
        #[arg(long, default_value_os_t = default_store_path())]
        path: PathBuf,
        #[arg(long)]
        json: bool,
    },
    /// Serve a local store over HTTP/JSON with Web UI, Docs, and live file watcher
    Serve {
        #[arg(long, default_value_os_t = default_store_path())]
        path: PathBuf,
        #[arg(long, default_value = "127.0.0.1:7420")]
        bind: SocketAddr,
        #[arg(long, default_value_t = 4)]
        workers: usize,
        #[arg(long)]
        token: Option<String>,
        #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
        ui: bool,
        /// Embedder provider: "local" (built-in default) or "openai" (OpenAI/Ollama/vLLM compatible)
        #[arg(long, default_value = "local")]
        embedder_provider: String,
        #[arg(long)]
        embedder_url: Option<String>,
        #[arg(long)]
        embedder_model: Option<String>,
        #[arg(long)]
        embedder_dim: Option<usize>,
        #[arg(long)]
        embedder_api_key: Option<String>,
        /// Restrict UI/API local folder browsing (`/v1/fs/browse`) to this root directory
        #[arg(long)]
        fs_root: Option<PathBuf>,
        /// Disable `/v1/fs/browse` completely (recommended for untrusted public hosts)
        #[arg(long, default_value_t = false)]
        disable_fs_browse: bool,
    },
    /// Run a native Model Context Protocol (MCP) JSON-RPC 2.0 server over stdio
    /// (automatically bridges to a running `ruminex serve` HTTP `/mcp` endpoint if `--url` is given or the local store is locked)
    Mcp {
        #[arg(long, default_value_os_t = default_store_path())]
        path: PathBuf,
        #[arg(long, default_value = "default")]
        bucket: String,
        /// Optional Streamable HTTP MCP server URL (e.g. http://127.0.0.1:7420/mcp)
        #[arg(long)]
        url: Option<String>,
        /// Optional Bearer token when bridging to an authenticated HTTP server
        #[arg(long)]
        token: Option<String>,
    },
    /// Run a drop-in OpenAI-compatible local memory proxy that auto-injects Ruminex memory
    Proxy {
        #[arg(long, default_value_os_t = default_store_path())]
        path: PathBuf,
        #[arg(long, default_value = "127.0.0.1:7421")]
        bind: SocketAddr,
        #[arg(long, default_value = "http://127.0.0.1:11434/v1")]
        upstream: String,
        #[arg(long, default_value = "default")]
        bucket: String,
        #[arg(long, default_value_t = 10)]
        top_k: usize,
        #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
        auto_ingest: bool,
    },
    /// Export a portable single-file .rmx snapshot with BLAKE3 integrity verification
    Snapshot {
        #[arg(long, default_value_os_t = default_store_path())]
        path: PathBuf,
        #[arg(long)]
        output: PathBuf,
        #[arg(long)]
        json: bool,
    },
    /// Restore a portable .rmx snapshot archive into a store
    Restore {
        #[arg(long, default_value_os_t = default_store_path())]
        path: PathBuf,
        #[arg(long)]
        input: PathBuf,
        #[arg(long)]
        json: bool,
    },
    /// Analyze CAS pack segment utilization and reclaimable bytes
    Compact {
        #[arg(long, default_value_os_t = default_store_path())]
        path: PathBuf,
        #[arg(long)]
        json: bool,
    },
    /// Ingest a folder or external storage URI (file://, s3://, gs://, az://) keeping files in place by default
    IngestFolder {
        /// Folder path or storage URI (e.g. ./docs, file:///abs/path, s3://bucket/prefix)
        source_uri: String,
        #[arg(long, default_value_os_t = default_store_path())]
        path: PathBuf,
        #[arg(long, default_value = "default")]
        bucket: String,
        /// Copy bytes into local CAS packs instead of referencing files in place
        #[arg(long)]
        copy: bool,
        #[arg(long = "include")]
        include_globs: Vec<String>,
        #[arg(long = "exclude")]
        exclude_globs: Vec<String>,
        #[arg(long)]
        json: bool,
    },
    /// List recorded background/ingest/distill/maintenance jobs
    Jobs {
        #[arg(long, default_value_os_t = default_store_path())]
        path: PathBuf,
        #[arg(long)]
        kind: Option<String>,
        #[arg(long, default_value_t = 20)]
        limit: usize,
        #[arg(long)]
        json: bool,
    },
    /// Ingest a file or directory of files into a bucket
    Put {
        #[arg(long, default_value_os_t = default_store_path())]
        path: PathBuf,
        #[arg(long, default_value = "default")]
        bucket: String,
        #[arg(long)]
        input: PathBuf,
        #[arg(long)]
        key: Option<String>,
        #[arg(long)]
        glob: Option<String>,
        #[arg(long = "meta", value_name = "KEY=VALUE")]
        metadata: Vec<String>,
        #[arg(long)]
        no_index: bool,
        #[arg(long)]
        json: bool,
    },
    /// Fetch raw object bytes from CAS to stdout or an output file
    Get {
        #[arg(long, default_value_os_t = default_store_path())]
        path: PathBuf,
        #[arg(long, default_value = "default")]
        bucket: String,
        #[arg(long)]
        key: String,
        #[arg(long)]
        version: Option<String>,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Soft-delete an object's latest pointer and mark dependent Tier 1 memories stale
    Delete {
        #[arg(long, default_value_os_t = default_store_path())]
        path: PathBuf,
        #[arg(long, default_value = "default")]
        bucket: String,
        #[arg(long)]
        key: String,
        #[arg(long)]
        json: bool,
    },
    /// Inspect ingest/index status for an object version
    Status {
        #[arg(long, default_value_os_t = default_store_path())]
        path: PathBuf,
        #[arg(long, default_value = "default")]
        bucket: String,
        #[arg(long)]
        key: String,
        #[arg(long)]
        version: Option<String>,
        #[arg(long)]
        json: bool,
    },
    /// List extracted spans and exact SourceRef offsets for an object version
    Spans {
        #[arg(long, default_value_os_t = default_store_path())]
        path: PathBuf,
        #[arg(long, default_value = "default")]
        bucket: String,
        #[arg(long)]
        key: String,
        #[arg(long)]
        version: Option<String>,
        #[arg(long)]
        json: bool,
    },
    /// Index any pending versions in the store
    IndexPending {
        #[arg(long, default_value_os_t = default_store_path())]
        path: PathBuf,
        #[arg(long)]
        bucket: Option<String>,
        #[arg(long)]
        json: bool,
    },
    /// Execute tiered hybrid search / recall
    #[command(visible_alias = "search")]
    Recall {
        #[arg(long, default_value_os_t = default_store_path())]
        path: PathBuf,
        #[arg(long, default_value = "default")]
        bucket: String,
        query: String,
        #[arg(long, value_enum, default_value_t = CliTierPolicy::Blended)]
        tier: CliTierPolicy,
        #[arg(long = "filter", value_name = "KEY=VALUE")]
        filters: Vec<String>,
        #[arg(long, default_value_t = 10)]
        top_k: usize,
        #[arg(long, default_value_t = 0.75)]
        min_confidence: f32,
        #[arg(long)]
        hydrate: bool,
        #[arg(long)]
        exact: bool,
        #[arg(long)]
        log_replay: bool,
        #[arg(long)]
        epoch: Option<u64>,
        #[arg(long)]
        json: bool,
    },
    /// Manage late-binding schema definitions
    Schema {
        #[command(subcommand)]
        action: SchemaCommands,
    },
    /// Execute schema-on-read projection/validation over ingested spans
    Project {
        #[arg(long, default_value_os_t = default_store_path())]
        path: PathBuf,
        #[arg(long, default_value = "default")]
        bucket: String,
        #[arg(long)]
        schema: String,
        #[arg(long = "schema-version")]
        schema_version: String,
        query: String,
        #[arg(long)]
        strict: bool,
        #[arg(long = "filter", value_name = "KEY=VALUE")]
        filters: Vec<String>,
        #[arg(long, default_value_t = 10)]
        top_k: usize,
        #[arg(long)]
        json: bool,
    },
    /// Run a rumination pass (consolidation, routing cluster update, retirement, or reembed)
    Ruminate {
        #[arg(long, default_value_os_t = default_store_path())]
        path: PathBuf,
        #[arg(long, default_value = "default")]
        bucket: String,
        #[arg(long, value_enum)]
        mode: Option<CliRuminationMode>,
        #[arg(long)]
        consolidate: bool,
        #[arg(long)]
        prune: bool,
        #[arg(long = "retire-unused")]
        retire_unused: bool,
        #[arg(long, default_value_t = 250)]
        max_candidates: usize,
        #[arg(long = "min-hits", default_value_t = 2)]
        min_hits: u64,
        #[arg(long = "miss-threshold", default_value_t = 3)]
        miss_threshold: u64,
        #[arg(long)]
        json: bool,
    },
    /// List Tier 2 hot spans queued as consolidation candidates
    Candidates {
        #[arg(long, default_value_os_t = default_store_path())]
        path: PathBuf,
        #[arg(long, default_value = "default")]
        bucket: String,
        #[arg(long, default_value_t = 50)]
        limit: usize,
        #[arg(long)]
        json: bool,
    },
    /// Retire a Tier 1 derived memory
    Retire {
        #[arg(long, default_value_os_t = default_store_path())]
        path: PathBuf,
        #[arg(long, default_value = "default")]
        bucket: String,
        #[arg(long = "memory-id")]
        memory_id: String,
        #[arg(long)]
        json: bool,
    },
    /// Inspect DERIVED_FROM, CO_OCCURS_IN_QUERY, and SUPERSEDED_BY lineage for a memory
    Lineage {
        #[arg(long, default_value_os_t = default_store_path())]
        path: PathBuf,
        #[arg(long)]
        bucket: Option<String>,
        #[arg(long = "memory-id")]
        memory_id: String,
        #[arg(long)]
        json: bool,
    },
    /// Replay query suites and evaluate before/after epoch diffs
    Replay {
        #[command(subcommand)]
        action: ReplayCommands,
    },
}

#[derive(Debug, Subcommand)]
enum SchemaCommands {
    /// Register a versioned schema definition from a JSON file
    Register {
        #[arg(long, default_value_os_t = default_store_path())]
        path: PathBuf,
        #[arg(long, default_value = "default")]
        bucket: String,
        #[arg(long)]
        name: String,
        #[arg(long = "schema-version")]
        schema_version: String,
        #[arg(long)]
        file: PathBuf,
        #[arg(long)]
        description: Option<String>,
        #[arg(long)]
        json: bool,
    },
}

#[derive(Debug, Subcommand)]
enum ReplayCommands {
    /// Export recorded query traces to a JSONL replay suite
    Record {
        #[arg(long, default_value_os_t = default_store_path())]
        path: PathBuf,
        #[arg(long)]
        bucket: Option<String>,
        #[arg(long)]
        suite: PathBuf,
        #[arg(long)]
        json: bool,
    },
    /// Run a JSONL replay suite deterministically against a specific epoch
    Run {
        #[arg(long, default_value_os_t = default_store_path())]
        path: PathBuf,
        #[arg(long)]
        suite: PathBuf,
        #[arg(long)]
        epoch: u64,
        #[arg(long)]
        json: bool,
    },
    /// Compare replay metrics and rank/citation diffs between two epochs
    Diff {
        #[arg(long, default_value_os_t = default_store_path())]
        path: PathBuf,
        #[arg(long)]
        bucket: Option<String>,
        #[arg(long)]
        suite: Option<PathBuf>,
        #[arg(long = "from-epoch")]
        from_epoch: u64,
        #[arg(long = "to-epoch")]
        to_epoch: u64,
        #[arg(long)]
        json: bool,
    },
}

/// Runs the CLI from an argument iterator, returning a process exit code.
/// Writes data strictly to stdout and errors to stderr.
pub fn run_from_args<I, T>(args: I) -> i32
where
    I: IntoIterator<Item = T>,
    T: Into<OsString> + Clone,
{
    let cli = match Cli::try_parse_from(args) {
        Ok(c) => c,
        Err(err) => {
            let code = err.exit_code();
            let _ = err.print();
            return code;
        }
    };

    match execute(cli) {
        Ok(()) => 0,
        Err(err) => {
            eprintln!("error: {err}");
            1
        }
    }
}

fn execute(cli: Cli) -> Result<(), String> {
    match cli.command {
        Commands::Init { path, json } => {
            let (store, created) = if path.join("manifest.json").exists() {
                (MemoryStore::open(&path).map_err(|e| e.to_string())?, false)
            } else {
                (MemoryStore::init(&path).map_err(|e| e.to_string())?, true)
            };
            let stats = store.stats().map_err(|e| e.to_string())?;
            if json {
                print_json(&stats)?;
            } else {
                let abs = display_abs_path(&path);
                let abs_str = abs.display().to_string();
                let serve_cmd = if is_default_store_path(&path) {
                    "ruminex serve".to_string()
                } else {
                    format!("ruminex serve --path {}", path.display())
                };
                let ingest_cmd = if is_default_store_path(&path) {
                    "ruminex ingest-folder ./docs".to_string()
                } else {
                    format!("ruminex ingest-folder ./docs --path {}", path.display())
                };
                let status_label = if created {
                    "Initialized new store"
                } else {
                    "Store already initialized"
                };
                println!();
                println!("╭──────────────────────────────────────────────────────────────────╮");
                println!("│  Ruminex v{:<54} │", env!("CARGO_PKG_VERSION"));
                println!("╰──────────────────────────────────────────────────────────────────╯");
                println!("  Status       {status_label}");
                println!("  Store        {abs_str}");
                println!(
                    "  Store ID     {} (epoch {}, embedder {})",
                    stats.store_id, stats.current_epoch, stats.embedder_name
                );
                println!();
                println!("  1. Start the server (Web UI + Docs + REST API + Live Watcher):");
                println!("     {serve_cmd}");
                println!();
                println!("  2. Endpoints (once `ruminex serve` is running):");
                println!("     Web UI       http://127.0.0.1:7420");
                println!("     Docs         http://127.0.0.1:7420/docs");
                println!("     HTTP API     http://127.0.0.1:7420/v1  (OpenAPI: /openapi.json)");
                println!("     MCP (HTTP)   http://127.0.0.1:7420/mcp");
                println!("     Events SSE   http://127.0.0.1:7420/v1/events");
                println!("     Health       http://127.0.0.1:7420/health");
                println!();
                println!("  3. Ingest a local folder (PDF, DOCX, XLSX, MD, code, images):");
                println!("     {ingest_cmd}");
                println!();
                println!("  4. Connect MCP (Claude Desktop / Cursor / Windsurf):");
                println!("     ruminex mcp --path {abs_str}");
                println!();
                println!("     {{");
                println!("       \"mcpServers\": {{");
                println!("         \"ruminex\": {{");
                println!("           \"command\": \"ruminex\",");
                println!(
                    "           \"args\": [\"mcp\", \"--path\", \"{}\"]",
                    abs_str.replace('\\', "\\\\").replace('"', "\\\"")
                );
                println!("         }}");
                println!("       }}");
                println!("     }}");
                println!();
                println!("  5. OpenAI-compatible Memory Proxy:");
                println!("     ruminex proxy --upstream http://127.0.0.1:11434/v1");
                println!();
                println!("  6. Python SDK:");
                println!("     from ruminex import MemoryStore");
                println!("     store = MemoryStore.open({:?})", path.display().to_string());
                println!("     res = store.search(\"refund policy\")");
                println!();
            }
            Ok(())
        }
        Commands::Stats { path, json } => {
            let stats: ruminex_core::StoreStats = if let Some(srv) = discover_running_server(&path) {
                http_get_json(&srv.url, "/v1/stats", env_auth_token().as_deref())?
            } else {
                let store = MemoryStore::open(&path).map_err(|e| e.to_string())?;
                store.stats().map_err(|e| e.to_string())?
            };
            if json {
                print_json(&stats)?;
            } else {
                println!("store_id:         {}", stats.store_id);
                println!("format_version:   {}", stats.format_version);
                println!("current_epoch:    {}", stats.current_epoch);
                println!(
                    "embedder:         {} ({}d)",
                    stats.embedder_name, stats.embedding_dim
                );
                println!("buckets:          {}", stats.bucket_count);
                println!("objects:          {}", stats.object_count);
                println!("versions:         {}", stats.version_count);
                println!("spans:            {}", stats.span_count);
                println!("tier1_active:     {}", stats.tier1_active_count);
                println!("tier1_stale:      {}", stats.tier1_stale_count);
                println!("tier1_retired:    {}", stats.tier1_retired_count);
                println!("pending_index:    {}", stats.pending_index_count);
                println!("candidates:       {}", stats.candidate_queue_depth);
                println!(
                    "recalls:          {} (tier1={}, tier2={}, escalated={})",
                    stats.total_recalls, stats.tier1_hits, stats.tier2_hits, stats.escalations
                );
                println!("unique_chunks:    {}", stats.unique_chunk_count);
                println!("pack_segments:    {}", stats.pack_segment_count);
                println!("pack_bytes:       {}", stats.pack_bytes_on_disk);
                println!("catalog_bytes:    {}", stats.catalog_bytes_on_disk);
            }
            Ok(())
        }
        Commands::Verify { path, json } => {
            let report: ruminex_core::VerifyReport =
                if let Some(srv) = discover_running_server(&path) {
                    http_post_json(
                        &srv.url,
                        "/v1/verify",
                        serde_json::json!({}),
                        env_auth_token().as_deref(),
                    )?
                } else {
                    let store = MemoryStore::open(&path).map_err(|e| e.to_string())?;
                    store.verify().map_err(|e| e.to_string())?
                };
            if json {
                print_json(&report)?;
            } else {
                println!(
                    "verify: {} (segments={}, chunks={}, manifests={}, versions={}, bytes={})",
                    if report.ok { "OK" } else { "FAILED" },
                    report.segments_checked,
                    report.chunks_verified,
                    report.manifests_verified,
                    report.versions_checked,
                    report.bytes_verified
                );
                for err in &report.errors {
                    eprintln!("  - {err}");
                }
            }
            if !report.ok {
                return Err(format!(
                    "store verification failed with {} errors",
                    report.errors.len()
                ));
            }
            Ok(())
        }
        Commands::Serve {
            path,
            bind,
            workers,
            token,
            ui,
            embedder_provider,
            embedder_url,
            embedder_model,
            embedder_dim,
            embedder_api_key,
            fs_root,
            disable_fs_browse,
        } => {
            let store = match embedder_provider.to_ascii_lowercase().as_str() {
                "local" => {
                    if let Some(dim) = embedder_dim {
                        let emb = EmbedderConfig::Local { dim }
                            .build()
                            .map_err(|e| e.to_string())?;
                        MemoryStore::open_or_create_with_embedder(&path, emb)
                            .map_err(|e| e.to_string())?
                    } else {
                        MemoryStore::open_or_create(&path).map_err(|e| e.to_string())?
                    }
                }
                "openai" | "openai_compatible" | "ollama" => {
                    let base_url = embedder_url
                        .or_else(|| std::env::var("RUMINEX_EMBEDDER_URL").ok())
                        .unwrap_or_else(|| {
                            if embedder_provider.eq_ignore_ascii_case("ollama") {
                                "http://127.0.0.1:11434/v1".to_string()
                            } else {
                                "https://api.openai.com/v1".to_string()
                            }
                        });
                    let model = embedder_model
                        .or_else(|| std::env::var("RUMINEX_EMBEDDER_MODEL").ok())
                        .ok_or_else(|| {
                            "missing --embedder-model (or RUMINEX_EMBEDDER_MODEL)".to_string()
                        })?;
                    let api_key = embedder_api_key
                        .or_else(|| std::env::var("RUMINEX_EMBEDDER_API_KEY").ok())
                        .or_else(|| std::env::var("OPENAI_API_KEY").ok());
                    let emb = EmbedderConfig::OpenaiCompatible {
                        base_url,
                        model,
                        api_key,
                        dim: embedder_dim,
                    }
                    .build()
                    .map_err(|e| e.to_string())?;
                    MemoryStore::open_or_create_with_embedder(&path, emb)
                        .map_err(|e| e.to_string())?
                }
                other => {
                    return Err(format!(
                        "unsupported --embedder-provider '{other}' (expected local, openai, or ollama; default dim={DEFAULT_EMBEDDING_DIM})"
                    ));
                }
            };
            let fs_root = fs_root.or_else(|| {
                std::env::var("RUMINEX_FS_ROOT")
                    .ok()
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .map(PathBuf::from)
            });
            let disable_fs_browse = disable_fs_browse
                || std::env::var("RUMINEX_DISABLE_FS_BROWSE")
                    .ok()
                    .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
                    .unwrap_or(false);
            run_server_blocking(
                Arc::new(store),
                ServerConfig {
                    bind,
                    workers,
                    token,
                    enable_ui: ui,
                    fs_root,
                    disable_fs_browse,
                    store_path: Some(display_abs_path(&path)),
                },
            )
        }
        Commands::Mcp {
            path,
            bucket,
            url,
            token,
        } => {
            let effective_token = token.or_else(env_auth_token);
            if let Some(raw_url) = url {
                let target = if raw_url.contains("/mcp") {
                    raw_url
                } else {
                    format!("{}/mcp?bucket={}", raw_url.trim_end_matches('/'), bucket)
                };
                return mcp::run_mcp_http_bridge(&target, effective_token.as_deref());
            }
            // 1. Check `<store>/server.json` first: if `ruminex serve` is already running on ANY port
            //    for this exact store, transparently bridge stdio to its Streamable HTTP `/mcp` endpoint
            //    so MCP clients and the Web UI share the live store concurrently with zero lock contention!
            if let Some(srv) = discover_running_server(&path) {
                if srv.auth_required && effective_token.is_none() {
                    return Err(format!(
                        "store at {} is actively served by `ruminex serve` at {} with authentication enabled; pass --token <TOKEN> or set RUMINEX_TOKEN",
                        path.display(),
                        srv.url
                    ));
                }
                let target = format!("{}/mcp?bucket={bucket}", srv.url.trim_end_matches('/'));
                eprintln!(
                    "ruminex mcp: bridging stdio to running `ruminex serve` at {target}"
                );
                return mcp::run_mcp_http_bridge(&target, effective_token.as_deref());
            }
            // 2. Otherwise open the local store directly; if it hits a lock race, re-check `server.json`.
            match MemoryStore::open_or_create(&path) {
                Ok(store) => mcp::run_mcp_stdio(&store, &bucket),
                Err(open_err) => {
                    if let Some(srv) = discover_running_server(&path) {
                        let target = format!("{}/mcp?bucket={bucket}", srv.url.trim_end_matches('/'));
                        eprintln!(
                            "ruminex mcp: local store is active in `ruminex serve`; bridging stdio to {target}"
                        );
                        mcp::run_mcp_http_bridge(&target, effective_token.as_deref())
                    } else {
                        Err(format!(
                            "{open_err} (tip: if `ruminex serve` is running on this store, upgrade it or pass `--url http://127.0.0.1:<port>/mcp`)"
                        ))
                    }
                }
            }
        }
        Commands::Proxy {
            path,
            bind,
            upstream,
            bucket,
            top_k,
            auto_ingest,
        } => {
            let store = MemoryStore::open_or_create(&path).map_err(|e| e.to_string())?;
            run_proxy_blocking(
                Arc::new(store),
                ProxyConfig {
                    bind,
                    upstream,
                    bucket,
                    top_k,
                    auto_ingest,
                },
            )
        }
        Commands::Snapshot { path, output, json } => {
            let store = MemoryStore::open(&path).map_err(|e| e.to_string())?;
            let summary = store.export_snapshot(&output).map_err(|e| e.to_string())?;
            if json {
                print_json(&summary)?;
            } else {
                println!(
                    "Snapshot exported to {} (objects={}, memories={}, edges={}, bytes={})",
                    output.display(),
                    summary.objects,
                    summary.memories,
                    summary.edges,
                    summary.bytes
                );
            }
            Ok(())
        }
        Commands::Restore { path, input, json } => {
            let store = MemoryStore::open_or_create(&path).map_err(|e| e.to_string())?;
            let summary = store.import_snapshot(&input).map_err(|e| e.to_string())?;
            if json {
                print_json(&summary)?;
            } else {
                println!(
                    "Snapshot restored from {} (objects={}, memories={}, edges={})",
                    input.display(),
                    summary.objects,
                    summary.memories,
                    summary.edges
                );
            }
            Ok(())
        }
        Commands::Compact { path, json } => {
            let store = MemoryStore::open(&path).map_err(|e| e.to_string())?;
            let rep = store.compact().map_err(|e| e.to_string())?;
            if json {
                print_json(&rep)?;
            } else {
                println!(
                    "Compact report: segments={}, live_chunks={}, live_bytes={}, total_pack_bytes={}, reclaimable_bytes={}",
                    rep.pack_segments, rep.live_chunks, rep.live_bytes, rep.total_pack_bytes, rep.reclaimable_bytes
                );
            }
            Ok(())
        }
        Commands::IngestFolder {
            source_uri,
            path,
            bucket,
            copy,
            include_globs,
            exclude_globs,
            json,
        } => {
            let job: ruminex_core::JobRecord = if let Some(srv) = discover_running_server(&path) {
                let body = serde_json::json!({
                    "source_uri": source_uri,
                    "bucket": bucket,
                    "keep_in_place": !copy,
                    "include_globs": include_globs,
                    "exclude_globs": exclude_globs,
                    "index_now": true,
                    "extract_archives": true,
                    "enable_vision_ocr": true,
                });
                http_post_json(&srv.url, "/v1/jobs/ingest", body, env_auth_token().as_deref())?
            } else {
                let store = MemoryStore::open_or_create(&path).map_err(|e| e.to_string())?;
                store
                    .ingest_source(ruminex_core::IngestSourceRequest {
                        source_uri,
                        bucket,
                        source_id: None,
                        selected_paths: Vec::new(),
                        keep_in_place: !copy,
                        include_globs,
                        exclude_globs,
                        metadata: std::collections::BTreeMap::new(),
                        index_now: true,
                        max_file_bytes: None,
                        extract_archives: true,
                        enable_vision_ocr: true,
                        force_reingest: false,
                    })
                    .map_err(|e| e.to_string())?
            };
            if json {
                print_json(&job)?;
            } else {
                println!("Job {} [{:?}] — {}", job.job_id, job.status, job.summary);
                for item in &job.items {
                    if let Some(ref err) = item.error {
                        println!("  ✕ {} — {}", item.key, err);
                    }
                }
            }
            Ok(())
        }
        Commands::Jobs {
            path,
            kind,
            limit,
            json,
        } => {
            let jobs: Vec<ruminex_core::JobRecord> = if let Some(srv) = discover_running_server(&path) {
                let mut qs = format!("/v1/jobs?limit={limit}");
                if let Some(ref k) = kind {
                    qs.push_str(&format!("&kind={k}"));
                }
                http_get_json(&srv.url, &qs, env_auth_token().as_deref())?
            } else {
                let store = MemoryStore::open(&path).map_err(|e| e.to_string())?;
                let parsed = match kind.as_deref() {
                    Some("ingest") => Some(ruminex_core::JobKind::Ingest),
                    Some("distill") => Some(ruminex_core::JobKind::Distill),
                    Some("verify") => Some(ruminex_core::JobKind::Verify),
                    Some("compact") => Some(ruminex_core::JobKind::Compact),
                    Some("reembed") => Some(ruminex_core::JobKind::Reembed),
                    _ => None,
                };
                store.list_jobs(parsed, limit).map_err(|e| e.to_string())?
            };
            if json {
                print_json(&jobs)?;
            } else if jobs.is_empty() {
                println!("No jobs recorded yet.");
            } else {
                for j in jobs {
                    println!(
                        "{}  [{:?}/{:?}]  {:.1}ms  {}",
                        j.job_id, j.kind, j.status, j.duration_ms, j.summary
                    );
                }
            }
            Ok(())
        }
        Commands::Put {
            path,
            bucket,
            input,
            key,
            glob,
            metadata,
            no_index,
            json,
        } => {
            let store = MemoryStore::open(&path).map_err(|e| e.to_string())?;
            let meta = parse_kv_pairs(&metadata)?;
            let index_now = !no_index;
            let mut results: Vec<ObjectVersion> = Vec::new();

            if input.is_file() {
                let data = fs::read(&input)
                    .map_err(|e| format!("failed to read {}: {e}", input.display()))?;
                let obj_key = match key {
                    Some(k) => k,
                    None => input
                        .file_name()
                        .and_then(|n| n.to_str())
                        .ok_or_else(|| "could not infer object key from file path".to_string())?
                        .to_string(),
                };
                let ver = store
                    .put_object(&bucket, &obj_key, &data, meta, index_now)
                    .map_err(|e| e.to_string())?;
                results.push(ver);
            } else if input.is_dir() {
                let matcher = match glob {
                    Some(pat) => Some(
                        Glob::new(&pat)
                            .map_err(|e| format!("invalid glob pattern '{pat}': {e}"))?
                            .compile_matcher(),
                    ),
                    None => None,
                };
                let mut files: Vec<PathBuf> = WalkDir::new(&input)
                    .into_iter()
                    .filter_map(|e| e.ok())
                    .filter(|e| e.file_type().is_file())
                    .map(|e| e.into_path())
                    .collect();
                files.sort();

                for file_path in files {
                    let rel = file_path.strip_prefix(&input).unwrap_or(&file_path);
                    let rel_str = path_to_posix(rel);
                    if let Some(ref m) = matcher {
                        if !m.is_match(&rel_str) {
                            continue;
                        }
                    }
                    let obj_key = match &key {
                        Some(prefix) => format!("{}/{}", prefix.trim_end_matches('/'), rel_str),
                        None => rel_str,
                    };
                    let data = fs::read(&file_path)
                        .map_err(|e| format!("failed to read {}: {e}", file_path.display()))?;
                    let ver = store
                        .put_object(&bucket, &obj_key, &data, meta.clone(), index_now)
                        .map_err(|e| e.to_string())?;
                    results.push(ver);
                }
            } else {
                return Err(format!("input path does not exist: {}", input.display()));
            }

            if json {
                if results.len() == 1 && input.is_file() {
                    print_json(&results[0])?;
                } else {
                    print_json(&results)?;
                }
            } else {
                for ver in &results {
                    println!(
                        "{}/{} version={} status={} spans={} bytes={}",
                        ver.bucket,
                        ver.key,
                        ver.version_id,
                        ver.index_status,
                        ver.span_count,
                        ver.byte_len
                    );
                }
            }
            Ok(())
        }
        Commands::Get {
            path,
            bucket,
            key,
            version,
            output,
        } => {
            let store = MemoryStore::open(&path).map_err(|e| e.to_string())?;
            let (_, bytes) = store
                .get_object(&bucket, &key, version.as_deref())
                .map_err(|e| e.to_string())?;
            if let Some(out_path) = output {
                fs::write(&out_path, &bytes)
                    .map_err(|e| format!("failed to write {}: {e}", out_path.display()))?;
            } else {
                let mut stdout = io::stdout().lock();
                stdout
                    .write_all(&bytes)
                    .map_err(|e| format!("failed to write stdout: {e}"))?;
            }
            Ok(())
        }
        Commands::Delete {
            path,
            bucket,
            key,
            json,
        } => {
            let store = MemoryStore::open(&path).map_err(|e| e.to_string())?;
            let (deleted_version_id, stale_marked) = store
                .delete_object(&bucket, &key)
                .map_err(|e| e.to_string())?;
            if json {
                print_json(&serde_json::json!({
                    "bucket": bucket,
                    "key": key,
                    "deleted_version_id": deleted_version_id,
                    "stale_memories_marked": stale_marked
                }))?;
            } else {
                println!(
                    "Deleted {bucket}/{key} (version={deleted_version_id}, stale_memories_marked={stale_marked})"
                );
            }
            Ok(())
        }
        Commands::Status {
            path,
            bucket,
            key,
            version,
            json,
        } => {
            let store = MemoryStore::open(&path).map_err(|e| e.to_string())?;
            let info = store
                .get_index_status(&bucket, &key, version.as_deref())
                .map_err(|e| e.to_string())?;
            if json {
                print_json(&info)?;
            } else {
                println!(
                    "{}/{} version={} status={} spans={} manifest={}",
                    info.bucket,
                    info.key,
                    info.version_id,
                    info.index_status,
                    info.span_count,
                    info.manifest_hash
                );
                if let Some(err) = info.error {
                    println!("detail: {err}");
                }
            }
            Ok(())
        }
        Commands::Spans {
            path,
            bucket,
            key,
            version,
            json,
        } => {
            let store = MemoryStore::open(&path).map_err(|e| e.to_string())?;
            let spans = store
                .get_spans(&bucket, &key, version.as_deref())
                .map_err(|e| e.to_string())?;
            if json {
                print_json(&spans)?;
            } else {
                for sp in &spans {
                    println!(
                        "[{}] {} bytes={}..{} chars={}..{} {}",
                        sp.ordinal,
                        sp.span_id,
                        sp.source_ref.byte_start,
                        sp.source_ref.byte_end,
                        sp.source_ref.char_start,
                        sp.source_ref.char_end,
                        sp.preview
                    );
                }
            }
            Ok(())
        }
        Commands::IndexPending { path, bucket, json } => {
            let store = MemoryStore::open(&path).map_err(|e| e.to_string())?;
            let indexed = store
                .index_pending(bucket.as_deref())
                .map_err(|e| e.to_string())?;
            if json {
                print_json(&serde_json::json!({ "indexed": indexed }))?;
            } else {
                println!("Indexed {indexed} pending version(s).");
            }
            Ok(())
        }
        Commands::Recall {
            path,
            bucket,
            query,
            tier,
            filters,
            top_k,
            min_confidence,
            hydrate,
            exact,
            log_replay,
            epoch,
            json,
        } => {
            let filter_map = parse_kv_pairs(&filters)?;
            let tier_policy: TierPolicy = tier.into();
            let resp: ruminex_core::RecallResponse = if let Some(srv) = discover_running_server(&path) {
                let body = serde_json::json!({
                    "query": query,
                    "bucket": bucket,
                    "filters": filter_map,
                    "tier_policy": tier_policy,
                    "min_confidence": min_confidence,
                    "top_k": top_k,
                    "exact": exact,
                    "hydrate_evidence": hydrate,
                    "log_replay": log_replay,
                    "at_epoch": epoch,
                });
                http_post_json(&srv.url, "/v1/recall", body, env_auth_token().as_deref())?
            } else {
                let store = MemoryStore::open(&path).map_err(|e| e.to_string())?;
                store
                    .recall(RecallOptions {
                        query,
                        bucket,
                        filters: filter_map,
                        tier_policy,
                        min_confidence,
                        top_k,
                        exact,
                        hydrate_evidence: hydrate,
                        log_replay,
                        at_epoch: epoch,
                        as_of_ms: None,
                    })
                    .map_err(|e| e.to_string())?
            };

            if json {
                print_json(&resp)?;
            } else {
                println!(
                    "tier={} epoch={} escalated={} scanned={} pruned={} latency_ms={:.2} hits={}",
                    resp.served_tier.as_str(),
                    resp.epoch,
                    resp.escalated,
                    resp.candidates_scanned,
                    resp.candidates_pruned,
                    resp.latency_ms,
                    resp.hits.len()
                );
                for (i, hit) in resp.hits.iter().enumerate() {
                    let src = hit
                        .source_refs
                        .first()
                        .map(|r| {
                            format!(
                                "{}/{}@{}[{}:{}]",
                                r.bucket, r.key, r.version_id, r.byte_start, r.byte_end
                            )
                        })
                        .unwrap_or_default();
                    println!(
                        "{}. [{}] tier={} score={:.4} conf={:.4} {}",
                        i + 1,
                        hit.id,
                        hit.tier.as_str(),
                        hit.score,
                        hit.confidence,
                        src
                    );
                    println!("   {}", hit.text.replace('\n', " "));
                }
            }
            Ok(())
        }
        Commands::Schema { action } => match action {
            SchemaCommands::Register {
                path,
                bucket,
                name,
                schema_version,
                file,
                description,
                json,
            } => {
                let store = MemoryStore::open(&path).map_err(|e| e.to_string())?;
                let raw = fs::read_to_string(&file)
                    .map_err(|e| format!("failed to read {}: {e}", file.display()))?;
                let fields: Vec<SchemaFieldSpec> = serde_json::from_str(&raw)
                    .map_err(|e| format!("invalid schema fields json: {e}"))?;
                let def = store
                    .register_schema(SchemaRegistration {
                        bucket,
                        name,
                        version: schema_version,
                        fields,
                        description,
                    })
                    .map_err(|e| e.to_string())?;
                if json {
                    print_json(&def)?;
                } else {
                    println!(
                        "Registered schema {}/{}@{} (hash={}, fields={})",
                        def.bucket,
                        def.name,
                        def.version,
                        def.schema_hash,
                        def.fields.len()
                    );
                }
                Ok(())
            }
        },
        Commands::Project {
            path,
            bucket,
            schema,
            schema_version,
            query,
            strict,
            filters,
            top_k,
            json,
        } => {
            let store = MemoryStore::open(&path).map_err(|e| e.to_string())?;
            let filter_map = parse_kv_pairs(&filters)?;
            let res = store
                .query_with_schema(SchemaQueryOptions {
                    query,
                    bucket,
                    schema_name: schema,
                    schema_version,
                    strict,
                    filters: filter_map,
                    top_k,
                })
                .map_err(|e| e.to_string())?;
            if json {
                print_json(&res)?;
            } else {
                println!(
                    "schema={}@{} rows={} cache_hits={} cache_misses={} latency_ms={:.2}",
                    res.schema_name,
                    res.schema_version,
                    res.rows.len(),
                    res.cache_hits,
                    res.cache_misses,
                    res.latency_ms
                );
                for (i, row) in res.rows.iter().enumerate() {
                    println!(
                        "{}. {}/{}@{} valid={} cache_hit={} fields={}",
                        i + 1,
                        row.source_ref.bucket,
                        row.key,
                        row.version_id,
                        row.valid,
                        row.cache_hit,
                        serde_json::to_string(&row.fields).unwrap_or_default()
                    );
                }
            }
            Ok(())
        }
        Commands::Ruminate {
            path,
            bucket,
            mode,
            consolidate,
            prune,
            retire_unused,
            max_candidates,
            min_hits,
            miss_threshold,
            json,
        } => {
            let store = MemoryStore::open(&path).map_err(|e| e.to_string())?;
            let resolved_mode = match mode {
                Some(m) => m.into(),
                None if retire_unused && !consolidate && !prune => RuminationMode::RetireStale,
                None => RuminationMode::ConsolidateAndPrune,
            };
            let run = store
                .ruminate(RuminationOptions {
                    bucket,
                    mode: resolved_mode,
                    max_candidates,
                    min_hits_to_consolidate: min_hits,
                    retire_miss_threshold: miss_threshold,
                    retire_unused,
                })
                .map_err(|e| e.to_string())?;
            if json {
                print_json(&run)?;
            } else {
                println!(
                    "Rumination epoch {} -> {} (mode={}, consolidated={}, retired={}, clusters={}, reembedded={})",
                    run.parent_epoch,
                    run.epoch,
                    run.mode.as_str(),
                    run.consolidated_memories,
                    run.retired_memories,
                    run.clusters_updated,
                    run.reembedded_count
                );
            }
            Ok(())
        }
        Commands::Candidates {
            path,
            bucket,
            limit,
            json,
        } => {
            let store = MemoryStore::open(&path).map_err(|e| e.to_string())?;
            let cands = store
                .list_candidates(&bucket, limit)
                .map_err(|e| e.to_string())?;
            if json {
                print_json(&cands)?;
            } else {
                for c in &cands {
                    let src = c
                        .source_ref
                        .as_ref()
                        .map(|r| format!("{}[{}:{}]", r.key, r.byte_start, r.byte_end))
                        .unwrap_or_default();
                    println!("{} hits={} {}", c.span_id, c.hit_count, src);
                }
            }
            Ok(())
        }
        Commands::Retire {
            path,
            bucket,
            memory_id,
            json,
        } => {
            let store = MemoryStore::open(&path).map_err(|e| e.to_string())?;
            let mem = store
                .retire_memory(&bucket, &memory_id)
                .map_err(|e| e.to_string())?;
            if json {
                print_json(&mem)?;
            } else {
                println!(
                    "Retired memory {}/{} at epoch {:?}",
                    mem.bucket, mem.memory_id, mem.retired_epoch
                );
            }
            Ok(())
        }
        Commands::Lineage {
            path,
            bucket,
            memory_id,
            json,
        } => {
            let store = MemoryStore::open(&path).map_err(|e| e.to_string())?;
            let view = store
                .get_lineage(bucket.as_deref(), &memory_id)
                .map_err(|e| e.to_string())?;
            if json {
                print_json(&view)?;
            } else {
                println!(
                    "memory={} bucket={} stale={} retired={} derived_from={} co_occurs={} superseded_by={}",
                    view.memory_id,
                    view.bucket,
                    view.stale,
                    view.retired,
                    view.derived_from.len(),
                    view.co_occurs_in_query.len(),
                    view.superseded_by.len()
                );
                for sr in &view.source_refs {
                    println!(
                        "  DERIVED_FROM {}/{}@{} span={} bytes={}..{}",
                        sr.bucket, sr.key, sr.version_id, sr.span_id, sr.byte_start, sr.byte_end
                    );
                }
            }
            Ok(())
        }
        Commands::Replay { action } => match action {
            ReplayCommands::Record {
                path,
                bucket,
                suite,
                json,
            } => {
                let store = MemoryStore::open(&path).map_err(|e| e.to_string())?;
                let count = store
                    .record_replay_suite(bucket.as_deref(), &suite)
                    .map_err(|e| e.to_string())?;
                if json {
                    print_json(&serde_json::json!({
                        "recorded": count,
                        "suite": suite.display().to_string()
                    }))?;
                } else {
                    println!("Recorded {count} replay query entries to {}", suite.display());
                }
                Ok(())
            }
            ReplayCommands::Run {
                path,
                suite,
                epoch,
                json,
            } => {
                let store = MemoryStore::open(&path).map_err(|e| e.to_string())?;
                let entries =
                    MemoryStore::load_replay_suite(&suite).map_err(|e| e.to_string())?;
                let report = store
                    .replay_run(&entries, epoch)
                    .map_err(|e| e.to_string())?;
                if json {
                    print_json(&report)?;
                } else {
                    println!(
                        "epoch={} queries={} hit_rate={:.2} tier1_rate={:.2} escalation_rate={:.2} pruned={} p95_ms={:.2}",
                        report.epoch,
                        report.total_queries,
                        report.hit_rate,
                        report.tier1_hit_rate,
                        report.escalation_rate,
                        report.total_pruned_candidates,
                        report.p95_latency_ms
                    );
                }
                Ok(())
            }
            ReplayCommands::Diff {
                path,
                bucket,
                suite,
                from_epoch,
                to_epoch,
                json,
            } => {
                let store = MemoryStore::open(&path).map_err(|e| e.to_string())?;
                let loaded = match suite {
                    Some(p) => Some(MemoryStore::load_replay_suite(&p).map_err(|e| e.to_string())?),
                    None => None,
                };
                let diff = store
                    .replay_diff(from_epoch, to_epoch, bucket.as_deref(), loaded.as_deref())
                    .map_err(|e| e.to_string())?;
                if json {
                    print_json(&diff)?;
                } else {
                    println!(
                        "replay diff epoch {} -> {} (queries={}, hit_rate={:.2}->{:.2}, escalation={:.2}->{:.2}, pruned={}->{}, citations_preserved={})",
                        diff.baseline_epoch,
                        diff.target_epoch,
                        diff.total_queries,
                        diff.baseline_hit_rate,
                        diff.target_hit_rate,
                        diff.baseline_escalation_rate,
                        diff.target_escalation_rate,
                        diff.baseline_pruned_candidates,
                        diff.target_pruned_candidates,
                        diff.all_citations_preserved
                    );
                }
                Ok(())
            }
        },
    }
}

fn parse_kv_pairs(pairs: &[String]) -> Result<Metadata, String> {
    let mut map = Metadata::new();
    for item in pairs {
        let Some((k, v)) = item.split_once('=') else {
            return Err(format!("expected KEY=VALUE format, got '{item}'"));
        };
        if k.is_empty() {
            return Err(format!("empty key in '{item}'"));
        }
        map.insert(k.to_string(), v.to_string());
    }
    Ok(map)
}

fn path_to_posix(p: &Path) -> String {
    p.components()
        .map(|c| c.as_os_str().to_string_lossy().into_owned())
        .collect::<Vec<_>>()
        .join("/")
}

fn print_json<T: serde::Serialize>(value: &T) -> Result<(), String> {
    let s = serde_json::to_string_pretty(value).map_err(|e| e.to_string())?;
    println!("{s}");
    Ok(())
}

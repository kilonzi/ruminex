use std::collections::BTreeMap;
use std::str::FromStr;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::{Result, RuminexError};

pub type Metadata = BTreeMap<String, String>;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IndexStatus {
    Pending,
    Indexed,
    Failed,
    Unsupported,
}

impl IndexStatus {
    pub fn as_str(&self) -> &'static str {
        match self {
            IndexStatus::Pending => "pending",
            IndexStatus::Indexed => "indexed",
            IndexStatus::Failed => "failed",
            IndexStatus::Unsupported => "unsupported",
        }
    }
}

impl std::fmt::Display for IndexStatus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TierPolicy {
    DerivedOnly,
    IngestedOnly,
    DerivedThenIngested,
    Blended,
}

impl Default for TierPolicy {
    fn default() -> Self {
        TierPolicy::DerivedThenIngested
    }
}

impl TierPolicy {
    pub fn as_str(&self) -> &'static str {
        match self {
            TierPolicy::DerivedOnly => "derived_only",
            TierPolicy::IngestedOnly => "ingested_only",
            TierPolicy::DerivedThenIngested => "derived_then_ingested",
            TierPolicy::Blended => "blended",
        }
    }
}

impl FromStr for TierPolicy {
    type Err = RuminexError;

    fn from_str(s: &str) -> Result<Self> {
        match s {
            "derived_only" | "derived" => Ok(TierPolicy::DerivedOnly),
            "ingested_only" | "core" => Ok(TierPolicy::IngestedOnly),
            "derived_then_ingested" => Ok(TierPolicy::DerivedThenIngested),
            "blended" => Ok(TierPolicy::Blended),
            other => Err(RuminexError::InvalidInput(format!(
                "invalid tier_policy '{other}'; expected one of: blended, derived_only (derived), ingested_only (core), derived_then_ingested"
            ))),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryTier {
    Derived,
    Ingested,
}

impl MemoryTier {
    pub fn as_str(&self) -> &'static str {
        match self {
            MemoryTier::Derived => "derived",
            MemoryTier::Ingested => "ingested",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RuminationMode {
    ConsolidateAndPrune,
    RetireStale,
    Reembed,
}

impl Default for RuminationMode {
    fn default() -> Self {
        RuminationMode::ConsolidateAndPrune
    }
}

impl RuminationMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            RuminationMode::ConsolidateAndPrune => "consolidate_and_prune",
            RuminationMode::RetireStale => "retire_stale",
            RuminationMode::Reembed => "reembed",
        }
    }
}

impl FromStr for RuminationMode {
    type Err = RuminexError;

    fn from_str(s: &str) -> Result<Self> {
        match s {
            "consolidate_and_prune" => Ok(RuminationMode::ConsolidateAndPrune),
            "retire_stale" => Ok(RuminationMode::RetireStale),
            "reembed" => Ok(RuminationMode::Reembed),
            other => Err(RuminexError::InvalidInput(format!(
                "invalid rumination mode '{other}'; expected consolidate_and_prune, retire_stale, or reembed"
            ))),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum EdgeKind {
    DerivedFrom,
    CoOccursInQuery,
    SupersededBy,
    RelatesTo,
    RefinedBy,
    Supersedes,
    Contradicts,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChunkRef {
    pub hash: String,
    pub byte_len: u32,
    pub offset: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ObjectManifest {
    pub schema_version: u32,
    pub bucket: String,
    pub key: String,
    pub version_id: String,
    pub content_hash: String,
    pub byte_len: u64,
    pub content_type: String,
    pub metadata: Metadata,
    pub chunks: Vec<ChunkRef>,
    pub created_at_ms: i64,
    pub ingested_epoch: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum StorageMode {
    #[default]
    Cas,
    Reference,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ObjectVersionRecord {
    pub bucket: String,
    pub key: String,
    pub version_id: String,
    pub manifest_hash: String,
    pub content_hash: String,
    pub byte_len: u64,
    pub content_type: String,
    pub metadata: Metadata,
    pub index_status: IndexStatus,
    pub index_error: Option<String>,
    pub span_count: usize,
    pub created_at_ms: i64,
    pub ingested_epoch: u64,
    pub superseded_epoch: Option<u64>,
    pub superseded_by: Option<String>,
    #[serde(default)]
    pub deleted_epoch: Option<u64>,
    #[serde(default)]
    pub source_uri: Option<String>,
    #[serde(default)]
    pub storage_mode: StorageMode,
    #[serde(default)]
    pub source_id: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ObjectVersion {
    pub bucket: String,
    pub key: String,
    pub version_id: String,
    pub manifest_hash: String,
    pub content_hash: String,
    pub byte_len: u64,
    pub content_type: String,
    pub index_status: IndexStatus,
    pub span_count: usize,
    pub created_at_ms: i64,
    pub ingested_epoch: u64,
    #[serde(default)]
    pub source_uri: Option<String>,
    #[serde(default)]
    pub storage_mode: StorageMode,
    #[serde(default)]
    pub source_id: Option<String>,
}

impl From<&ObjectVersionRecord> for ObjectVersion {
    fn from(r: &ObjectVersionRecord) -> Self {
        Self {
            bucket: r.bucket.clone(),
            key: r.key.clone(),
            version_id: r.version_id.clone(),
            manifest_hash: r.manifest_hash.clone(),
            content_hash: r.content_hash.clone(),
            byte_len: r.byte_len,
            content_type: r.content_type.clone(),
            index_status: r.index_status,
            span_count: r.span_count,
            created_at_ms: r.created_at_ms,
            ingested_epoch: r.ingested_epoch,
            source_uri: r.source_uri.clone(),
            storage_mode: r.storage_mode,
            source_id: r.source_id.clone(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IndexStatusInfo {
    pub bucket: String,
    pub key: String,
    pub version_id: String,
    pub index_status: IndexStatus,
    pub span_count: usize,
    pub error: Option<String>,
    pub manifest_hash: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SourceRef {
    pub bucket: String,
    pub key: String,
    pub version_id: String,
    pub span_id: String,
    pub byte_start: usize,
    pub byte_end: usize,
    pub char_start: usize,
    pub char_end: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub page: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub time_start_ms: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub time_end_ms: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpanRecord {
    pub span_id: String,
    pub ordinal: usize,
    pub source_ref: SourceRef,
    pub content_hash: String,
    pub section: Option<String>,
    pub preview: String,
    pub metadata: Metadata,
    pub vector_slot: Option<u64>,
    pub ingested_epoch: u64,
    pub superseded_epoch: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extracted_text: Option<String>,
}

// ---------------------------------------------------------------------------
// Tier 1 Derived Memory & Graph Lineage
// ---------------------------------------------------------------------------

fn default_vitality() -> f32 {
    1.0
}

/// Computes a Derived node's living popularity/vitality score in `[0.0, 1.0]`.
/// High hit counts lift vitality; repeated misses and stale sources cause leaves to fade and shed.
pub fn compute_vitality(hit_count: u64, miss_streak: u64, stale: bool, retired: bool) -> f32 {
    if retired {
        return 0.0;
    }
    let pop = 0.58 + 0.42 * (hit_count as f32 / (hit_count as f32 + 3.0));
    let decay = (0.08 * (miss_streak as f32)) / (1.0 + (hit_count as f32) * 0.5);
    let stale_pen = if stale { 0.42 } else { 0.0 };
    (pop - decay - stale_pen).clamp(0.05, 1.0)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Tier1Memory {
    pub memory_id: String,
    pub bucket: String,
    pub kind: String,
    #[serde(default)]
    pub title: String,
    pub text: String,
    #[serde(default)]
    pub facts: Vec<String>,
    #[serde(default)]
    pub entities: Vec<String>,
    #[serde(default)]
    pub extractor: String,
    #[serde(default)]
    pub statement_hash: String,
    #[serde(default)]
    pub reinforcement_count: u64,
    #[serde(default = "default_vitality")]
    pub vitality: f32,
    #[serde(default)]
    pub embedding: Vec<f32>,
    pub confidence: f32,
    pub rumination_epoch: u64,
    pub stale: bool,
    pub stale_epoch: Option<u64>,
    pub stale_reason: Option<String>,
    pub retired: bool,
    pub retired_epoch: Option<u64>,
    pub hit_count: u64,
    pub miss_streak: u64,
    pub created_at_ms: i64,
    pub last_hit_at_ms: Option<i64>,
    pub source_refs: Vec<SourceRef>,
    #[serde(default)]
    pub metadata: Metadata,
    #[serde(default)]
    pub cluster_tags: Vec<String>,
    #[serde(default)]
    pub pinned: bool,
    #[serde(default)]
    pub valid_from_ms: Option<i64>,
    #[serde(default)]
    pub valid_until_ms: Option<i64>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct UpdateDerivedMemoryRequest {
    #[serde(default)]
    pub title: Option<String>,
    #[serde(default)]
    pub text: Option<String>,
    #[serde(default)]
    pub kind: Option<String>,
    #[serde(default)]
    pub pinned: Option<bool>,
    #[serde(default)]
    pub valid_until_ms: Option<i64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EpisodeTurn {
    pub role: String,
    pub content: String,
    #[serde(default)]
    pub ts_ms: Option<i64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PutEpisodeRequest {
    #[serde(default = "default_distill_bucket")]
    pub bucket: String,
    pub session_id: String,
    #[serde(default)]
    pub agent_id: Option<String>,
    #[serde(default)]
    pub user_id: Option<String>,
    pub turns: Vec<EpisodeTurn>,
    #[serde(default)]
    pub auto_distill: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EpisodeResult {
    pub version: ObjectVersion,
    pub distilled: Option<DistillRunRecord>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DistillPreviewGroup {
    pub hot_span_ids: Vec<String>,
    pub neighbor_span_ids: Vec<String>,
    pub keys: Vec<String>,
    pub estimated_tokens: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DistillPreview {
    pub bucket: String,
    pub extractor: String,
    pub groups: Vec<DistillPreviewGroup>,
    pub total_hot_chunks: usize,
    pub total_neighbor_chunks: usize,
    pub total_estimated_tokens: usize,
    pub fading_to_shed: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompactReport {
    pub pack_segments: usize,
    pub live_chunks: usize,
    pub live_bytes: u64,
    pub total_pack_bytes: u64,
    pub reclaimable_bytes: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SnapshotSummary {
    pub format_version: u32,
    pub buckets: usize,
    pub objects: usize,
    pub memories: usize,
    pub edges: usize,
    pub schedules: usize,
    pub bytes: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CreateDerivedMemoryRequest {
    pub bucket: String,
    pub kind: String,
    pub text: String,
    pub confidence: f32,
    pub source_refs: Vec<SourceRef>,
    #[serde(default)]
    pub metadata: Metadata,
    #[serde(default)]
    pub cluster_tags: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GraphEdge {
    pub edge_id: String,
    pub bucket: String,
    pub kind: EdgeKind,
    pub from_id: String,
    pub to_id: String,
    pub weight: f32,
    pub epoch: u64,
    pub created_at_ms: i64,
    #[serde(default)]
    pub metadata: Metadata,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LineageView {
    pub bucket: String,
    pub memory_id: String,
    pub memory: Option<Tier1Memory>,
    pub stale: bool,
    pub retired: bool,
    pub source_refs: Vec<SourceRef>,
    pub derived_from: Vec<GraphEdge>,
    pub co_occurs_in_query: Vec<GraphEdge>,
    pub superseded_by: Vec<GraphEdge>,
    #[serde(default)]
    pub relates_to: Vec<GraphEdge>,
    #[serde(default)]
    pub refined_by: Vec<GraphEdge>,
    #[serde(default)]
    pub supersedes: Vec<GraphEdge>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ObjectSummary {
    pub bucket: String,
    pub key: String,
    pub latest_version_id: String,
    pub version_count: usize,
    pub span_count: usize,
    pub byte_len: u64,
    pub content_type: String,
    pub content_hash: String,
    pub index_status: IndexStatus,
    pub metadata: Metadata,
    pub created_at_ms: i64,
    pub ingested_epoch: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CoreChunkItem {
    pub span_id: String,
    pub bucket: String,
    pub key: String,
    pub version_id: String,
    pub ordinal: usize,
    pub byte_start: usize,
    pub byte_end: usize,
    pub byte_len: usize,
    pub content_hash: String,
    pub section: Option<String>,
    pub preview: String,
    pub metadata: Metadata,
    pub hit_count: u64,
    pub is_distilled: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExpandedSpanItem {
    pub span: SpanRecord,
    pub text: String,
    pub is_target: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExpandedSpanWindow {
    pub bucket: String,
    pub key: String,
    pub version_id: String,
    pub target_span_id: String,
    pub total_spans_in_version: usize,
    pub spans: Vec<ExpandedSpanItem>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NeighborItem {
    pub node_id: String,
    pub node_kind: String, // "derived_memory" | "span" | "version"
    pub edge_kind: EdgeKind,
    pub direction: String, // "outgoing" | "incoming"
    pub weight: f32,
    pub label: String,
    pub text: String,
    pub stale: bool,
    pub retired: bool,
    pub source_refs: Vec<SourceRef>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NeighborsView {
    pub bucket: String,
    pub node_id: String,
    pub neighbors: Vec<NeighborItem>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GraphNode {
    pub id: String,
    pub kind: String, // "derived_memory" | "span"
    #[serde(default)]
    pub statement_kind: String, // "fact" | "policy" | "procedure" | "incident" | "architecture" | "summary"
    pub label: String,
    #[serde(default)]
    pub title: String,
    pub text: String,
    pub status: String, // "active" | "fading" | "stale" | "retired" | "hot" | "ingested"
    pub hits: u64,
    pub confidence: f32,
    #[serde(default = "default_vitality")]
    pub vitality: f32,
    #[serde(default)]
    pub miss_streak: u64,
    #[serde(default)]
    pub entities: Vec<String>,
    #[serde(default)]
    pub facts_count: usize,
    #[serde(default)]
    pub reinforcement_count: u64,
    pub epoch: u64,
    pub metadata: Metadata,
    pub source_refs: Vec<SourceRef>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BucketGraph {
    pub bucket: String,
    pub epoch: u64,
    pub nodes: Vec<GraphNode>,
    pub edges: Vec<GraphEdge>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EpochSnapshot {
    pub bucket: String,
    pub epoch: u64,
    pub current_epoch: u64,
    pub tier1_active: usize,
    pub tier1_stale: usize,
    pub tier1_retired: usize,
    pub tier1_hits: u64,
    pub tier1_bytes: u64,
    pub tier2_objects: usize,
    pub tier2_spans: usize,
    pub tier2_hits: u64,
    pub tier2_bytes: u64,
    pub escalations: u64,
    pub candidates_pruned: u64,
    pub candidates_scanned: u64,
    pub tier1_avg_latency_ms: f64,
    pub tier2_avg_latency_ms: f64,
    pub domains: BTreeMap<String, usize>,
    pub hot_candidates: usize,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SpanHitStat {
    pub bucket: String,
    pub span_id: String,
    pub hit_count: u64,
    pub last_hit_ms: i64,
    pub recent_queries: Vec<String>,
    pub co_hits: BTreeMap<String, u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConsolidationCandidate {
    pub bucket: String,
    pub span_id: String,
    pub hit_count: u64,
    pub last_hit_ms: i64,
    pub recent_queries: Vec<String>,
    pub co_occurring_spans: Vec<(String, u64)>,
    pub source_ref: Option<SourceRef>,
    pub preview: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct BucketTelemetry {
    pub bucket: String,
    pub total_recalls: u64,
    pub tier1_hits: u64,
    pub tier2_hits: u64,
    pub escalations: u64,
    pub total_pruned_candidates: u64,
    pub total_scanned_candidates: u64,
    #[serde(default)]
    pub tier1_latency_sum_ms: f64,
    #[serde(default)]
    pub tier2_latency_sum_ms: f64,
}

// ---------------------------------------------------------------------------
// Schema-on-Read (Late Binding)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SchemaFieldSpec {
    pub name: String,
    #[serde(default = "default_field_type")]
    pub field_type: String, // "string" | "integer" | "number" | "boolean" | "array" | "object"
    #[serde(default)]
    pub required: bool,
    #[serde(default)]
    pub json_path: Option<String>,
    #[serde(default)]
    pub regex: Option<String>,
    #[serde(default)]
    pub section_heading: Option<String>,
    #[serde(default)]
    pub key_prefix: Option<String>,
    #[serde(default)]
    pub default: Option<Value>,
}

fn default_field_type() -> String {
    "string".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SchemaRegistration {
    pub bucket: String,
    pub name: String,
    pub version: String,
    pub fields: Vec<SchemaFieldSpec>,
    #[serde(default)]
    pub description: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SchemaDefinition {
    pub bucket: String,
    pub name: String,
    pub version: String,
    pub schema_hash: String,
    pub fields: Vec<SchemaFieldSpec>,
    #[serde(default)]
    pub description: Option<String>,
    pub created_at_ms: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProjectedRow {
    pub key: String,
    pub version_id: String,
    pub version_hash: String,
    pub span_id: String,
    pub score: f32,
    pub fields: BTreeMap<String, Value>,
    pub valid: bool,
    pub validation_errors: Vec<String>,
    pub source_ref: SourceRef,
    pub cache_hit: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CachedProjection {
    pub bucket: String,
    pub key: String,
    pub version_id: String,
    pub version_hash: String,
    pub schema_name: String,
    pub schema_version: String,
    pub schema_hash: String,
    pub rows: Vec<ProjectedRow>,
    pub cached_at_ms: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SchemaQueryOptions {
    pub query: String,
    pub bucket: String,
    pub schema_name: String,
    pub schema_version: String,
    #[serde(default)]
    pub strict: bool,
    #[serde(default)]
    pub filters: Metadata,
    #[serde(default = "default_top_k")]
    pub top_k: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SchemaQueryResult {
    pub query: String,
    pub bucket: String,
    pub schema_name: String,
    pub schema_version: String,
    pub schema_hash: String,
    pub strict: bool,
    pub cache_hits: usize,
    pub cache_misses: usize,
    pub latency_ms: f64,
    pub rows: Vec<ProjectedRow>,
}

// ---------------------------------------------------------------------------
// Rumination & Routing Clusters
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RoutingCluster {
    pub cluster_id: String,
    pub bucket: String,
    pub epoch: u64,
    pub label: String,
    pub centroid: Vec<f32>,
    pub keywords: Vec<String>,
    pub span_ids: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RuminationOptions {
    pub bucket: String,
    #[serde(default)]
    pub mode: RuminationMode,
    #[serde(default = "default_max_candidates")]
    pub max_candidates: usize,
    #[serde(default = "default_min_hits_to_consolidate")]
    pub min_hits_to_consolidate: u64,
    #[serde(default = "default_retire_miss_threshold")]
    pub retire_miss_threshold: u64,
    #[serde(default)]
    pub retire_unused: bool,
}

fn default_max_candidates() -> usize {
    250
}

fn default_min_hits_to_consolidate() -> u64 {
    2
}

fn default_retire_miss_threshold() -> u64 {
    3
}

impl Default for RuminationOptions {
    fn default() -> Self {
        Self {
            bucket: "default".to_string(),
            mode: RuminationMode::ConsolidateAndPrune,
            max_candidates: default_max_candidates(),
            min_hits_to_consolidate: default_min_hits_to_consolidate(),
            retire_miss_threshold: default_retire_miss_threshold(),
            retire_unused: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RuminationRun {
    pub epoch: u64,
    pub parent_epoch: u64,
    pub bucket: String,
    pub mode: RuminationMode,
    pub consolidated_memories: usize,
    pub retired_memories: usize,
    pub clusters_updated: usize,
    pub reembedded_count: usize,
    pub created_memory_ids: Vec<String>,
    pub retired_memory_ids: Vec<String>,
    pub created_at_ms: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EpochRecord {
    pub epoch: u64,
    pub parent_epoch: u64,
    pub bucket: String,
    pub mode: String,
    pub consolidated_memories: usize,
    pub retired_memories: usize,
    pub clusters_updated: usize,
    pub reembedded_count: usize,
    pub created_at_ms: i64,
}

// ---------------------------------------------------------------------------
// Recall & Replay Evaluation
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecallOptions {
    pub query: String,
    pub bucket: String,
    #[serde(default)]
    pub filters: Metadata,
    #[serde(default)]
    pub tier_policy: TierPolicy,
    #[serde(default = "default_min_confidence")]
    pub min_confidence: f32,
    #[serde(default = "default_top_k")]
    pub top_k: usize,
    #[serde(default)]
    pub exact: bool,
    #[serde(default)]
    pub hydrate_evidence: bool,
    #[serde(default)]
    pub log_replay: bool,
    #[serde(default)]
    pub at_epoch: Option<u64>,
    #[serde(default)]
    pub as_of_ms: Option<i64>,
}

fn default_min_confidence() -> f32 {
    0.75
}

fn default_top_k() -> usize {
    10
}

impl Default for RecallOptions {
    fn default() -> Self {
        Self {
            query: String::new(),
            bucket: "default".to_string(),
            filters: Metadata::new(),
            tier_policy: TierPolicy::DerivedThenIngested,
            min_confidence: default_min_confidence(),
            top_k: default_top_k(),
            exact: false,
            hydrate_evidence: false,
            log_replay: false,
            at_epoch: None,
            as_of_ms: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecallHit {
    pub id: String,
    pub tier: MemoryTier,
    #[serde(default)]
    pub kind: String,
    pub score: f32,
    pub lexical_score: f32,
    pub vector_score: f32,
    pub confidence: f32,
    #[serde(default)]
    pub title: String,
    pub text: String,
    #[serde(default)]
    pub facts: Vec<String>,
    #[serde(default)]
    pub entities: Vec<String>,
    pub evidence: Option<String>,
    pub source_refs: Vec<SourceRef>,
    pub metadata: Metadata,
    pub stale: bool,
    #[serde(default)]
    pub related_ids: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecallResponse {
    pub query: String,
    pub bucket: String,
    pub epoch: u64,
    pub tier_policy: TierPolicy,
    pub served_tier: MemoryTier,
    pub escalated: bool,
    pub candidates_scanned: usize,
    pub candidates_pruned: usize,
    #[serde(default)]
    pub deduped_core_count: usize,
    pub latency_ms: f64,
    pub hits: Vec<RecallHit>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QueryTrace {
    pub trace_id: String,
    pub bucket: String,
    pub query: String,
    pub filters: Metadata,
    pub tier_policy: TierPolicy,
    pub min_confidence: f32,
    pub top_k: usize,
    pub exact: bool,
    pub epoch: u64,
    pub served_tier: MemoryTier,
    pub escalated: bool,
    pub hit_ids: Vec<String>,
    pub scores: Vec<f32>,
    pub source_refs: Vec<SourceRef>,
    pub candidates_scanned: usize,
    pub candidates_pruned: usize,
    pub latency_ms: f64,
    pub timestamp_ms: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReplaySuiteEntry {
    pub query: String,
    #[serde(default = "default_bucket")]
    pub bucket: String,
    #[serde(default)]
    pub filters: Metadata,
    #[serde(default)]
    pub tier_policy: TierPolicy,
    #[serde(default = "default_min_confidence")]
    pub min_confidence: f32,
    #[serde(default = "default_top_k")]
    pub top_k: usize,
    #[serde(default)]
    pub exact: bool,
}

fn default_bucket() -> String {
    "default".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReplayQueryResult {
    pub query: String,
    pub bucket: String,
    pub epoch: u64,
    pub served_tier: MemoryTier,
    pub escalated: bool,
    pub hit_ids: Vec<String>,
    pub scores: Vec<f32>,
    pub source_refs: Vec<SourceRef>,
    pub candidates_scanned: usize,
    pub candidates_pruned: usize,
    pub latency_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReplayRunReport {
    pub epoch: u64,
    pub total_queries: usize,
    pub hit_rate: f64,
    pub tier1_hit_rate: f64,
    pub escalation_rate: f64,
    pub total_pruned_candidates: usize,
    pub total_scanned_candidates: usize,
    pub p50_latency_ms: f64,
    pub p95_latency_ms: f64,
    pub results: Vec<ReplayQueryResult>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RankDelta {
    pub id: String,
    pub baseline_rank: Option<usize>,
    pub target_rank: Option<usize>,
    pub rank_delta: i64,
    pub baseline_score: Option<f32>,
    pub target_score: Option<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReplayQueryDiff {
    pub query: String,
    pub bucket: String,
    pub baseline_tier: MemoryTier,
    pub target_tier: MemoryTier,
    pub baseline_escalated: bool,
    pub target_escalated: bool,
    pub gained_ids: Vec<String>,
    pub lost_ids: Vec<String>,
    pub rank_deltas: Vec<RankDelta>,
    pub citations_preserved: bool,
    pub baseline_source_refs: Vec<SourceRef>,
    pub target_source_refs: Vec<SourceRef>,
    pub baseline_pruned: usize,
    pub target_pruned: usize,
    pub baseline_latency_ms: f64,
    pub target_latency_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReplayDiffReport {
    pub baseline_epoch: u64,
    pub target_epoch: u64,
    pub total_queries: usize,
    pub baseline_hit_rate: f64,
    pub target_hit_rate: f64,
    pub hit_rate_delta: f64,
    pub baseline_tier1_hit_rate: f64,
    pub target_tier1_hit_rate: f64,
    pub baseline_escalation_rate: f64,
    pub target_escalation_rate: f64,
    pub escalation_rate_delta: f64,
    pub baseline_pruned_candidates: usize,
    pub target_pruned_candidates: usize,
    pub pruned_candidates_delta: i64,
    pub baseline_p95_latency_ms: f64,
    pub target_p95_latency_ms: f64,
    pub all_citations_preserved: bool,
    pub query_diffs: Vec<ReplayQueryDiff>,
}

// ---------------------------------------------------------------------------
// Store Stats & Verification
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StoreStats {
    pub store_id: String,
    pub format_version: u32,
    pub current_epoch: u64,
    pub embedder_name: String,
    pub embedding_dim: usize,
    pub bucket_count: usize,
    pub object_count: usize,
    pub version_count: usize,
    pub span_count: usize,
    pub tier1_active_count: usize,
    pub tier1_stale_count: usize,
    pub tier1_retired_count: usize,
    pub pending_index_count: usize,
    pub candidate_queue_depth: usize,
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
    pub unique_chunk_count: usize,
    pub pack_segment_count: usize,
    pub pack_bytes_on_disk: u64,
    pub catalog_bytes_on_disk: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VerifyReport {
    pub ok: bool,
    pub segments_checked: usize,
    pub chunks_verified: usize,
    pub manifests_verified: usize,
    pub versions_checked: usize,
    pub bytes_verified: u64,
    pub errors: Vec<String>,
}

// ---------------------------------------------------------------------------
// Distill Schedule, Run History & Pluggable Knowledge Extraction
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExtractedKnowledge {
    pub title: String,
    pub summary: String,
    pub facts: Vec<String>,
    pub entities: Vec<String>,
    pub extractor: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AtomicStatementCandidate {
    pub title: String,
    pub statement: String,
    pub kind: String, // "fact" | "policy" | "procedure" | "incident" | "architecture"
    pub entities: Vec<String>,
    pub topics: Vec<String>,
    pub source_indices: Vec<usize>,
    #[serde(default)]
    pub supersedes_ids: Vec<String>,
    #[serde(default)]
    pub relates_to_ids: Vec<String>,
    pub extractor: String,
}

pub const DEFAULT_DISTILL_SYSTEM_PROMPT: &str = "You are a memory distillation engine for an AI agent. Extract 1 to 3 crisp, self-contained Atomic Knowledge Statements from the provided Core chunks. Rewrite each statement into clear, standalone canonical prose while strictly preserving exact numbers, thresholds, dates, names, and conditions from the source. Never invent facts. Give each statement a short 2 to 5 word noun-phrase title (NOT the full sentence). Pick the most accurate kind: policy (rules/billing/refunds/SLAs), incident (INC-xxx outages/root causes/mitigations), procedure (runbooks/escalation steps), architecture (system/storage/server design), or fact. ONLY include an existing statement ID in supersedes_ids if the new statement directly contradicts or updates a number, rule, or fact in that existing statement (never supersede a statement that says the same thing). List meaningfully related existing IDs in relates_to_ids. Respond ONLY with strict JSON: {\"statements\": [{\"title\": \"2-5 word noun title\", \"statement\": \"One standalone factual sentence.\", \"kind\": \"fact|policy|procedure|incident|architecture\", \"entities\": [\"entity\"], \"topics\": [\"topic\"], \"source_index\": 0, \"supersedes_ids\": [], \"relates_to_ids\": []}]}";

pub const DEFAULT_VISION_PROMPT: &str = "Extract all visible text verbatim (OCR) and provide a concise factual description of this image for searchable memory indexing. Return plain text only.";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExtractorConfig {
    pub kind: String, // "local" | "ollama" | "openai" | "anthropic" | "gemini" | "openai_compatible"
    #[serde(default)]
    pub base_url: Option<String>,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub api_key: Option<String>,
    /// Optional custom system prompt for Distill atomic statement extraction.
    #[serde(default)]
    pub system_prompt: Option<String>,
    /// Optional custom prompt for Vision / OCR image extraction.
    #[serde(default)]
    pub vision_prompt: Option<String>,
    /// Sampling temperature for Distill LLM calls (default 0.1).
    #[serde(default)]
    pub temperature: Option<f32>,
    /// Maximum prompt input characters per Distill call (default 6000).
    #[serde(default)]
    pub max_input_chars: Option<usize>,
    /// HTTP timeout in seconds for Distill LLM calls (default 60).
    #[serde(default)]
    pub timeout_secs: Option<u64>,
}

impl Default for ExtractorConfig {
    fn default() -> Self {
        Self {
            kind: "local".to_string(),
            base_url: None,
            model: None,
            api_key: None,
            system_prompt: None,
            vision_prompt: None,
            temperature: None,
            max_input_chars: None,
            timeout_secs: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExtractorInfo {
    pub kind: String,
    pub name: String,
    pub base_url: Option<String>,
    pub model: Option<String>,
    pub has_api_key: bool,
    #[serde(default)]
    pub source: String, // "env" | ".env" | "store" | "default"
    #[serde(default)]
    pub system_prompt: Option<String>,
    #[serde(default = "default_distill_prompt_string")]
    pub default_system_prompt: String,
    #[serde(default)]
    pub vision_prompt: Option<String>,
    #[serde(default = "default_vision_prompt_string")]
    pub default_vision_prompt: String,
    #[serde(default = "default_extractor_temperature")]
    pub temperature: f32,
    #[serde(default = "default_extractor_max_input_chars")]
    pub max_input_chars: usize,
    #[serde(default = "default_extractor_timeout_secs")]
    pub timeout_secs: u64,
}

fn default_distill_prompt_string() -> String {
    DEFAULT_DISTILL_SYSTEM_PROMPT.to_string()
}

fn default_vision_prompt_string() -> String {
    DEFAULT_VISION_PROMPT.to_string()
}

fn default_extractor_temperature() -> f32 {
    0.1
}

fn default_extractor_max_input_chars() -> usize {
    6000
}

fn default_extractor_timeout_secs() -> u64 {
    60
}

impl ExtractorConfig {
    pub fn to_info(&self) -> ExtractorInfo {
        self.to_info_with_source("default")
    }

    pub fn normalized_provider(&self) -> &str {
        match self.kind.trim().to_ascii_lowercase().as_str() {
            "ollama" => "ollama",
            "openai" => "openai",
            "anthropic" | "claude" => "anthropic",
            "gemini" | "google" => "gemini",
            "openai_compatible" | "llm" | "custom" | "vllm" | "openrouter" | "groq" => {
                "openai_compatible"
            }
            _ => "local",
        }
    }

    pub fn resolved_base_url(&self) -> Option<String> {
        if let Some(ref b) = self.base_url {
            let t = b.trim();
            if !t.is_empty() {
                return Some(t.trim_end_matches('/').to_string());
            }
        }
        match self.normalized_provider() {
            "ollama" => Some("http://127.0.0.1:11434/v1".to_string()),
            "openai" => Some("https://api.openai.com/v1".to_string()),
            "anthropic" => Some("https://api.anthropic.com/v1".to_string()),
            "gemini" => Some("https://generativelanguage.googleapis.com/v1beta/openai".to_string()),
            _ => None,
        }
    }

    pub fn resolved_model(&self) -> Option<String> {
        if let Some(ref m) = self.model {
            let t = m.trim();
            if !t.is_empty() {
                return Some(t.to_string());
            }
        }
        match self.normalized_provider() {
            "ollama" => Some("llama3.2:latest".to_string()),
            "openai" => Some("gpt-4o-mini".to_string()),
            "anthropic" => Some("claude-3-5-haiku-latest".to_string()),
            "gemini" => Some("gemini-2.5-flash".to_string()),
            "openai_compatible" => Some("gpt-4o-mini".to_string()),
            _ => None,
        }
    }

    pub fn effective_system_prompt(&self) -> &str {
        self.system_prompt
            .as_deref()
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .unwrap_or(DEFAULT_DISTILL_SYSTEM_PROMPT)
    }

    pub fn effective_vision_prompt(&self) -> &str {
        self.vision_prompt
            .as_deref()
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .unwrap_or(DEFAULT_VISION_PROMPT)
    }

    pub fn effective_temperature(&self) -> f32 {
        self.temperature.unwrap_or(0.1).clamp(0.0, 1.5)
    }

    pub fn effective_max_input_chars(&self) -> usize {
        self.max_input_chars
            .or_else(|| {
                std::env::var("RUMINEX_EXTRACTOR_MAX_INPUT_CHARS")
                    .ok()
                    .and_then(|v| v.parse().ok())
            })
            .unwrap_or(6000)
            .clamp(500, 64_000)
    }

    pub fn effective_timeout_secs(&self) -> u64 {
        self.timeout_secs.unwrap_or(60).clamp(5, 300)
    }

    pub fn to_info_with_source(&self, source: &str) -> ExtractorInfo {
        let provider = self.normalized_provider();
        let custom_sys = self
            .system_prompt
            .as_deref()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let custom_vis = self
            .vision_prompt
            .as_deref()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        if provider == "local" {
            return ExtractorInfo {
                kind: "local".to_string(),
                name: "local-knowledge-v1".to_string(),
                base_url: None,
                model: None,
                has_api_key: false,
                source: source.to_string(),
                system_prompt: custom_sys,
                default_system_prompt: DEFAULT_DISTILL_SYSTEM_PROMPT.to_string(),
                vision_prompt: custom_vis,
                default_vision_prompt: DEFAULT_VISION_PROMPT.to_string(),
                temperature: self.effective_temperature(),
                max_input_chars: self.effective_max_input_chars(),
                timeout_secs: self.effective_timeout_secs(),
            };
        }
        let model = self
            .resolved_model()
            .unwrap_or_else(|| "gpt-4o-mini".to_string());
        let prefix = if provider == "openai_compatible" {
            "llm"
        } else {
            provider
        };
        ExtractorInfo {
            kind: provider.to_string(),
            name: format!("{prefix}:{model}"),
            base_url: self.resolved_base_url(),
            model: Some(model),
            has_api_key: self
                .api_key
                .as_deref()
                .map(|k| !k.trim().is_empty())
                .unwrap_or(false),
            source: source.to_string(),
            system_prompt: custom_sys,
            default_system_prompt: DEFAULT_DISTILL_SYSTEM_PROMPT.to_string(),
            vision_prompt: custom_vis,
            default_vision_prompt: DEFAULT_VISION_PROMPT.to_string(),
            temperature: self.effective_temperature(),
            max_input_chars: self.effective_max_input_chars(),
            timeout_secs: self.effective_timeout_secs(),
        }
    }

    /// Resolves Knowledge Extractor configuration from `<store_root>/.env`, process environment,
    /// or working-directory `./.env` (skipped for temporary test dirs so unit tests stay isolated).
    /// Supports `ollama`, `openai`, `anthropic`, `gemini`, `openai_compatible`, and `local`.
    pub fn from_env_and_dotenv(store_root: &std::path::Path) -> Option<(Self, String)> {
        let mut file_vars: BTreeMap<String, String> = BTreeMap::new();
        let mut loaded_dotenv = false;

        let temp_dir = std::env::temp_dir();
        let is_temp_store = store_root.starts_with(&temp_dir)
            || store_root
                .canonicalize()
                .ok()
                .or_else(|| store_root.parent().and_then(|p| p.canonicalize().ok()))
                .zip(temp_dir.canonicalize().ok())
                .map(|(a, b)| a.starts_with(&b))
                .unwrap_or(false);

        let store_dotenv = store_root.join(".env");
        let has_store_dotenv = store_dotenv.exists();
        let candidates: Vec<std::path::PathBuf> = if has_store_dotenv {
            vec![store_dotenv]
        } else if !is_temp_store {
            vec![std::path::PathBuf::from(".env")]
        } else {
            Vec::new()
        };

        for candidate in candidates {
            if let Ok(contents) = std::fs::read_to_string(&candidate) {
                loaded_dotenv = true;
                for raw_line in contents.lines() {
                    let line = raw_line.trim();
                    if line.is_empty() || line.starts_with('#') {
                        continue;
                    }
                    let line = line.strip_prefix("export ").unwrap_or(line).trim();
                    if let Some((k, v)) = line.split_once('=') {
                        let key = k.trim();
                        let mut val = v.trim();
                        if (val.starts_with('"') && val.ends_with('"') && val.len() >= 2)
                            || (val.starts_with('\'') && val.ends_with('\'') && val.len() >= 2)
                        {
                            val = &val[1..val.len() - 1];
                        }
                        if !key.is_empty() {
                            file_vars.insert(key.to_string(), val.to_string());
                        }
                    }
                }
            }
        }

        let mut from_process_env = false;
        let mut get_var = |name: &str| -> Option<String> {
            // Store-local .env wins over ambient shell vars; otherwise process env wins over CWD .env
            if let Some(v) = file_vars.get(name) {
                let t = v.trim();
                if !t.is_empty() && store_root.join(".env").exists() {
                    return Some(t.to_string());
                }
            }
            if let Ok(v) = std::env::var(name) {
                let t = v.trim();
                if !t.is_empty() {
                    from_process_env = true;
                    return Some(t.to_string());
                }
            }
            file_vars.get(name).and_then(|v| {
                let t = v.trim();
                if t.is_empty() {
                    None
                } else {
                    Some(t.to_string())
                }
            })
        };

        let provider_raw = get_var("RUMINEX_EXTRACTOR_PROVIDER")
            .or_else(|| get_var("RUMINEX_EXTRACTOR_KIND"));
        let base_url = get_var("RUMINEX_EXTRACTOR_BASE_URL");
        let model = get_var("RUMINEX_EXTRACTOR_MODEL");
        let explicit_key = get_var("RUMINEX_EXTRACTOR_API_KEY");

        if provider_raw.is_none() && base_url.is_none() && model.is_none() {
            return None;
        }

        let kind = match provider_raw.as_deref().map(|s| s.to_ascii_lowercase()).as_deref() {
            Some("local") | Some("heuristic") => "local".to_string(),
            Some("ollama") => "ollama".to_string(),
            Some("openai") => "openai".to_string(),
            Some("anthropic") | Some("claude") => "anthropic".to_string(),
            Some("gemini") | Some("google") => "gemini".to_string(),
            Some("openai_compatible") | Some("llm") | Some("custom") | Some("vllm")
            | Some("openrouter") | Some("groq") => "openai_compatible".to_string(),
            Some(other) => other.to_string(),
            None => {
                if base_url
                    .as_deref()
                    .map(|u| u.contains("11434") || u.contains("ollama"))
                    .unwrap_or(false)
                {
                    "ollama".to_string()
                } else {
                    "openai_compatible".to_string()
                }
            }
        };

        // Resolve provider-native API key automatically if RUMINEX_EXTRACTOR_API_KEY isn't set
        // (intentionally do NOT forward OPENAI_API_KEY to custom openai_compatible endpoints)
        let api_key = explicit_key.or_else(|| match kind.as_str() {
            "openai" => get_var("OPENAI_API_KEY"),
            "anthropic" => get_var("ANTHROPIC_API_KEY"),
            "gemini" => get_var("GEMINI_API_KEY").or_else(|| get_var("GOOGLE_API_KEY")),
            _ => None,
        });

        let system_prompt = get_var("RUMINEX_DISTILL_SYSTEM_PROMPT");
        let vision_prompt = get_var("RUMINEX_VISION_PROMPT");
        let temperature = get_var("RUMINEX_EXTRACTOR_TEMPERATURE").and_then(|v| v.parse().ok());
        let max_input_chars =
            get_var("RUMINEX_EXTRACTOR_MAX_INPUT_CHARS").and_then(|v| v.parse().ok());
        let timeout_secs = get_var("RUMINEX_EXTRACTOR_TIMEOUT_SECS").and_then(|v| v.parse().ok());

        let source = if loaded_dotenv && !from_process_env {
            ".env".to_string()
        } else if loaded_dotenv {
            ".env".to_string()
        } else {
            "env".to_string()
        };

        Some((
            Self {
                kind,
                base_url,
                model,
                api_key,
                system_prompt,
                vision_prompt,
                temperature,
                max_input_chars,
                timeout_secs,
            },
            source,
        ))
    }
}

fn default_distill_cadence() -> String {
    "nightly".to_string()
}

fn default_distill_hour() -> u8 {
    2
}

fn default_distill_bucket() -> String {
    "default".to_string()
}

fn default_min_core_hits() -> u64 {
    2
}

fn default_shed_after_misses() -> u64 {
    3
}

fn default_min_vitality() -> f32 {
    0.25
}

fn default_distill_max_candidates() -> usize {
    100
}

fn default_distill_enabled() -> bool {
    true
}

fn default_schedule_id() -> String {
    "sch_default".to_string()
}

fn default_schedule_name() -> String {
    "Nightly Distill".to_string()
}

fn default_distill_mode() -> String {
    "demand_nn".to_string()
}

fn default_job_kind_distill() -> JobKind {
    JobKind::Distill
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DistillSchedule {
    #[serde(default = "default_schedule_id")]
    pub schedule_id: String,
    #[serde(default = "default_schedule_name")]
    pub name: String,
    #[serde(default = "default_job_kind_distill")]
    pub job_kind: JobKind,
    #[serde(default)]
    pub source_id: Option<String>,
    #[serde(default = "default_distill_enabled")]
    pub enabled: bool,
    #[serde(default = "default_distill_cadence")]
    pub cadence: String, // "every_15m" | "hourly" | "every_6h" | "nightly" | "weekly" | "manual"
    #[serde(default = "default_distill_mode")]
    pub mode: String, // "demand_nn" | "eager_on_ingest" | "session_end"
    #[serde(default = "default_distill_hour")]
    pub run_at_hour_utc: u8,
    #[serde(default)]
    pub run_at_minute: u8,
    #[serde(default = "default_distill_bucket")]
    pub bucket: String,
    #[serde(default = "default_min_core_hits")]
    pub min_core_hits: u64,
    #[serde(default = "default_shed_after_misses")]
    pub shed_after_misses: u64,
    #[serde(default = "default_min_vitality")]
    pub min_vitality: f32,
    #[serde(default = "default_distill_max_candidates")]
    pub max_candidates: usize,
    #[serde(default)]
    pub last_run_ms: Option<i64>,
    #[serde(default)]
    pub next_run_ms: Option<i64>,
}

impl Default for DistillSchedule {
    fn default() -> Self {
        let now_ms = chrono::Utc::now().timestamp_millis();
        let mut s = Self {
            schedule_id: default_schedule_id(),
            name: default_schedule_name(),
            job_kind: JobKind::Distill,
            source_id: None,
            enabled: true,
            cadence: "nightly".to_string(),
            mode: default_distill_mode(),
            run_at_hour_utc: 2,
            run_at_minute: 0,
            bucket: "default".to_string(),
            min_core_hits: 2,
            shed_after_misses: 3,
            min_vitality: 0.25,
            max_candidates: 100,
            last_run_ms: None,
            next_run_ms: None,
        };
        s.next_run_ms = s.compute_next_run_ms(now_ms);
        s
    }
}

impl DistillSchedule {
    pub fn compute_next_run_ms(&self, now_ms: i64) -> Option<i64> {
        if !self.enabled || self.cadence == "manual" {
            return None;
        }
        let now = chrono::DateTime::from_timestamp_millis(now_ms).unwrap_or_else(chrono::Utc::now);
        match self.cadence.as_str() {
            "every_15m" => Some((now + chrono::Duration::minutes(15)).timestamp_millis()),
            "hourly" => Some((now + chrono::Duration::hours(1)).timestamp_millis()),
            "every_6h" => Some((now + chrono::Duration::hours(6)).timestamp_millis()),
            "weekly" => {
                let h = (self.run_at_hour_utc.min(23)) as u32;
                let m = (self.run_at_minute.min(59)) as u32;
                let today_target = now
                    .date_naive()
                    .and_hms_opt(h, m, 0)
                    .map(|ndt| chrono::DateTime::<chrono::Utc>::from_naive_utc_and_offset(ndt, chrono::Utc))
                    .unwrap_or(now);
                let next = if today_target > now {
                    today_target
                } else {
                    today_target + chrono::Duration::days(7)
                };
                Some(next.timestamp_millis())
            }
            _ => {
                // "nightly"
                let h = (self.run_at_hour_utc.min(23)) as u32;
                let m = (self.run_at_minute.min(59)) as u32;
                let today_target = now
                    .date_naive()
                    .and_hms_opt(h, m, 0)
                    .map(|ndt| chrono::DateTime::<chrono::Utc>::from_naive_utc_and_offset(ndt, chrono::Utc))
                    .unwrap_or(now);
                let next = if today_target > now {
                    today_target
                } else {
                    today_target + chrono::Duration::days(1)
                };
                Some(next.timestamp_millis())
            }
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DistillRunRecord {
    pub run_id: String,
    pub trigger: String, // "scheduled" | "manual"
    pub bucket: String,
    pub epoch: u64,
    pub parent_epoch: u64,
    pub extractor: String,
    pub core_evaluated: usize,
    pub promoted_count: usize,
    pub shed_count: usize,
    pub edges_linked: usize,
    pub created_memory_ids: Vec<String>,
    pub shed_memory_ids: Vec<String>,
    pub started_at_ms: i64,
    pub duration_ms: u64,
    #[serde(default)]
    pub note: Option<String>,
}

// ---------------------------------------------------------------------------
// Unified Jobs Ledger & External Storage Ingestion
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JobKind {
    Ingest,
    Distill,
    Verify,
    Compact,
    Reembed,
}

impl JobKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            JobKind::Ingest => "ingest",
            JobKind::Distill => "distill",
            JobKind::Verify => "verify",
            JobKind::Compact => "compact",
            JobKind::Reembed => "reembed",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JobStatus {
    Running,
    Succeeded,
    Partial,
    Failed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JobItemStatus {
    Succeeded,
    Unchanged,
    Skipped,
    Deleted,
    Failed,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JobItemOutcome {
    pub key: String,
    #[serde(default)]
    pub source_uri: Option<String>,
    pub status: JobItemStatus,
    #[serde(default)]
    pub chunks_created: usize,
    #[serde(default)]
    pub byte_len: u64,
    #[serde(default)]
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JobRecord {
    pub job_id: String,
    pub kind: JobKind,
    pub status: JobStatus,
    pub bucket: String,
    #[serde(default)]
    pub source_uri: Option<String>,
    #[serde(default)]
    pub source_id: Option<String>,
    #[serde(default)]
    pub storage_mode: Option<StorageMode>,
    pub started_at_ms: i64,
    #[serde(default)]
    pub finished_at_ms: Option<i64>,
    #[serde(default)]
    pub duration_ms: f64,
    #[serde(default)]
    pub total_items: usize,
    #[serde(default)]
    pub succeeded_count: usize,
    #[serde(default)]
    pub unchanged_count: usize,
    #[serde(default)]
    pub skipped_count: usize,
    #[serde(default)]
    pub deleted_count: usize,
    #[serde(default)]
    pub failed_count: usize,
    #[serde(default)]
    pub chunks_created: usize,
    #[serde(default)]
    pub summary: String,
    #[serde(default)]
    pub error: Option<String>,
    #[serde(default)]
    pub items: Vec<JobItemOutcome>,
    #[serde(default)]
    pub logs: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IngestSourceRequest {
    pub source_uri: String,
    #[serde(default = "default_bucket_name")]
    pub bucket: String,
    /// Optional registered data source ID (enables delete reconciliation for removed files).
    #[serde(default)]
    pub source_id: Option<String>,
    /// Optional explicit list of local file paths (or relative paths under `source_uri`) for
    /// multi-file in-place selection without copying files.
    #[serde(default)]
    pub selected_paths: Vec<String>,
    /// When true (default), files stay in place on disk/S3/GCS and Ruminex stores `source_uri` + byte offsets.
    /// When false, file bytes are copied into local BLAKE3 CAS pack segments.
    #[serde(default = "default_true_val")]
    pub keep_in_place: bool,
    #[serde(default)]
    pub include_globs: Vec<String>,
    #[serde(default)]
    pub exclude_globs: Vec<String>,
    #[serde(default)]
    pub metadata: Metadata,
    #[serde(default = "default_true_val")]
    pub index_now: bool,
    /// Optional max file size in bytes (default 25 MB).
    #[serde(default)]
    pub max_file_bytes: Option<u64>,
    /// Extract readable text/docs inside `.zip` archives (default true).
    #[serde(default = "default_true_val")]
    pub extract_archives: bool,
    /// Use configured Vision LLM or local `tesseract` OCR on images (default true).
    #[serde(default = "default_true_val")]
    pub enable_vision_ocr: bool,
    /// When true, re-extract and re-index files even when their BLAKE3 content hash is unchanged
    /// (useful after configuring a new Vision/OCR LLM or updating extraction settings).
    #[serde(default)]
    pub force_reingest: bool,
}

// ---------------------------------------------------------------------------
// Persistent Data Sources Registry & Live Watch Configuration
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DataSourceRecord {
    pub source_id: String,
    pub name: String,
    pub bucket: String,
    pub source_uri: String,
    pub connector: String,
    #[serde(default)]
    pub selected_paths: Vec<String>,
    #[serde(default = "default_true_val")]
    pub keep_in_place: bool,
    #[serde(default)]
    pub watch_enabled: bool,
    #[serde(default = "default_true_val")]
    pub extract_archives: bool,
    #[serde(default = "default_true_val")]
    pub enable_vision_ocr: bool,
    #[serde(default)]
    pub include_globs: Vec<String>,
    #[serde(default)]
    pub exclude_globs: Vec<String>,
    #[serde(default)]
    pub metadata: Metadata,
    pub created_at_ms: i64,
    #[serde(default)]
    pub last_sync_at_ms: Option<i64>,
    #[serde(default)]
    pub last_job_id: Option<String>,
    #[serde(default)]
    pub last_status: Option<JobStatus>,
    #[serde(default)]
    pub last_summary: Option<String>,
    #[serde(default)]
    pub doc_count: usize,
    #[serde(default)]
    pub chunk_count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CreateDataSourceRequest {
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default = "default_bucket_name")]
    pub bucket: String,
    pub source_uri: String,
    #[serde(default)]
    pub selected_paths: Vec<String>,
    #[serde(default = "default_true_val")]
    pub keep_in_place: bool,
    #[serde(default)]
    pub watch_enabled: bool,
    #[serde(default = "default_true_val")]
    pub extract_archives: bool,
    #[serde(default = "default_true_val")]
    pub enable_vision_ocr: bool,
    #[serde(default)]
    pub include_globs: Vec<String>,
    #[serde(default)]
    pub exclude_globs: Vec<String>,
    #[serde(default)]
    pub metadata: Metadata,
    #[serde(default = "default_true_val")]
    pub sync_now: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UpdateDataSourceRequest {
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub watch_enabled: Option<bool>,
    #[serde(default)]
    pub keep_in_place: Option<bool>,
    #[serde(default)]
    pub extract_archives: Option<bool>,
    #[serde(default)]
    pub enable_vision_ocr: Option<bool>,
    #[serde(default)]
    pub include_globs: Option<Vec<String>>,
    #[serde(default)]
    pub exclude_globs: Option<Vec<String>>,
    #[serde(default)]
    pub selected_paths: Option<Vec<String>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShedStaleReport {
    pub bucket: String,
    pub shed_count: usize,
    pub skipped_locked: usize,
    pub shed_memory_ids: Vec<String>,
}

fn default_bucket_name() -> String {
    "default".to_string()
}

fn default_true_val() -> bool {
    true
}

pub fn validate_bucket(bucket: &str) -> Result<()> {
    if bucket.is_empty() || bucket.len() > 128 {
        return Err(RuminexError::InvalidInput(
            "bucket name must be between 1 and 128 characters".to_string(),
        ));
    }
    if bucket == "." || bucket == ".." || bucket.contains("..") {
        return Err(RuminexError::InvalidInput(format!(
            "invalid bucket name '{bucket}'"
        )));
    }
    if !bucket
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
    {
        return Err(RuminexError::InvalidInput(format!(
            "bucket name '{bucket}' may only contain ASCII alphanumeric, '-', '_', '.'"
        )));
    }
    Ok(())
}

pub fn validate_key(key: &str) -> Result<()> {
    if key.is_empty() || key.contains('\0') {
        return Err(RuminexError::InvalidInput(
            "object key must be non-empty and must not contain NUL bytes".to_string(),
        ));
    }
    Ok(())
}

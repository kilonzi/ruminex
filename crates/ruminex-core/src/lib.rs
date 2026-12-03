pub mod cas;
pub mod catalog;
pub mod chunker;
pub mod embedder;
pub mod error;
pub mod lexical;
pub mod ruminate;
pub mod schema;
pub mod store;
pub mod types;
pub mod vectors;

pub use embedder::{
    Embedder, EmbedderConfig, EmbedderInfo, LocalDeterministicEmbedder, OpenAiCompatibleEmbedder,
    DEFAULT_EMBEDDING_DIM,
};
pub use error::{Result, RuminexError};
pub use ruminate::{
    build_knowledge_extractor, canonical_statement_hash, ExtractiveSynthesizer,
    HttpLlmKnowledgeExtractor, KnowledgeExtractor, LocalKnowledgeExtractor, Synthesizer,
};
pub use store::MemoryStore;
pub use types::{
    compute_vitality, AtomicStatementCandidate, BucketGraph, BucketTelemetry, CachedProjection,
    ChunkRef, CompactReport, ConsolidationCandidate, CoreChunkItem, CreateDerivedMemoryRequest,
    DistillPreview, DistillPreviewGroup, DistillRunRecord, DistillSchedule, EdgeKind,
    EpisodeResult, EpisodeTurn, EpochRecord, EpochSnapshot, ExpandedSpanItem, ExpandedSpanWindow,
    ExtractedKnowledge, ExtractorConfig, ExtractorInfo, GraphEdge, GraphNode, IndexStatus,
    IndexStatusInfo, LineageView, MemoryTier, Metadata, NeighborItem, NeighborsView,
    ObjectManifest, ObjectSummary, ObjectVersion, ObjectVersionRecord, ProjectedRow,
    PutEpisodeRequest, QueryTrace, RankDelta, RecallHit, RecallOptions, RecallResponse,
    ReplayDiffReport, ReplayQueryDiff, ReplayQueryResult, ReplayRunReport, ReplaySuiteEntry,
    RoutingCluster, RuminationMode, RuminationOptions, RuminationRun, SchemaDefinition,
    SchemaFieldSpec, SchemaQueryOptions, SchemaQueryResult, SchemaRegistration, SnapshotSummary,
    SourceRef, SpanHitStat, SpanRecord, StoreStats, Tier1Memory, TierPolicy,
    UpdateDerivedMemoryRequest, VerifyReport,
};

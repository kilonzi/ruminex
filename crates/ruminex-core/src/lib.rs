pub mod cas;
pub mod catalog;
pub mod chunker;
pub mod embedder;
pub mod error;
pub mod extractor;
pub mod lexical;
pub mod ruminate;
pub mod schema;
pub mod storage;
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
pub use storage::{
    connector_for_uri, local_path_to_uri, read_source_uri_bytes, read_source_uri_range, uri_scheme,
    uri_to_local_path, LocalFolderConnector, SourceEntry, StorageConnector,
};
pub use store::MemoryStore;
pub use types::{
    compute_vitality, AtomicStatementCandidate, BucketGraph, BucketTelemetry, CachedProjection,
    ChunkRef, CompactReport, ConsolidationCandidate, CoreChunkItem, CreateDataSourceRequest,
    CreateDerivedMemoryRequest, DataSourceRecord, DistillPreview, DistillPreviewGroup,
    DistillRunRecord, DistillSchedule, EdgeKind, EpisodeResult, EpisodeTurn, EpochRecord,
    EpochSnapshot, ExpandedSpanItem, ExpandedSpanWindow, ExtractedKnowledge, ExtractorConfig,
    ExtractorInfo, GraphEdge, GraphNode, IndexStatus, IndexStatusInfo, IngestSourceRequest,
    JobItemOutcome, JobItemStatus, JobKind, JobRecord, JobStatus, LineageView, MemoryTier,
    Metadata, NeighborItem, NeighborsView, ObjectManifest, ObjectSummary, ObjectVersion,
    ObjectVersionRecord, ProjectedRow, PutEpisodeRequest, QueryTrace, RankDelta, RecallHit,
    RecallOptions, RecallResponse, ReplayDiffReport, ReplayQueryDiff, ReplayQueryResult,
    ReplayRunReport, ReplaySuiteEntry, RoutingCluster, RuminationMode, RuminationOptions,
    RuminationRun, SchemaDefinition, SchemaFieldSpec, SchemaQueryOptions, SchemaQueryResult,
    SchemaRegistration, ShedStaleReport, SnapshotSummary, SourceRef, SpanHitStat, SpanRecord,
    StorageMode, StoreStats, Tier1Memory, TierPolicy, UpdateDataSourceRequest,
    UpdateDerivedMemoryRequest, VerifyReport,
};

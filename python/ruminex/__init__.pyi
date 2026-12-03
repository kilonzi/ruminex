from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator, Literal, Mapping, Sequence

IndexStatus = Literal["pending", "indexed", "failed", "unsupported"]
TierPolicy = Literal["derived_only", "ingested_only", "derived_then_ingested"]
MemoryTier = Literal["derived", "ingested"]
RuminationMode = Literal["consolidate_and_prune", "retire_stale", "reembed"]
EdgeKind = Literal[
    "DERIVED_FROM",
    "CO_OCCURS_IN_QUERY",
    "SUPERSEDED_BY",
    "RELATES_TO",
    "REFINED_BY",
]

class RuminexError(Exception): ...
class NotFoundError(RuminexError): ...
class CorruptDataError(RuminexError): ...
class InvalidInputError(RuminexError): ...

@dataclass(frozen=True)
class ObjectVersion:
    bucket: str
    key: str
    version_id: str
    manifest_hash: str
    content_hash: str
    byte_len: int
    content_type: str
    index_status: IndexStatus
    span_count: int
    created_at_ms: int
    ingested_epoch: int

@dataclass(frozen=True)
class IndexStatusInfo:
    bucket: str
    key: str
    version_id: str
    index_status: IndexStatus
    span_count: int
    error: str | None
    manifest_hash: str

@dataclass(frozen=True)
class SourceRef:
    bucket: str
    key: str
    version_id: str
    span_id: str
    byte_start: int
    byte_end: int
    char_start: int
    char_end: int
    page: int | None = None
    time_start_ms: int | None = None
    time_end_ms: int | None = None

@dataclass(frozen=True)
class Span:
    span_id: str
    ordinal: int
    source_ref: SourceRef
    content_hash: str
    section: str | None
    preview: str
    metadata: dict[str, str]
    vector_slot: int | None
    ingested_epoch: int
    superseded_epoch: int | None

@dataclass(frozen=True)
class Tier1Memory:
    memory_id: str
    bucket: str
    kind: str
    text: str
    confidence: float
    rumination_epoch: int
    stale: bool
    stale_epoch: int | None
    stale_reason: str | None
    retired: bool
    retired_epoch: int | None
    hit_count: int
    miss_streak: int
    created_at_ms: int
    last_hit_at_ms: int | None
    source_refs: list[SourceRef]
    metadata: dict[str, str]
    cluster_tags: list[str]

@dataclass(frozen=True)
class GraphEdge:
    edge_id: str
    bucket: str
    kind: EdgeKind
    from_id: str
    to_id: str
    weight: float
    epoch: int
    created_at_ms: int
    metadata: dict[str, str]

@dataclass(frozen=True)
class LineageView:
    bucket: str
    memory_id: str
    memory: Tier1Memory | None
    stale: bool
    retired: bool
    source_refs: list[SourceRef]
    derived_from: list[GraphEdge]
    co_occurs_in_query: list[GraphEdge]
    superseded_by: list[GraphEdge]
    relates_to: list[GraphEdge]
    refined_by: list[GraphEdge]

@dataclass(frozen=True)
class ObjectSummary:
    bucket: str
    key: str
    latest_version_id: str
    version_count: int
    span_count: int
    byte_len: int
    content_type: str
    content_hash: str
    index_status: IndexStatus
    metadata: dict[str, str]
    created_at_ms: int
    ingested_epoch: int

@dataclass(frozen=True)
class ExpandedSpanItem:
    span: Span
    text: str
    is_target: bool

@dataclass(frozen=True)
class ExpandedSpanWindow:
    bucket: str
    key: str
    version_id: str
    target_span_id: str
    total_spans_in_version: int
    spans: list[ExpandedSpanItem]

@dataclass(frozen=True)
class NeighborItem:
    node_id: str
    node_kind: str
    edge_kind: EdgeKind
    direction: str
    weight: float
    label: str
    text: str
    stale: bool
    retired: bool
    source_refs: list[SourceRef]

@dataclass(frozen=True)
class NeighborsView:
    bucket: str
    node_id: str
    neighbors: list[NeighborItem]

@dataclass(frozen=True)
class GraphNode:
    id: str
    kind: str
    label: str
    text: str
    status: str
    hits: int
    confidence: float
    epoch: int
    metadata: dict[str, str]
    source_refs: list[SourceRef]

@dataclass(frozen=True)
class BucketGraph:
    bucket: str
    epoch: int
    nodes: list[GraphNode]
    edges: list[GraphEdge]

@dataclass(frozen=True)
class EpochSnapshot:
    bucket: str
    epoch: int
    current_epoch: int
    tier1_active: int
    tier1_stale: int
    tier1_retired: int
    tier1_hits: int
    tier1_bytes: int
    tier2_objects: int
    tier2_spans: int
    tier2_hits: int
    tier2_bytes: int
    escalations: int
    candidates_pruned: int
    candidates_scanned: int
    tier1_avg_latency_ms: float
    tier2_avg_latency_ms: float
    domains: dict[str, int]
    hot_candidates: int

@dataclass(frozen=True)
class ConsolidationCandidate:
    bucket: str
    span_id: str
    hit_count: int
    last_hit_ms: int
    recent_queries: list[str]
    co_occurring_spans: list[tuple[str, int]]
    source_ref: SourceRef | None
    preview: str | None

@dataclass(frozen=True)
class SchemaFieldSpec:
    name: str
    field_type: str = "string"
    required: bool = False
    json_path: str | None = None
    regex: str | None = None
    section_heading: str | None = None
    key_prefix: str | None = None
    default: Any = None

@dataclass(frozen=True)
class SchemaDefinition:
    bucket: str
    name: str
    version: str
    schema_hash: str
    fields: list[SchemaFieldSpec]
    description: str | None
    created_at_ms: int

@dataclass(frozen=True)
class ProjectedRow:
    key: str
    version_id: str
    version_hash: str
    span_id: str
    score: float
    fields: dict[str, Any]
    valid: bool
    validation_errors: list[str]
    source_ref: SourceRef
    cache_hit: bool

@dataclass(frozen=True)
class SchemaQueryResult:
    query: str
    bucket: str
    schema_name: str
    schema_version: str
    schema_hash: str
    strict: bool
    cache_hits: int
    cache_misses: int
    latency_ms: float
    rows: list[ProjectedRow]
    def __iter__(self) -> Iterator[ProjectedRow]: ...
    def __len__(self) -> int: ...
    def __getitem__(self, idx: int) -> ProjectedRow: ...

@dataclass(frozen=True)
class RuminationRun:
    epoch: int
    parent_epoch: int
    bucket: str
    mode: RuminationMode
    consolidated_memories: int
    retired_memories: int
    clusters_updated: int
    reembedded_count: int
    created_memory_ids: list[str]
    retired_memory_ids: list[str]
    created_at_ms: int

@dataclass(frozen=True)
class EpochRecord:
    epoch: int
    parent_epoch: int
    bucket: str
    mode: str
    consolidated_memories: int
    retired_memories: int
    clusters_updated: int
    reembedded_count: int
    created_at_ms: int

@dataclass(frozen=True)
class RecallHit:
    id: str
    tier: MemoryTier
    score: float
    lexical_score: float
    vector_score: float
    confidence: float
    text: str
    evidence: str | None
    source_refs: list[SourceRef]
    metadata: dict[str, str]
    stale: bool
    related_ids: list[str]

@dataclass(frozen=True)
class RecallResult:
    query: str
    bucket: str
    epoch: int
    tier_policy: TierPolicy
    served_tier: MemoryTier
    escalated: bool
    candidates_scanned: int
    candidates_pruned: int
    latency_ms: float
    hits: list[RecallHit]
    def __iter__(self) -> Iterator[RecallHit]: ...
    def __len__(self) -> int: ...
    def __getitem__(self, idx: int) -> RecallHit: ...

@dataclass(frozen=True)
class ReplayQueryResult:
    query: str
    bucket: str
    epoch: int
    served_tier: MemoryTier
    escalated: bool
    hit_ids: list[str]
    scores: list[float]
    source_refs: list[SourceRef]
    candidates_scanned: int
    candidates_pruned: int
    latency_ms: float

@dataclass(frozen=True)
class ReplayRunReport:
    epoch: int
    total_queries: int
    hit_rate: float
    tier1_hit_rate: float
    escalation_rate: float
    total_pruned_candidates: int
    total_scanned_candidates: int
    p50_latency_ms: float
    p95_latency_ms: float
    results: list[ReplayQueryResult]

@dataclass(frozen=True)
class RankDelta:
    id: str
    baseline_rank: int | None
    target_rank: int | None
    rank_delta: int
    baseline_score: float | None
    target_score: float | None

@dataclass(frozen=True)
class ReplayQueryDiff:
    query: str
    bucket: str
    baseline_tier: MemoryTier
    target_tier: MemoryTier
    baseline_escalated: bool
    target_escalated: bool
    gained_ids: list[str]
    lost_ids: list[str]
    rank_deltas: list[RankDelta]
    citations_preserved: bool
    baseline_source_refs: list[SourceRef]
    target_source_refs: list[SourceRef]
    baseline_pruned: int
    target_pruned: int
    baseline_latency_ms: float
    target_latency_ms: float

@dataclass(frozen=True)
class ReplayDiffReport:
    baseline_epoch: int
    target_epoch: int
    total_queries: int
    baseline_hit_rate: float
    target_hit_rate: float
    hit_rate_delta: float
    baseline_tier1_hit_rate: float
    target_tier1_hit_rate: float
    baseline_escalation_rate: float
    target_escalation_rate: float
    escalation_rate_delta: float
    baseline_pruned_candidates: int
    target_pruned_candidates: int
    pruned_candidates_delta: int
    baseline_p95_latency_ms: float
    target_p95_latency_ms: float
    all_citations_preserved: bool
    query_diffs: list[ReplayQueryDiff]

@dataclass(frozen=True)
class EmbedderInfo:
    name: str
    provider: str
    dim: int

@dataclass(frozen=True)
class LocalEmbedder:
    dim: int = 256

@dataclass(frozen=True)
class OpenAIEmbedder:
    model: str
    base_url: str = "https://api.openai.com/v1"
    api_key: str | None = None
    dim: int | None = None

EmbedderSpec = LocalEmbedder | OpenAIEmbedder | Callable[[list[str]], list[list[float]]]

@dataclass(frozen=True)
class StoreStats:
    store_id: str
    format_version: int
    current_epoch: int
    embedder_name: str
    embedding_dim: int
    bucket_count: int
    object_count: int
    version_count: int
    span_count: int
    tier1_active_count: int
    tier1_stale_count: int
    tier1_retired_count: int
    pending_index_count: int
    candidate_queue_depth: int
    total_recalls: int
    tier1_hits: int
    tier2_hits: int
    escalations: int
    total_pruned_candidates: int
    total_scanned_candidates: int
    tier1_bytes: int
    tier2_bytes: int
    tier1_avg_latency_ms: float
    tier2_avg_latency_ms: float
    unique_chunk_count: int
    pack_segment_count: int
    pack_bytes_on_disk: int
    catalog_bytes_on_disk: int

@dataclass(frozen=True)
class VerifyReport:
    ok: bool
    segments_checked: int
    chunks_verified: int
    manifests_verified: int
    versions_checked: int
    bytes_verified: int
    errors: list[str]

@dataclass(frozen=True)
class ExtractorInfo:
    kind: str
    name: str
    base_url: str | None = None
    model: str | None = None
    has_api_key: bool = False

@dataclass(frozen=True)
class DistillSchedule:
    enabled: bool = True
    cadence: str = "nightly"
    run_at_hour_utc: int = 2
    run_at_minute: int = 0
    bucket: str = "default"
    min_core_hits: int = 2
    shed_after_misses: int = 3
    min_vitality: float = 0.25
    max_candidates: int = 100
    last_run_ms: int | None = None
    next_run_ms: int | None = None

@dataclass(frozen=True)
class DistillRunRecord:
    run_id: str
    trigger: str
    bucket: str
    epoch: int
    parent_epoch: int
    extractor: str
    core_evaluated: int
    promoted_count: int
    shed_count: int
    edges_linked: int
    created_memory_ids: list[str]
    shed_memory_ids: list[str]
    started_at_ms: int
    duration_ms: int
    note: str | None = None

class MemoryStore:
    @classmethod
    def init(cls, path: str | Path) -> MemoryStore: ...
    @classmethod
    def open(
        cls,
        path: str | Path,
        *,
        create_if_missing: bool = True,
        embedder: EmbedderSpec | None = None,
        embedding_dim: int | None = None,
        embedder_name: str | None = None,
    ) -> MemoryStore: ...
    def embedder_info(self) -> EmbedderInfo: ...
    def set_embedder(
        self,
        embedder: EmbedderSpec,
        *,
        embedding_dim: int | None = None,
        embedder_name: str | None = None,
        reembed: bool = True,
    ) -> EmbedderInfo: ...
    @classmethod
    def connect(
        cls,
        url: str,
        *,
        token: str | None = None,
        timeout: float = 30.0,
    ) -> MemoryStore: ...
    def put_object(
        self,
        *,
        bucket: str = "default",
        key: str,
        data: bytes | str,
        metadata: Mapping[str, str] | None = None,
        index_now: bool = True,
    ) -> ObjectVersion: ...
    def delete_object(self, bucket: str, key: str) -> tuple[str, int]: ...
    def get_object(
        self,
        bucket: str,
        key: str,
        version_id: str | None = None,
    ) -> tuple[ObjectVersion, bytes]: ...
    def get_index_status(
        self,
        bucket: str,
        key: str,
        version_id: str | None = None,
    ) -> IndexStatusInfo: ...
    def get_spans(
        self,
        bucket: str,
        key: str,
        version_id: str | None = None,
    ) -> list[Span]: ...
    def index_pending(self, bucket: str | None = None) -> int: ...
    def recall(
        self,
        *,
        query: str,
        bucket: str = "default",
        filters: Mapping[str, str] | None = None,
        tier_policy: TierPolicy = "derived_then_ingested",
        min_confidence: float = 0.75,
        top_k: int = 8,
        exact: bool = False,
        hydrate_evidence: bool = False,
        log_replay: bool = False,
        at_epoch: int | None = None,
    ) -> RecallResult: ...
    def register_schema(
        self,
        *,
        bucket: str = "default",
        name: str,
        version: str,
        fields: Sequence[SchemaFieldSpec | Mapping[str, Any]],
        description: str | None = None,
    ) -> SchemaDefinition: ...
    def query_with_schema(
        self,
        *,
        query: str,
        bucket: str = "default",
        schema_name: str,
        schema_version: str,
        strict: bool = False,
        filters: Mapping[str, str] | None = None,
        top_k: int = 8,
    ) -> SchemaQueryResult: ...
    def create_derived_memory(
        self,
        *,
        bucket: str = "default",
        kind: str = "summary",
        text: str,
        confidence: float = 0.9,
        source_refs: Sequence[SourceRef | Mapping[str, Any]],
        metadata: Mapping[str, str] | None = None,
        cluster_tags: Sequence[str] | None = None,
    ) -> Tier1Memory: ...
    def list_memories(
        self,
        bucket: str = "default",
        *,
        include_retired: bool = False,
    ) -> list[Tier1Memory]: ...
    def retire_memory(self, bucket: str, memory_id: str) -> Tier1Memory: ...
    def list_candidates(
        self,
        bucket: str = "default",
        *,
        limit: int = 50,
    ) -> list[ConsolidationCandidate]: ...
    def get_lineage(
        self,
        memory_id: str,
        *,
        bucket: str | None = None,
    ) -> LineageView: ...
    def ruminate(
        self,
        *,
        bucket: str = "default",
        mode: RuminationMode = "consolidate_and_prune",
        max_candidates: int = 250,
        min_hits_to_consolidate: int = 2,
        retire_miss_threshold: int = 3,
        retire_unused: bool = False,
    ) -> RuminationRun: ...
    def record_replay_suite(
        self,
        suite_path: str | Path,
        *,
        bucket: str | None = None,
    ) -> int: ...
    def replay_run(self, suite_path: str | Path, *, epoch: int) -> ReplayRunReport: ...
    def replay_diff(
        self,
        *,
        baseline_epoch: int,
        target_epoch: int,
        bucket: str | None = None,
        suite: Sequence[Mapping[str, Any]] | None = None,
    ) -> ReplayDiffReport: ...
    def epochs(self) -> list[EpochRecord]: ...
    def list_objects(self, bucket: str = "default") -> list[ObjectSummary]: ...
    def list_schemas(self, bucket: str = "default") -> list[SchemaDefinition]: ...
    def expand_span(
        self,
        *,
        bucket: str = "default",
        key: str,
        version_id: str,
        span_id: str,
        before: int = 1,
        after: int = 1,
    ) -> ExpandedSpanWindow: ...
    def neighbors(
        self,
        node_id: str,
        *,
        bucket: str = "default",
        limit: int = 12,
    ) -> NeighborsView: ...
    def bucket_graph(self, bucket: str = "default") -> BucketGraph: ...
    def epoch_snapshot(self, epoch: int, *, bucket: str = "default") -> EpochSnapshot: ...
    def restore_memory(self, bucket: str, memory_id: str) -> Tier1Memory: ...
    def get_distill_schedule(self) -> DistillSchedule: ...
    def set_distill_schedule(self, schedule: DistillSchedule) -> DistillSchedule: ...
    def list_distill_runs(self, *, limit: int = 30) -> list[DistillRunRecord]: ...
    def distill(
        self,
        *,
        bucket: str = "default",
        trigger: str = "manual",
        min_core_hits: int | None = None,
        shed_after_misses: int | None = None,
        max_candidates: int | None = None,
        retire_unused: bool = True,
    ) -> DistillRunRecord: ...
    def extractor_info(self) -> ExtractorInfo: ...
    def set_extractor(
        self,
        *,
        kind: str = "local",
        base_url: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
    ) -> ExtractorInfo: ...
    def stats(self) -> StoreStats: ...
    def verify(self) -> VerifyReport: ...

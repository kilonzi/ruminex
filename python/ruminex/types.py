from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

IndexStatus = Literal["pending", "indexed", "failed", "unsupported"]
TierPolicy = Literal["derived_only", "ingested_only", "derived_then_ingested", "blended"]
MemoryTier = Literal["derived", "ingested"]
RuminationMode = Literal["consolidate_and_prune", "retire_stale", "reembed"]
EdgeKind = Literal[
    "DERIVED_FROM",
    "CO_OCCURS_IN_QUERY",
    "SUPERSEDED_BY",
    "RELATES_TO",
    "REFINED_BY",
    "SUPERSEDES",
]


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

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ObjectVersion:
        return cls(
            bucket=d["bucket"],
            key=d["key"],
            version_id=d["version_id"],
            manifest_hash=d["manifest_hash"],
            content_hash=d["content_hash"],
            byte_len=int(d["byte_len"]),
            content_type=d["content_type"],
            index_status=d["index_status"],
            span_count=int(d["span_count"]),
            created_at_ms=int(d["created_at_ms"]),
            ingested_epoch=int(d["ingested_epoch"]),
        )


@dataclass(frozen=True)
class IndexStatusInfo:
    bucket: str
    key: str
    version_id: str
    index_status: IndexStatus
    span_count: int
    error: str | None
    manifest_hash: str

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> IndexStatusInfo:
        return cls(
            bucket=d["bucket"],
            key=d["key"],
            version_id=d["version_id"],
            index_status=d["index_status"],
            span_count=int(d["span_count"]),
            error=d.get("error"),
            manifest_hash=d["manifest_hash"],
        )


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

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "bucket": self.bucket,
            "key": self.key,
            "version_id": self.version_id,
            "span_id": self.span_id,
            "byte_start": self.byte_start,
            "byte_end": self.byte_end,
            "char_start": self.char_start,
            "char_end": self.char_end,
        }
        if self.page is not None:
            d["page"] = self.page
        if self.time_start_ms is not None:
            d["time_start_ms"] = self.time_start_ms
        if self.time_end_ms is not None:
            d["time_end_ms"] = self.time_end_ms
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> SourceRef:
        return cls(
            bucket=d["bucket"],
            key=d["key"],
            version_id=d["version_id"],
            span_id=d["span_id"],
            byte_start=int(d["byte_start"]),
            byte_end=int(d["byte_end"]),
            char_start=int(d["char_start"]),
            char_end=int(d["char_end"]),
            page=d.get("page"),
            time_start_ms=d.get("time_start_ms"),
            time_end_ms=d.get("time_end_ms"),
        )


@dataclass(frozen=True)
class Span:
    span_id: str
    ordinal: int
    source_ref: SourceRef
    content_hash: str
    section: str | None
    preview: str
    metadata: dict[str, str] = field(default_factory=dict)
    vector_slot: int | None = None
    ingested_epoch: int = 1
    superseded_epoch: int | None = None

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Span:
        return cls(
            span_id=d["span_id"],
            ordinal=int(d["ordinal"]),
            source_ref=SourceRef.from_dict(d["source_ref"]),
            content_hash=d["content_hash"],
            section=d.get("section"),
            preview=d["preview"],
            metadata=dict(d.get("metadata") or {}),
            vector_slot=d.get("vector_slot"),
            ingested_epoch=int(d.get("ingested_epoch", 1)),
            superseded_epoch=d.get("superseded_epoch"),
        )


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
    title: str = ""
    facts: list[str] = field(default_factory=list)
    entities: list[str] = field(default_factory=list)
    extractor: str = ""
    statement_hash: str = ""
    reinforcement_count: int = 1
    vitality: float = 1.0

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Tier1Memory:
        return cls(
            memory_id=d["memory_id"],
            bucket=d["bucket"],
            kind=d["kind"],
            text=d["text"],
            confidence=float(d["confidence"]),
            rumination_epoch=int(d["rumination_epoch"]),
            stale=bool(d["stale"]),
            stale_epoch=d.get("stale_epoch"),
            stale_reason=d.get("stale_reason"),
            retired=bool(d["retired"]),
            retired_epoch=d.get("retired_epoch"),
            hit_count=int(d["hit_count"]),
            miss_streak=int(d["miss_streak"]),
            created_at_ms=int(d["created_at_ms"]),
            last_hit_at_ms=d.get("last_hit_at_ms"),
            source_refs=[SourceRef.from_dict(r) for r in d.get("source_refs") or []],
            metadata=dict(d.get("metadata") or {}),
            cluster_tags=list(d.get("cluster_tags") or []),
            title=str(d.get("title") or ""),
            facts=list(d.get("facts") or []),
            entities=list(d.get("entities") or []),
            extractor=str(d.get("extractor") or ""),
            statement_hash=str(d.get("statement_hash") or ""),
            reinforcement_count=int(d.get("reinforcement_count", 1)),
            vitality=float(d.get("vitality", 1.0)),
        )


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

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> GraphEdge:
        return cls(
            edge_id=d["edge_id"],
            bucket=d["bucket"],
            kind=d["kind"],
            from_id=d["from_id"],
            to_id=d["to_id"],
            weight=float(d["weight"]),
            epoch=int(d["epoch"]),
            created_at_ms=int(d["created_at_ms"]),
            metadata=dict(d.get("metadata") or {}),
        )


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
    relates_to: list[GraphEdge] = field(default_factory=list)
    refined_by: list[GraphEdge] = field(default_factory=list)
    supersedes: list[GraphEdge] = field(default_factory=list)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> LineageView:
        return cls(
            bucket=d["bucket"],
            memory_id=d["memory_id"],
            memory=Tier1Memory.from_dict(d["memory"]) if d.get("memory") else None,
            stale=bool(d["stale"]),
            retired=bool(d["retired"]),
            source_refs=[SourceRef.from_dict(r) for r in d.get("source_refs") or []],
            derived_from=[GraphEdge.from_dict(e) for e in d.get("derived_from") or []],
            co_occurs_in_query=[
                GraphEdge.from_dict(e) for e in d.get("co_occurs_in_query") or []
            ],
            superseded_by=[GraphEdge.from_dict(e) for e in d.get("superseded_by") or []],
            relates_to=[GraphEdge.from_dict(e) for e in d.get("relates_to") or []],
            refined_by=[GraphEdge.from_dict(e) for e in d.get("refined_by") or []],
            supersedes=[GraphEdge.from_dict(e) for e in d.get("supersedes") or []],
        )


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

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ObjectSummary:
        return cls(
            bucket=d["bucket"],
            key=d["key"],
            latest_version_id=d["latest_version_id"],
            version_count=int(d["version_count"]),
            span_count=int(d["span_count"]),
            byte_len=int(d["byte_len"]),
            content_type=d["content_type"],
            content_hash=d["content_hash"],
            index_status=d["index_status"],
            metadata=dict(d.get("metadata") or {}),
            created_at_ms=int(d["created_at_ms"]),
            ingested_epoch=int(d["ingested_epoch"]),
        )


@dataclass(frozen=True)
class ExpandedSpanItem:
    span: Span
    text: str
    is_target: bool

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ExpandedSpanItem:
        return cls(
            span=Span.from_dict(d["span"]),
            text=str(d["text"]),
            is_target=bool(d["is_target"]),
        )


@dataclass(frozen=True)
class ExpandedSpanWindow:
    bucket: str
    key: str
    version_id: str
    target_span_id: str
    total_spans_in_version: int
    spans: list[ExpandedSpanItem]

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ExpandedSpanWindow:
        return cls(
            bucket=d["bucket"],
            key=d["key"],
            version_id=d["version_id"],
            target_span_id=d["target_span_id"],
            total_spans_in_version=int(d["total_spans_in_version"]),
            spans=[ExpandedSpanItem.from_dict(s) for s in d.get("spans") or []],
        )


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

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> NeighborItem:
        return cls(
            node_id=d["node_id"],
            node_kind=d["node_kind"],
            edge_kind=d["edge_kind"],
            direction=d["direction"],
            weight=float(d["weight"]),
            label=d["label"],
            text=d["text"],
            stale=bool(d["stale"]),
            retired=bool(d["retired"]),
            source_refs=[SourceRef.from_dict(r) for r in d.get("source_refs") or []],
        )


@dataclass(frozen=True)
class NeighborsView:
    bucket: str
    node_id: str
    neighbors: list[NeighborItem]

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> NeighborsView:
        return cls(
            bucket=d["bucket"],
            node_id=d["node_id"],
            neighbors=[NeighborItem.from_dict(n) for n in d.get("neighbors") or []],
        )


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
    title: str = ""
    vitality: float = 1.0
    miss_streak: int = 0
    entities: list[str] = field(default_factory=list)
    facts_count: int = 0
    statement_kind: str = ""
    reinforcement_count: int = 1

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> GraphNode:
        return cls(
            id=d["id"],
            kind=d["kind"],
            label=d["label"],
            text=d["text"],
            status=d["status"],
            hits=int(d["hits"]),
            confidence=float(d["confidence"]),
            epoch=int(d["epoch"]),
            metadata=dict(d.get("metadata") or {}),
            source_refs=[SourceRef.from_dict(r) for r in d.get("source_refs") or []],
            title=str(d.get("title") or ""),
            vitality=float(d.get("vitality", 1.0)),
            miss_streak=int(d.get("miss_streak", 0)),
            entities=list(d.get("entities") or []),
            facts_count=int(d.get("facts_count", 0)),
            statement_kind=str(d.get("statement_kind") or ""),
            reinforcement_count=int(d.get("reinforcement_count", 1)),
        )


@dataclass(frozen=True)
class BucketGraph:
    bucket: str
    epoch: int
    nodes: list[GraphNode]
    edges: list[GraphEdge]

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> BucketGraph:
        return cls(
            bucket=d["bucket"],
            epoch=int(d["epoch"]),
            nodes=[GraphNode.from_dict(n) for n in d.get("nodes") or []],
            edges=[GraphEdge.from_dict(e) for e in d.get("edges") or []],
        )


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

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> EpochSnapshot:
        return cls(
            bucket=d["bucket"],
            epoch=int(d["epoch"]),
            current_epoch=int(d["current_epoch"]),
            tier1_active=int(d["tier1_active"]),
            tier1_stale=int(d["tier1_stale"]),
            tier1_retired=int(d["tier1_retired"]),
            tier1_hits=int(d["tier1_hits"]),
            tier1_bytes=int(d["tier1_bytes"]),
            tier2_objects=int(d["tier2_objects"]),
            tier2_spans=int(d["tier2_spans"]),
            tier2_hits=int(d["tier2_hits"]),
            tier2_bytes=int(d["tier2_bytes"]),
            escalations=int(d["escalations"]),
            candidates_pruned=int(d["candidates_pruned"]),
            candidates_scanned=int(d["candidates_scanned"]),
            tier1_avg_latency_ms=float(d["tier1_avg_latency_ms"]),
            tier2_avg_latency_ms=float(d["tier2_avg_latency_ms"]),
            domains={str(k): int(v) for k, v in (d.get("domains") or {}).items()},
            hot_candidates=int(d["hot_candidates"]),
        )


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

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ConsolidationCandidate:
        return cls(
            bucket=d["bucket"],
            span_id=d["span_id"],
            hit_count=int(d["hit_count"]),
            last_hit_ms=int(d["last_hit_ms"]),
            recent_queries=list(d.get("recent_queries") or []),
            co_occurring_spans=[
                (str(a), int(b)) for a, b in (d.get("co_occurring_spans") or [])
            ],
            source_ref=SourceRef.from_dict(d["source_ref"]) if d.get("source_ref") else None,
            preview=d.get("preview"),
        )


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

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "field_type": self.field_type,
            "required": self.required,
            "json_path": self.json_path,
            "regex": self.regex,
            "section_heading": self.section_heading,
            "key_prefix": self.key_prefix,
            "default": self.default,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> SchemaFieldSpec:
        return cls(
            name=d["name"],
            field_type=d.get("field_type", "string"),
            required=bool(d.get("required", False)),
            json_path=d.get("json_path"),
            regex=d.get("regex"),
            section_heading=d.get("section_heading"),
            key_prefix=d.get("key_prefix"),
            default=d.get("default"),
        )


@dataclass(frozen=True)
class SchemaDefinition:
    bucket: str
    name: str
    version: str
    schema_hash: str
    fields: list[SchemaFieldSpec]
    description: str | None
    created_at_ms: int

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> SchemaDefinition:
        return cls(
            bucket=d["bucket"],
            name=d["name"],
            version=d["version"],
            schema_hash=d["schema_hash"],
            fields=[SchemaFieldSpec.from_dict(f) for f in d.get("fields") or []],
            description=d.get("description"),
            created_at_ms=int(d["created_at_ms"]),
        )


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

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ProjectedRow:
        return cls(
            key=d["key"],
            version_id=d["version_id"],
            version_hash=d["version_hash"],
            span_id=d["span_id"],
            score=float(d["score"]),
            fields=dict(d.get("fields") or {}),
            valid=bool(d["valid"]),
            validation_errors=list(d.get("validation_errors") or []),
            source_ref=SourceRef.from_dict(d["source_ref"]),
            cache_hit=bool(d["cache_hit"]),
        )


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

    def __iter__(self):
        return iter(self.rows)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> ProjectedRow:
        return self.rows[idx]

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> SchemaQueryResult:
        return cls(
            query=d["query"],
            bucket=d["bucket"],
            schema_name=d["schema_name"],
            schema_version=d["schema_version"],
            schema_hash=d["schema_hash"],
            strict=bool(d["strict"]),
            cache_hits=int(d["cache_hits"]),
            cache_misses=int(d["cache_misses"]),
            latency_ms=float(d["latency_ms"]),
            rows=[ProjectedRow.from_dict(r) for r in d.get("rows") or []],
        )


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

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> RuminationRun:
        return cls(
            epoch=int(d["epoch"]),
            parent_epoch=int(d["parent_epoch"]),
            bucket=d["bucket"],
            mode=d["mode"],
            consolidated_memories=int(d["consolidated_memories"]),
            retired_memories=int(d["retired_memories"]),
            clusters_updated=int(d["clusters_updated"]),
            reembedded_count=int(d["reembedded_count"]),
            created_memory_ids=list(d.get("created_memory_ids") or []),
            retired_memory_ids=list(d.get("retired_memory_ids") or []),
            created_at_ms=int(d["created_at_ms"]),
        )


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

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> EpochRecord:
        return cls(**{k: d[k] for k in cls.__dataclass_fields__})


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
    related_ids: list[str] = field(default_factory=list)
    title: str = ""
    kind: str = ""
    facts: list[str] = field(default_factory=list)
    entities: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> RecallHit:
        return cls(
            id=d["id"],
            tier=d["tier"],
            score=float(d["score"]),
            lexical_score=float(d["lexical_score"]),
            vector_score=float(d["vector_score"]),
            confidence=float(d["confidence"]),
            text=d["text"],
            evidence=d.get("evidence"),
            source_refs=[SourceRef.from_dict(r) for r in d.get("source_refs") or []],
            metadata=dict(d.get("metadata") or {}),
            stale=bool(d.get("stale", False)),
            related_ids=list(d.get("related_ids") or []),
            title=str(d.get("title") or ""),
            kind=str(d.get("kind") or ""),
            facts=list(d.get("facts") or []),
            entities=list(d.get("entities") or []),
        )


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

    def __iter__(self):
        return iter(self.hits)

    def __len__(self) -> int:
        return len(self.hits)

    def __getitem__(self, idx: int) -> RecallHit:
        return self.hits[idx]

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> RecallResult:
        return cls(
            query=d["query"],
            bucket=d["bucket"],
            epoch=int(d["epoch"]),
            tier_policy=d["tier_policy"],
            served_tier=d["served_tier"],
            escalated=bool(d["escalated"]),
            candidates_scanned=int(d["candidates_scanned"]),
            candidates_pruned=int(d["candidates_pruned"]),
            latency_ms=float(d["latency_ms"]),
            hits=[RecallHit.from_dict(h) for h in d.get("hits") or []],
        )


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

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ReplayQueryResult:
        return cls(
            query=d["query"],
            bucket=d["bucket"],
            epoch=int(d["epoch"]),
            served_tier=d["served_tier"],
            escalated=bool(d["escalated"]),
            hit_ids=list(d.get("hit_ids") or []),
            scores=[float(x) for x in d.get("scores") or []],
            source_refs=[SourceRef.from_dict(r) for r in d.get("source_refs") or []],
            candidates_scanned=int(d["candidates_scanned"]),
            candidates_pruned=int(d["candidates_pruned"]),
            latency_ms=float(d["latency_ms"]),
        )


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

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ReplayRunReport:
        return cls(
            epoch=int(d["epoch"]),
            total_queries=int(d["total_queries"]),
            hit_rate=float(d["hit_rate"]),
            tier1_hit_rate=float(d["tier1_hit_rate"]),
            escalation_rate=float(d["escalation_rate"]),
            total_pruned_candidates=int(d["total_pruned_candidates"]),
            total_scanned_candidates=int(d["total_scanned_candidates"]),
            p50_latency_ms=float(d["p50_latency_ms"]),
            p95_latency_ms=float(d["p95_latency_ms"]),
            results=[ReplayQueryResult.from_dict(r) for r in d.get("results") or []],
        )


@dataclass(frozen=True)
class RankDelta:
    id: str
    baseline_rank: int | None
    target_rank: int | None
    rank_delta: int
    baseline_score: float | None
    target_score: float | None

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> RankDelta:
        return cls(
            id=d["id"],
            baseline_rank=d.get("baseline_rank"),
            target_rank=d.get("target_rank"),
            rank_delta=int(d["rank_delta"]),
            baseline_score=d.get("baseline_score"),
            target_score=d.get("target_score"),
        )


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

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ReplayQueryDiff:
        return cls(
            query=d["query"],
            bucket=d["bucket"],
            baseline_tier=d["baseline_tier"],
            target_tier=d["target_tier"],
            baseline_escalated=bool(d["baseline_escalated"]),
            target_escalated=bool(d["target_escalated"]),
            gained_ids=list(d.get("gained_ids") or []),
            lost_ids=list(d.get("lost_ids") or []),
            rank_deltas=[RankDelta.from_dict(r) for r in d.get("rank_deltas") or []],
            citations_preserved=bool(d["citations_preserved"]),
            baseline_source_refs=[
                SourceRef.from_dict(r) for r in d.get("baseline_source_refs") or []
            ],
            target_source_refs=[
                SourceRef.from_dict(r) for r in d.get("target_source_refs") or []
            ],
            baseline_pruned=int(d["baseline_pruned"]),
            target_pruned=int(d["target_pruned"]),
            baseline_latency_ms=float(d["baseline_latency_ms"]),
            target_latency_ms=float(d["target_latency_ms"]),
        )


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

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ReplayDiffReport:
        return cls(
            baseline_epoch=int(d["baseline_epoch"]),
            target_epoch=int(d["target_epoch"]),
            total_queries=int(d["total_queries"]),
            baseline_hit_rate=float(d["baseline_hit_rate"]),
            target_hit_rate=float(d["target_hit_rate"]),
            hit_rate_delta=float(d["hit_rate_delta"]),
            baseline_tier1_hit_rate=float(d["baseline_tier1_hit_rate"]),
            target_tier1_hit_rate=float(d["target_tier1_hit_rate"]),
            baseline_escalation_rate=float(d["baseline_escalation_rate"]),
            target_escalation_rate=float(d["target_escalation_rate"]),
            escalation_rate_delta=float(d["escalation_rate_delta"]),
            baseline_pruned_candidates=int(d["baseline_pruned_candidates"]),
            target_pruned_candidates=int(d["target_pruned_candidates"]),
            pruned_candidates_delta=int(d["pruned_candidates_delta"]),
            baseline_p95_latency_ms=float(d["baseline_p95_latency_ms"]),
            target_p95_latency_ms=float(d["target_p95_latency_ms"]),
            all_citations_preserved=bool(d["all_citations_preserved"]),
            query_diffs=[ReplayQueryDiff.from_dict(q) for q in d.get("query_diffs") or []],
        )


@dataclass(frozen=True)
class EmbedderInfo:
    name: str
    provider: str
    dim: int

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> EmbedderInfo:
        return cls(
            name=str(d["name"]),
            provider=str(d["provider"]),
            dim=int(d["dim"]),
        )


@dataclass(frozen=True)
class LocalEmbedder:
    dim: int = 256

    def to_config_dict(self) -> dict[str, Any]:
        return {"provider": "local", "dim": int(self.dim)}


@dataclass(frozen=True)
class OpenAIEmbedder:
    model: str
    base_url: str = "https://api.openai.com/v1"
    api_key: str | None = None
    dim: int | None = None

    def to_config_dict(self) -> dict[str, Any]:
        return {
            "provider": "openai_compatible",
            "base_url": self.base_url,
            "model": self.model,
            "api_key": self.api_key,
            "dim": int(self.dim) if self.dim is not None else None,
        }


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

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> StoreStats:
        return cls(**{k: d[k] for k in cls.__dataclass_fields__})


@dataclass(frozen=True)
class VerifyReport:
    ok: bool
    segments_checked: int
    chunks_verified: int
    manifests_verified: int
    versions_checked: int
    bytes_verified: int
    errors: list[str]

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> VerifyReport:
        return cls(
            ok=bool(d["ok"]),
            segments_checked=int(d["segments_checked"]),
            chunks_verified=int(d["chunks_verified"]),
            manifests_verified=int(d["manifests_verified"]),
            versions_checked=int(d["versions_checked"]),
            bytes_verified=int(d["bytes_verified"]),
            errors=list(d.get("errors") or []),
        )


@dataclass(frozen=True)
class ExtractorInfo:
    kind: str
    name: str
    base_url: str | None = None
    model: str | None = None
    has_api_key: bool = False

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ExtractorInfo:
        return cls(
            kind=str(d.get("kind", "local")),
            name=str(d.get("name", "local-knowledge-v1")),
            base_url=d.get("base_url"),
            model=d.get("model"),
            has_api_key=bool(d.get("has_api_key", False)),
        )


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

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": bool(self.enabled),
            "cadence": self.cadence,
            "run_at_hour_utc": int(self.run_at_hour_utc),
            "run_at_minute": int(self.run_at_minute),
            "bucket": self.bucket,
            "min_core_hits": int(self.min_core_hits),
            "shed_after_misses": int(self.shed_after_misses),
            "min_vitality": float(self.min_vitality),
            "max_candidates": int(self.max_candidates),
            "last_run_ms": self.last_run_ms,
            "next_run_ms": self.next_run_ms,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> DistillSchedule:
        return cls(
            enabled=bool(d.get("enabled", True)),
            cadence=str(d.get("cadence", "nightly")),
            run_at_hour_utc=int(d.get("run_at_hour_utc", 2)),
            run_at_minute=int(d.get("run_at_minute", 0)),
            bucket=str(d.get("bucket", "default")),
            min_core_hits=int(d.get("min_core_hits", 2)),
            shed_after_misses=int(d.get("shed_after_misses", 3)),
            min_vitality=float(d.get("min_vitality", 0.25)),
            max_candidates=int(d.get("max_candidates", 100)),
            last_run_ms=d.get("last_run_ms"),
            next_run_ms=d.get("next_run_ms"),
        )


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

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> DistillRunRecord:
        return cls(
            run_id=str(d["run_id"]),
            trigger=str(d["trigger"]),
            bucket=str(d["bucket"]),
            epoch=int(d["epoch"]),
            parent_epoch=int(d["parent_epoch"]),
            extractor=str(d["extractor"]),
            core_evaluated=int(d["core_evaluated"]),
            promoted_count=int(d["promoted_count"]),
            shed_count=int(d["shed_count"]),
            edges_linked=int(d["edges_linked"]),
            created_memory_ids=list(d.get("created_memory_ids") or []),
            shed_memory_ids=list(d.get("shed_memory_ids") or []),
            started_at_ms=int(d["started_at_ms"]),
            duration_ms=int(d["duration_ms"]),
            note=d.get("note"),
        )

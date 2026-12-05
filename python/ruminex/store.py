from __future__ import annotations

import base64
import json
import os
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from ruminex._ruminex import _NativeStore
from ruminex.errors import InvalidInputError, NotFoundError, RuminexError
from ruminex.types import (
    BucketGraph,
    ConsolidationCandidate,
    DistillRunRecord,
    DistillSchedule,
    EmbedderInfo,
    EpochRecord,
    EpochSnapshot,
    ExpandedSpanWindow,
    ExtractorInfo,
    IndexStatusInfo,
    LineageView,
    LocalEmbedder,
    NeighborsView,
    ObjectSummary,
    ObjectVersion,
    OpenAIEmbedder,
    RecallResult,
    ReplayDiffReport,
    ReplayRunReport,
    RuminationMode,
    RuminationRun,
    SchemaDefinition,
    SchemaFieldSpec,
    SchemaQueryResult,
    SourceRef,
    Span,
    StoreStats,
    Tier1Memory,
    TierPolicy,
    VerifyReport,
)

EmbedderSpec = LocalEmbedder | OpenAIEmbedder | Callable[[list[str]], list[list[float]]]


class _HttpBackend:
    def __init__(self, base_url: str, token: str | None = None, timeout: float = 30.0) -> None:
        self._base = base_url.rstrip("/")
        self._token = token
        self._timeout = timeout

    def _headers(self, content_type: str | None = "application/json") -> dict[str, str]:
        h: dict[str, str] = {}
        if content_type:
            h["Content-Type"] = content_type
        if self._token:
            h["Authorization"] = f"Bearer {self._token}"
        return h

    def _request_json(
        self,
        method: str,
        path: str,
        body: Any | None = None,
    ) -> Any:
        url = f"{self._base}{path}"
        data = json.dumps(body).encode("utf-8") if body is not None else None
        req = urllib.request.Request(
            url,
            data=data,
            headers=self._headers("application/json" if data is not None else None),
            method=method,
        )
        try:
            with urllib.request.urlopen(req, timeout=self._timeout) as resp:
                raw = resp.read().decode("utf-8")
                return json.loads(raw) if raw else None
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", errors="replace")
            try:
                msg = json.loads(detail).get("error", detail)
            except Exception:
                msg = detail
            if e.code == 404:
                raise NotFoundError(msg) from e
            if e.code == 400:
                raise InvalidInputError(msg) from e
            raise RuminexError(f"HTTP {e.code}: {msg}") from e
        except urllib.error.URLError as e:
            raise RuminexError(f"connection error: {e}") from e

    def _request_bytes(self, path: str) -> tuple[dict[str, str], bytes]:
        url = f"{self._base}{path}"
        req = urllib.request.Request(url, headers=self._headers(None), method="GET")
        try:
            with urllib.request.urlopen(req, timeout=self._timeout) as resp:
                headers = {k.lower(): v for k, v in resp.headers.items()}
                return headers, resp.read()
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", errors="replace")
            if e.code == 404:
                raise NotFoundError(detail) from e
            if e.code == 400:
                raise InvalidInputError(detail) from e
            raise RuminexError(f"HTTP {e.code}: {detail}") from e
        except urllib.error.URLError as e:
            raise RuminexError(f"connection error: {e}") from e


def _discover_running_server(store_path: str | Path) -> dict[str, Any] | None:
    """Return live server info if `<store_path>/server.json` points to an active `ruminex serve`."""
    lock_file = Path(store_path) / "server.json"
    if not lock_file.is_file():
        return None
    try:
        info = json.loads(lock_file.read_text(encoding="utf-8"))
        url = str(info.get("url", "")).rstrip("/")
        if not url:
            return None
        req = urllib.request.Request(f"{url}/health", method="GET")
        with urllib.request.urlopen(req, timeout=0.35) as resp:
            health = json.loads(resp.read().decode("utf-8"))
        expected_sid = str(info.get("store_id") or "")
        remote_sid = str(health.get("store_id") or "")
        if expected_sid and remote_sid != expected_sid:
            return None
        return info
    except Exception:
        return None


class MemoryStore:
    """Local-first or HTTP-connected Rust-backed tiered agentic memory store."""

    def __init__(
        self,
        native: _NativeStore | None = None,
        http: _HttpBackend | None = None,
    ) -> None:
        self._native = native
        self._http = http

    @classmethod
    def init(cls, path: str | Path = "./ruminex_store") -> MemoryStore:
        return cls(native=_NativeStore.init(str(Path(path))))

    @classmethod
    def open(
        cls,
        path: str | Path = "./ruminex_store",
        *,
        create_if_missing: bool = True,
        embedder: EmbedderSpec | None = None,
        embedding_dim: int | None = None,
        embedder_name: str | None = None,
        token: str | None = None,
    ) -> MemoryStore:
        # If `ruminex serve` already owns the local redb lock (on any port),
        # transparently bridge through its multi-writer HTTP API when no custom
        # Python callable embedder is required.
        if not callable(embedder):
            srv = _discover_running_server(path)
            if srv is not None:
                eff_token = token or os.environ.get("RUMINEX_TOKEN") or None
                return cls.connect(str(srv["url"]), token=eff_token)

        cfg_json: str | None = None
        emb_fn: Callable[[list[str]], list[list[float]]] | None = None
        if isinstance(embedder, (LocalEmbedder, OpenAIEmbedder)):
            cfg_json = json.dumps(embedder.to_config_dict())
        elif callable(embedder):
            emb_fn = embedder
            if embedding_dim is None:
                probe = emb_fn(["probe"])
                if not probe or not probe[0]:
                    raise InvalidInputError("custom embedder probe returned empty vector")
                embedding_dim = len(probe[0])
        elif embedder is not None:
            raise InvalidInputError(
                "embedder must be LocalEmbedder, OpenAIEmbedder, or a callable(list[str]) -> list[list[float]]"
            )

        try:
            return cls(
                native=_NativeStore.open(
                    str(Path(path)),
                    create_if_missing,
                    cfg_json,
                    emb_fn,
                    embedder_name,
                    embedding_dim,
                )
            )
        except Exception:
            if not callable(embedder):
                srv = _discover_running_server(path)
                if srv is not None:
                    eff_token = token or os.environ.get("RUMINEX_TOKEN") or None
                    return cls.connect(str(srv["url"]), token=eff_token)
            raise

    @classmethod
    def open_or_create(
        cls,
        path: str | Path = "./ruminex_store",
        *,
        embedder: EmbedderSpec | None = None,
        embedding_dim: int | None = None,
        embedder_name: str | None = None,
    ) -> MemoryStore:
        return cls.open(
            path,
            create_if_missing=True,
            embedder=embedder,
            embedding_dim=embedding_dim,
            embedder_name=embedder_name,
        )

    def embedder_info(self) -> EmbedderInfo:
        if self._http is not None:
            return EmbedderInfo.from_dict(self._http._request_json("GET", "/v1/embedder"))
        assert self._native is not None
        return EmbedderInfo.from_dict(json.loads(self._native.embedder_info()))

    def set_embedder(
        self,
        embedder: EmbedderSpec,
        *,
        embedding_dim: int | None = None,
        embedder_name: str | None = None,
        reembed: bool = True,
    ) -> EmbedderInfo:
        if self._http is not None:
            if not isinstance(embedder, (LocalEmbedder, OpenAIEmbedder)):
                raise InvalidInputError(
                    "HTTP-connected stores support LocalEmbedder or OpenAIEmbedder configs"
                )
            payload = {**embedder.to_config_dict(), "reembed": bool(reembed)}
            return EmbedderInfo.from_dict(
                self._http._request_json("POST", "/v1/embedder", payload)
            )
        assert self._native is not None
        cfg_json: str | None = None
        emb_fn: Callable[[list[str]], list[list[float]]] | None = None
        if isinstance(embedder, (LocalEmbedder, OpenAIEmbedder)):
            cfg_json = json.dumps(embedder.to_config_dict())
        elif callable(embedder):
            emb_fn = embedder
            if embedding_dim is None:
                probe = emb_fn(["probe"])
                if not probe or not probe[0]:
                    raise InvalidInputError("custom embedder probe returned empty vector")
                embedding_dim = len(probe[0])
        else:
            raise InvalidInputError(
                "embedder must be LocalEmbedder, OpenAIEmbedder, or a callable(list[str]) -> list[list[float]]"
            )
        res_json = self._native.set_embedder(
            cfg_json, emb_fn, embedder_name, embedding_dim, bool(reembed)
        )
        return EmbedderInfo.from_dict(json.loads(res_json))

    @classmethod
    def connect(
        cls,
        url: str,
        *,
        token: str | None = None,
        timeout: float = 30.0,
    ) -> MemoryStore:
        return cls(http=_HttpBackend(url, token=token, timeout=timeout))

    def put_object(
        self,
        *,
        bucket: str = "default",
        key: str,
        data: bytes | str,
        metadata: Mapping[str, str] | None = None,
        index_now: bool = True,
    ) -> ObjectVersion:
        raw = data.encode("utf-8") if isinstance(data, str) else bytes(data)
        meta_dict = {str(k): str(v) for k, v in (metadata or {}).items()}
        if self._http is not None:
            res = self._http._request_json(
                "POST",
                "/v1/objects",
                {
                    "bucket": bucket,
                    "key": key,
                    "data_base64": base64.b64encode(raw).decode("ascii"),
                    "metadata": meta_dict,
                    "index_now": index_now,
                },
            )
            return ObjectVersion.from_dict(res)
        assert self._native is not None
        res_json = self._native.put_object(bucket, key, raw, json.dumps(meta_dict), index_now)
        return ObjectVersion.from_dict(json.loads(res_json))

    def ingest(
        self,
        key: str,
        data: bytes | str,
        *,
        bucket: str = "default",
        metadata: Mapping[str, str] | None = None,
        index_now: bool = True,
    ) -> ObjectVersion:
        """Ingest a document or fact into Core storage (ergonomic alias for `put_object`)."""
        return self.put_object(
            bucket=bucket,
            key=key,
            data=data,
            metadata=metadata,
            index_now=index_now,
        )

    store = ingest

    def delete_object(self, bucket: str, key: str) -> tuple[str, int]:
        if self._http is not None:
            b = urllib.parse.quote(bucket, safe="")
            k = urllib.parse.quote(key, safe="/")
            res = self._http._request_json("DELETE", f"/v1/objects/{b}/{k}")
            return str(res["deleted_version_id"]), int(res["stale_memories_marked"])
        assert self._native is not None
        vid, stale = self._native.delete_object(bucket, key)
        return str(vid), int(stale)

    def get_object(
        self,
        bucket: str,
        key: str,
        version_id: str | None = None,
    ) -> tuple[ObjectVersion, bytes]:
        if self._http is not None:
            b = urllib.parse.quote(bucket, safe="")
            k = urllib.parse.quote(key, safe="/")
            qs = f"?version={urllib.parse.quote(version_id, safe='')}" if version_id else ""
            headers, raw = self._http._request_bytes(f"/v1/objects/{b}/{k}{qs}")
            ver_dict = json.loads(headers["x-ruminex-version-json"])
            return ObjectVersion.from_dict(ver_dict), raw
        assert self._native is not None
        ver_json, raw = self._native.get_object(bucket, key, version_id)
        return ObjectVersion.from_dict(json.loads(ver_json)), bytes(raw)

    def get_index_status(
        self,
        bucket: str,
        key: str,
        version_id: str | None = None,
    ) -> IndexStatusInfo:
        if self._http is not None:
            if version_id is None:
                ver, _ = self.get_object(bucket, key)
                version_id = ver.version_id
            b = urllib.parse.quote(bucket, safe="")
            k = urllib.parse.quote(key, safe="/")
            v = urllib.parse.quote(version_id, safe="")
            res = self._http._request_json("GET", f"/v1/objects/{b}/{k}/versions/{v}/status")
            return IndexStatusInfo.from_dict(res)
        assert self._native is not None
        res_json = self._native.get_index_status(bucket, key, version_id)
        return IndexStatusInfo.from_dict(json.loads(res_json))

    def get_spans(
        self,
        bucket: str,
        key: str,
        version_id: str | None = None,
    ) -> list[Span]:
        if self._http is not None:
            b = urllib.parse.quote(bucket, safe="")
            k = urllib.parse.quote(key, safe="/")
            qs = (
                f"?spans=true&version={urllib.parse.quote(version_id, safe='')}"
                if version_id
                else "?spans=true"
            )
            res = self._http._request_json("GET", f"/v1/objects/{b}/{k}{qs}")
            return [Span.from_dict(item) for item in res]
        assert self._native is not None
        res_json = self._native.get_spans(bucket, key, version_id)
        return [Span.from_dict(item) for item in json.loads(res_json)]

    def index_pending(self, bucket: str | None = None) -> int:
        if self._http is not None:
            res = self._http._request_json("POST", "/v1/index/pending", {"bucket": bucket})
            return int(res["indexed"])
        assert self._native is not None
        return int(self._native.index_pending(bucket))

    def recall(
        self,
        *,
        query: str,
        bucket: str = "default",
        filters: Mapping[str, str] | None = None,
        tier_policy: TierPolicy = "blended",
        min_confidence: float = 0.75,
        top_k: int = 10,
        exact: bool = False,
        hydrate_evidence: bool = False,
        log_replay: bool = False,
        at_epoch: int | None = None,
    ) -> RecallResult:
        payload = {
            "query": query,
            "bucket": bucket,
            "filters": {str(k): str(v) for k, v in (filters or {}).items()},
            "tier_policy": tier_policy,
            "min_confidence": float(min_confidence),
            "top_k": int(top_k),
            "exact": bool(exact),
            "hydrate_evidence": bool(hydrate_evidence),
            "log_replay": bool(log_replay),
            "at_epoch": at_epoch,
        }
        if self._http is not None:
            res = self._http._request_json("POST", "/v1/recall", payload)
            return RecallResult.from_dict(res)
        assert self._native is not None
        res_json = self._native.recall(json.dumps(payload))
        return RecallResult.from_dict(json.loads(res_json))

    def search(
        self,
        query: str,
        *,
        bucket: str = "default",
        filters: Mapping[str, str] | None = None,
        tier_policy: TierPolicy = "blended",
        min_confidence: float = 0.75,
        top_k: int = 10,
        exact: bool = False,
        hydrate_evidence: bool = True,
        log_replay: bool = False,
        at_epoch: int | None = None,
    ) -> RecallResult:
        """Execute hybrid BM25 + vector + graph search (ergonomic alias for `recall`)."""
        return self.recall(
            query=query,
            bucket=bucket,
            filters=filters,
            tier_policy=tier_policy,
            min_confidence=min_confidence,
            top_k=top_k,
            exact=exact,
            hydrate_evidence=hydrate_evidence,
            log_replay=log_replay,
            at_epoch=at_epoch,
        )

    def register_schema(
        self,
        *,
        bucket: str = "default",
        name: str,
        version: str,
        fields: Sequence[SchemaFieldSpec | Mapping[str, Any]],
        description: str | None = None,
    ) -> SchemaDefinition:
        field_dicts = [
            f.to_dict() if isinstance(f, SchemaFieldSpec) else dict(f) for f in fields
        ]
        payload = {
            "bucket": bucket,
            "name": name,
            "version": version,
            "fields": field_dicts,
            "description": description,
        }
        if self._http is not None:
            res = self._http._request_json("POST", "/v1/schemas", payload)
            return SchemaDefinition.from_dict(res)
        assert self._native is not None
        res_json = self._native.register_schema(json.dumps(payload))
        return SchemaDefinition.from_dict(json.loads(res_json))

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
    ) -> SchemaQueryResult:
        payload = {
            "query": query,
            "bucket": bucket,
            "schema_name": schema_name,
            "schema_version": schema_version,
            "strict": bool(strict),
            "filters": {str(k): str(v) for k, v in (filters or {}).items()},
            "top_k": int(top_k),
        }
        if self._http is not None:
            res = self._http._request_json("POST", "/v1/schema/query", payload)
            return SchemaQueryResult.from_dict(res)
        assert self._native is not None
        res_json = self._native.query_with_schema(json.dumps(payload))
        return SchemaQueryResult.from_dict(json.loads(res_json))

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
    ) -> Tier1Memory:
        refs = [r.to_dict() if isinstance(r, SourceRef) else dict(r) for r in source_refs]
        payload = {
            "bucket": bucket,
            "kind": kind,
            "text": text,
            "confidence": float(confidence),
            "source_refs": refs,
            "metadata": {str(k): str(v) for k, v in (metadata or {}).items()},
            "cluster_tags": list(cluster_tags or []),
        }
        if self._http is not None:
            res = self._http._request_json("POST", "/v1/memories", payload)
            return Tier1Memory.from_dict(res)
        assert self._native is not None
        res_json = self._native.create_derived_memory(json.dumps(payload))
        return Tier1Memory.from_dict(json.loads(res_json))

    def list_memories(
        self,
        bucket: str = "default",
        *,
        include_retired: bool = False,
    ) -> list[Tier1Memory]:
        if self._http is not None:
            b = urllib.parse.quote(bucket, safe="")
            qs = "?include_retired=true" if include_retired else ""
            res = self._http._request_json("GET", f"/v1/memories/{b}{qs}")
            return [Tier1Memory.from_dict(m) for m in res]
        assert self._native is not None
        res_json = self._native.list_memories(bucket, include_retired)
        return [Tier1Memory.from_dict(m) for m in json.loads(res_json)]

    def retire_memory(self, bucket: str, memory_id: str) -> Tier1Memory:
        if self._http is not None:
            b = urllib.parse.quote(bucket, safe="")
            m = urllib.parse.quote(memory_id, safe="")
            res = self._http._request_json("POST", f"/v1/memories/{b}/{m}/retire", {})
            return Tier1Memory.from_dict(res)
        assert self._native is not None
        res_json = self._native.retire_memory(bucket, memory_id)
        return Tier1Memory.from_dict(json.loads(res_json))

    def list_candidates(
        self,
        bucket: str = "default",
        *,
        limit: int = 50,
    ) -> list[ConsolidationCandidate]:
        if self._http is not None:
            b = urllib.parse.quote(bucket, safe="")
            res = self._http._request_json("GET", f"/v1/candidates/{b}?limit={int(limit)}")
            return [ConsolidationCandidate.from_dict(c) for c in res]
        assert self._native is not None
        res_json = self._native.list_candidates(bucket, int(limit))
        return [ConsolidationCandidate.from_dict(c) for c in json.loads(res_json)]

    def get_lineage(
        self,
        memory_id: str,
        *,
        bucket: str | None = None,
    ) -> LineageView:
        if self._http is not None:
            m = urllib.parse.quote(memory_id, safe="")
            qs = f"?bucket={urllib.parse.quote(bucket, safe='')}" if bucket else ""
            res = self._http._request_json("GET", f"/v1/lineage/{m}{qs}")
            return LineageView.from_dict(res)
        assert self._native is not None
        res_json = self._native.get_lineage(memory_id, bucket)
        return LineageView.from_dict(json.loads(res_json))

    def ruminate(
        self,
        *,
        bucket: str = "default",
        mode: RuminationMode = "consolidate_and_prune",
        max_candidates: int = 250,
        min_hits_to_consolidate: int = 2,
        retire_miss_threshold: int = 3,
        retire_unused: bool = False,
    ) -> RuminationRun:
        payload = {
            "bucket": bucket,
            "mode": mode,
            "max_candidates": int(max_candidates),
            "min_hits_to_consolidate": int(min_hits_to_consolidate),
            "retire_miss_threshold": int(retire_miss_threshold),
            "retire_unused": bool(retire_unused),
        }
        if self._http is not None:
            res = self._http._request_json("POST", "/v1/ruminate", payload)
            return RuminationRun.from_dict(res)
        assert self._native is not None
        res_json = self._native.ruminate(json.dumps(payload))
        return RuminationRun.from_dict(json.loads(res_json))

    def record_replay_suite(
        self,
        suite_path: str | Path,
        *,
        bucket: str | None = None,
    ) -> int:
        if self._http is not None:
            raise RuminexError("record_replay_suite is only available on local stores")
        assert self._native is not None
        return int(self._native.record_replay_suite(str(Path(suite_path)), bucket))

    def replay_run(self, suite_path: str | Path, *, epoch: int) -> ReplayRunReport:
        if self._http is not None:
            raise RuminexError("replay_run from file is only available on local stores")
        assert self._native is not None
        res_json = self._native.replay_run(str(Path(suite_path)), int(epoch))
        return ReplayRunReport.from_dict(json.loads(res_json))

    def replay_diff(
        self,
        *,
        baseline_epoch: int,
        target_epoch: int,
        bucket: str | None = None,
        suite: Sequence[Mapping[str, Any]] | None = None,
    ) -> ReplayDiffReport:
        suite_list = [dict(s) for s in suite] if suite is not None else None
        if self._http is not None:
            res = self._http._request_json(
                "POST",
                "/v1/replay/diff",
                {
                    "baseline_epoch": int(baseline_epoch),
                    "target_epoch": int(target_epoch),
                    "bucket": bucket,
                    "suite": suite_list,
                },
            )
            return ReplayDiffReport.from_dict(res)
        assert self._native is not None
        suite_json = json.dumps(suite_list) if suite_list is not None else None
        res_json = self._native.replay_diff(
            int(baseline_epoch), int(target_epoch), bucket, suite_json
        )
        return ReplayDiffReport.from_dict(json.loads(res_json))

    def epochs(self) -> list[EpochRecord]:
        if self._http is not None:
            res = self._http._request_json("GET", "/v1/epochs")
            return [EpochRecord.from_dict(e) for e in res]
        assert self._native is not None
        return [EpochRecord.from_dict(e) for e in json.loads(self._native.list_epochs())]

    def list_objects(self, bucket: str = "default") -> list[ObjectSummary]:
        if self._http is not None:
            b = urllib.parse.quote(bucket, safe="")
            res = self._http._request_json("GET", f"/v1/objects/{b}")
            return [ObjectSummary.from_dict(o) for o in res]
        assert self._native is not None
        return [ObjectSummary.from_dict(o) for o in json.loads(self._native.list_objects(bucket))]

    def list_schemas(self, bucket: str = "default") -> list[SchemaDefinition]:
        if self._http is not None:
            b = urllib.parse.quote(bucket, safe="")
            res = self._http._request_json("GET", f"/v1/schemas/{b}")
            return [SchemaDefinition.from_dict(s) for s in res]
        assert self._native is not None
        return [
            SchemaDefinition.from_dict(s) for s in json.loads(self._native.list_schemas(bucket))
        ]

    def expand_span(
        self,
        *,
        bucket: str = "default",
        key: str,
        version_id: str,
        span_id: str,
        before: int = 1,
        after: int = 1,
    ) -> ExpandedSpanWindow:
        payload = {
            "bucket": bucket,
            "key": key,
            "version_id": version_id,
            "span_id": span_id,
            "before": int(before),
            "after": int(after),
        }
        if self._http is not None:
            res = self._http._request_json("POST", "/v1/spans/expand", payload)
            return ExpandedSpanWindow.from_dict(res)
        assert self._native is not None
        res_json = self._native.expand_span(
            bucket, key, version_id, span_id, int(before), int(after)
        )
        return ExpandedSpanWindow.from_dict(json.loads(res_json))

    def neighbors(
        self,
        node_id: str,
        *,
        bucket: str = "default",
        limit: int = 12,
    ) -> NeighborsView:
        if self._http is not None:
            b = urllib.parse.quote(bucket, safe="")
            n = urllib.parse.quote(node_id, safe="")
            res = self._http._request_json("GET", f"/v1/neighbors/{b}/{n}?limit={int(limit)}")
            return NeighborsView.from_dict(res)
        assert self._native is not None
        res_json = self._native.neighbors(bucket, node_id, int(limit))
        return NeighborsView.from_dict(json.loads(res_json))

    def bucket_graph(self, bucket: str = "default") -> BucketGraph:
        if self._http is not None:
            b = urllib.parse.quote(bucket, safe="")
            res = self._http._request_json("GET", f"/v1/graph/{b}")
            return BucketGraph.from_dict(res)
        assert self._native is not None
        return BucketGraph.from_dict(json.loads(self._native.bucket_graph(bucket)))

    def epoch_snapshot(self, epoch: int, *, bucket: str = "default") -> EpochSnapshot:
        if self._http is not None:
            b = urllib.parse.quote(bucket, safe="")
            res = self._http._request_json("GET", f"/v1/epochs/{int(epoch)}/snapshot?bucket={b}")
            return EpochSnapshot.from_dict(res)
        assert self._native is not None
        return EpochSnapshot.from_dict(json.loads(self._native.epoch_snapshot(bucket, int(epoch))))

    def restore_memory(self, bucket: str, memory_id: str) -> Tier1Memory:
        if self._http is not None:
            b = urllib.parse.quote(bucket, safe="")
            m = urllib.parse.quote(memory_id, safe="")
            res = self._http._request_json("POST", f"/v1/memories/{b}/{m}/restore", {})
            return Tier1Memory.from_dict(res)
        assert self._native is not None
        return Tier1Memory.from_dict(json.loads(self._native.restore_memory(bucket, memory_id)))

    def get_distill_schedule(self) -> DistillSchedule:
        if self._http is not None:
            return DistillSchedule.from_dict(self._http._request_json("GET", "/v1/distill/schedule"))
        assert self._native is not None
        return DistillSchedule.from_dict(json.loads(self._native.get_distill_schedule()))

    def set_distill_schedule(self, schedule: DistillSchedule) -> DistillSchedule:
        payload = schedule.to_dict()
        if self._http is not None:
            return DistillSchedule.from_dict(
                self._http._request_json("POST", "/v1/distill/schedule", payload)
            )
        assert self._native is not None
        return DistillSchedule.from_dict(
            json.loads(self._native.set_distill_schedule(json.dumps(payload)))
        )

    def list_distill_runs(self, *, limit: int = 30) -> list[DistillRunRecord]:
        if self._http is not None:
            res = self._http._request_json("GET", f"/v1/distill/runs?limit={int(limit)}")
            return [DistillRunRecord.from_dict(r) for r in res]
        assert self._native is not None
        return [
            DistillRunRecord.from_dict(r)
            for r in json.loads(self._native.list_distill_runs(int(limit)))
        ]

    def distill(
        self,
        *,
        bucket: str = "default",
        trigger: str = "manual",
        min_core_hits: int | None = None,
        shed_after_misses: int | None = None,
        max_candidates: int | None = None,
        retire_unused: bool = True,
    ) -> DistillRunRecord:
        if self._http is not None:
            res = self._http._request_json(
                "POST",
                "/v1/distill/run",
                {
                    "bucket": bucket,
                    "min_core_hits": min_core_hits,
                    "shed_after_misses": shed_after_misses,
                    "max_candidates": max_candidates,
                    "retire_unused": bool(retire_unused),
                },
            )
            return DistillRunRecord.from_dict(res)
        assert self._native is not None
        res_json = self._native.distill(
            bucket,
            trigger,
            min_core_hits,
            shed_after_misses,
            max_candidates,
            bool(retire_unused),
        )
        return DistillRunRecord.from_dict(json.loads(res_json))

    def extractor_info(self) -> ExtractorInfo:
        if self._http is not None:
            return ExtractorInfo.from_dict(self._http._request_json("GET", "/v1/extractor"))
        assert self._native is not None
        return ExtractorInfo.from_dict(json.loads(self._native.extractor_info()))

    def set_extractor(
        self,
        *,
        kind: str = "local",
        base_url: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
    ) -> ExtractorInfo:
        payload = {
            "kind": kind,
            "base_url": base_url,
            "model": model,
            "api_key": api_key,
        }
        if self._http is not None:
            return ExtractorInfo.from_dict(
                self._http._request_json("POST", "/v1/extractor", payload)
            )
        assert self._native is not None
        return ExtractorInfo.from_dict(
            json.loads(self._native.set_extractor_config(json.dumps(payload)))
        )

    def stats(self) -> StoreStats:
        if self._http is not None:
            return StoreStats.from_dict(self._http._request_json("GET", "/v1/stats"))
        assert self._native is not None
        return StoreStats.from_dict(json.loads(self._native.stats()))

    def verify(self) -> VerifyReport:
        if self._http is not None:
            return VerifyReport.from_dict(self._http._request_json("POST", "/v1/verify", {}))
        assert self._native is not None
        return VerifyReport.from_dict(json.loads(self._native.verify()))

    def ingest_source(
        self,
        source_uri: str,
        *,
        bucket: str = "default",
        keep_in_place: bool = True,
        include_globs: list[str] | None = None,
        exclude_globs: list[str] | None = None,
        metadata: Mapping[str, str] | None = None,
        index_now: bool = True,
        max_file_bytes: int | None = None,
    ) -> dict[str, Any]:
        """Ingest a folder or external storage URI (file://, s3://, gs://, az://).

        Keeps files in place by default (reference mode), chunks & indexes them,
        and returns a persistent JobRecord with per-document success/unchanged/failure details.
        """
        payload: dict[str, Any] = {
            "source_uri": source_uri,
            "bucket": bucket,
            "keep_in_place": bool(keep_in_place),
            "include_globs": list(include_globs or []),
            "exclude_globs": list(exclude_globs or []),
            "metadata": {str(k): str(v) for k, v in (metadata or {}).items()},
            "index_now": bool(index_now),
            "max_file_bytes": max_file_bytes,
        }
        if self._http is not None:
            return self._http._request_json("POST", "/v1/jobs/ingest", payload)
        assert self._native is not None
        return json.loads(self._native.ingest_source(json.dumps(payload)))

    def list_jobs(self, *, kind: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        if self._http is not None:
            qs = f"?limit={int(limit)}" + (f"&kind={kind}" if kind else "")
            return self._http._request_json("GET", f"/v1/jobs{qs}")
        assert self._native is not None
        return json.loads(self._native.list_jobs(kind, int(limit)))

    def get_job(self, job_id: str) -> dict[str, Any]:
        if self._http is not None:
            return self._http._request_json("GET", f"/v1/jobs/{job_id}")
        assert self._native is not None
        return json.loads(self._native.get_job(job_id))

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Mapping

from ..store import MemoryStore


@dataclass
class GroundedDocument:
    """Framework-agnostic document compatible with LangChain, LlamaIndex, and custom agents."""

    page_content: str
    metadata: dict[str, Any]

    @property
    def text(self) -> str:
        return self.page_content


class RuminexRetriever:
    """Duck-typed retriever compatible with LangChain / LangGraph / LlamaIndex with zero extra deps."""

    def __init__(
        self,
        store: MemoryStore,
        *,
        bucket: str = "default",
        tier_policy: str = "blended",
        top_k: int = 10,
        filters: Mapping[str, str] | None = None,
    ) -> None:
        self.store = store
        self.bucket = bucket
        self.tier_policy = tier_policy
        self.top_k = top_k
        self.filters = dict(filters or {})

    def invoke(self, query: str) -> list[GroundedDocument]:
        res = self.store.recall(
            query=query,
            bucket=self.bucket,
            filters=self.filters,
            tier_policy=self.tier_policy,  # type: ignore[arg-type]
            top_k=self.top_k,
            hydrate_evidence=True,
        )
        docs: list[GroundedDocument] = []
        for hit in res.hits:
            sr = hit.source_refs[0] if hit.source_refs else None
            docs.append(
                GroundedDocument(
                    page_content=hit.text,
                    metadata={
                        "id": hit.id,
                        "tier": hit.tier,
                        "kind": hit.kind,
                        "title": hit.title,
                        "score": hit.score,
                        "source": f"{sr.key}:{sr.byte_start}..{sr.byte_end}" if sr else None,
                        **hit.metadata,
                    },
                )
            )
        return docs

    get_relevant_documents = invoke


class RuminexMemory:
    """Drop-in agentic memory adapter for OpenAI Agents SDK, LangGraph, CrewAI, and LlamaIndex.

    Example:
        from ruminex import MemoryStore
        from ruminex.integrations import RuminexMemory

        mem = RuminexMemory(MemoryStore.open("./ruminex_store"), agent_id="sre-bot")
        mem.ingest("policies/sla.md", "P1 incidents must be acknowledged within 5 minutes.")
        context = mem.search("P1 acknowledgement SLA", k=10)
    """

    def __init__(
        self,
        store: MemoryStore,
        *,
        bucket: str = "default",
        agent_id: str | None = None,
        user_id: str | None = None,
    ) -> None:
        self.store = store
        self.bucket = bucket
        self.agent_id = agent_id
        self.user_id = user_id

    def _scope_meta(self, extra: Mapping[str, str] | None = None) -> dict[str, str]:
        meta: dict[str, str] = {}
        if self.agent_id:
            meta["agent_id"] = self.agent_id
        if self.user_id:
            meta["user_id"] = self.user_id
        if extra:
            meta.update({str(k): str(v) for k, v in extra.items()})
        return meta

    def ingest(
        self,
        key: str,
        content: str | bytes,
        *,
        metadata: Mapping[str, str] | None = None,
    ) -> Any:
        raw = content.encode("utf-8") if isinstance(content, str) else content
        return self.store.put_object(
            bucket=self.bucket,
            key=key,
            data=raw,
            metadata=self._scope_meta(metadata),
            index_now=True,
        )

    # Backwards-compatible alias
    remember = ingest

    def search(
        self,
        query: str,
        *,
        k: int = 10,
        tier_policy: str = "blended",
        filters: Mapping[str, str] | None = None,
    ) -> str:
        res = self.store.recall(
            query=query,
            bucket=self.bucket,
            filters=self._scope_meta(filters),
            tier_policy=tier_policy,  # type: ignore[arg-type]
            top_k=k,
            hydrate_evidence=True,
        )
        if not res.hits:
            return ""
        lines = ["Grounded memory from Ruminex:"]
        for hit in res.hits:
            sr = hit.source_refs[0] if hit.source_refs else None
            cite = f" [{sr.key}:{sr.byte_start}..{sr.byte_end}]" if sr else ""
            lines.append(f"- ({hit.tier}/{hit.kind or 'chunk'}, {hit.score:.0%}) {hit.text}{cite}")
        return "\n".join(lines)

    # Backwards-compatible alias
    recall_context = search

    def save_turn(
        self,
        session_id: str,
        user_message: str,
        assistant_message: str,
        *,
        auto_distill: bool = False,
    ) -> Any:
        body = (
            f"# Episode {session_id}\n\n"
            f"## User\n\n{user_message.strip()}\n\n"
            f"## Assistant\n\n{assistant_message.strip()}\n"
        )
        ver = self.ingest(
            f"episodes/{session_id}.md",
            body,
            metadata={"type": "episode", "session_id": session_id},
        )
        if auto_distill:
            self.store.recall(
                query=user_message,
                bucket=self.bucket,
                filters={"session_id": session_id},
                tier_policy="ingested_only",
                top_k=4,
            )
            self.store.distill(bucket=self.bucket, trigger="session_end", min_core_hits=1)
        return ver

    def as_retriever(self, *, top_k: int = 10, tier_policy: str = "blended") -> RuminexRetriever:
        return RuminexRetriever(
            self.store,
            bucket=self.bucket,
            tier_policy=tier_policy,
            top_k=top_k,
            filters=self._scope_meta(),
        )

    def as_langgraph_node(self, *, query_key: str = "query", output_key: str = "memory_context", k: int = 10):
        """Returns a drop-in LangGraph node function: `graph.add_node('memory', mem.as_langgraph_node())`."""

        def _node(state: dict[str, Any]) -> dict[str, Any]:
            q = str(state.get(query_key, "")).strip()
            if not q and isinstance(state.get("messages"), list) and state["messages"]:
                last = state["messages"][-1]
                q = str(getattr(last, "content", None) or (last.get("content", "") if isinstance(last, dict) else ""))
            return {output_key: self.search(q, k=k) if q else ""}

        return _node

    def as_openai_tools(self) -> list[dict[str, Any]]:
        """Returns OpenAI / Anthropic function-calling tool definitions for Ruminex."""
        return [
            {
                "type": "function",
                "function": {
                    "name": "ruminex_search",
                    "description": "Search grounded Derived + Core agent memory ranked by accuracy.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string"},
                            "top_k": {"type": "integer", "default": 10},
                        },
                        "required": ["query"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "ruminex_ingest",
                    "description": "Persist a durable fact, policy, incident, or note into Ruminex Core.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "key": {"type": "string"},
                            "content": {"type": "string"},
                        },
                        "required": ["key", "content"],
                    },
                },
            },
        ]

    def dispatch_tool(self, name: str, arguments: str | Mapping[str, Any]) -> str:
        args = json.loads(arguments) if isinstance(arguments, str) else dict(arguments)
        if name in ("ruminex_search", "ruminex_recall"):
            return self.search(str(args["query"]), k=int(args.get("top_k", 10)))
        if name in ("ruminex_ingest", "ruminex_remember"):
            ver = self.ingest(str(args["key"]), str(args["content"]))
            return json.dumps({"key": ver.key, "version_id": ver.version_id, "spans": ver.span_count})
        raise ValueError(f"unknown ruminex tool: {name}")

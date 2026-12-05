from __future__ import annotations

import json
import socket
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

import ruminex
from ruminex import (
    InvalidInputError,
    LocalEmbedder,
    MemoryStore,
    NotFoundError,
    SchemaFieldSpec,
)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_python_api_end_to_end_and_stubs(tmp_path: Path) -> None:
    pkg_dir = Path(ruminex.__file__).parent
    assert (pkg_dir / "__init__.pyi").exists()
    assert (pkg_dir / "py.typed").exists()

    store = MemoryStore.open(tmp_path / "ruminex_store")

    doc = (
        b"# Tiered Recall\n\n"
        b"Tier 1 searches derived consolidated memories first.\n"
        b"When confidence is low or exactness is required, ruminex escalates to Tier 2 spans.\n\n"
        b"## Incident INC-777\n\n"
        b"Severity: P1\n"
        b"Owner: reliability-team\n"
    )
    ver = store.put_object(
        bucket="default",
        key="docs/architecture.md",
        data=doc,
        metadata={"domain": "memory"},
        index_now=True,
    )
    assert ver.index_status == "indexed"
    assert ver.span_count == 2

    status = store.get_index_status("default", "docs/architecture.md", ver.version_id)
    assert status.index_status == "indexed"

    # Acceptance 4: Schema-on-Read without re-ingest + cache verification
    store.register_schema(
        bucket="default",
        name="incident_v1",
        version="2026-12",
        fields=[
            SchemaFieldSpec(name="incident_id", required=True, regex=r"(INC-\d+)"),
            SchemaFieldSpec(name="severity", required=True, key_prefix="Severity:"),
        ],
    )
    rows1 = store.query_with_schema(
        query="Incident INC-777 reliability-team",
        bucket="default",
        schema_name="incident_v1",
        schema_version="2026-12",
        strict=True,
    )
    assert rows1.cache_misses == 1
    assert rows1[0].fields["incident_id"] == "INC-777"
    assert rows1[0].fields["severity"] == "P1"

    rows2 = store.query_with_schema(
        query="Incident INC-777 reliability-team",
        bucket="default",
        schema_name="incident_v1",
        schema_version="2026-12",
        strict=True,
    )
    assert rows2.cache_hits == 1
    assert rows2[0].cache_hit is True

    # Acceptance 2 & 5: Repeated Tier 2 recall -> ruminate -> replay_diff(1, 2)
    for _ in range(2):
        hits = store.recall(
            query="how does tier 1 escalate to tier 2 spans?",
            bucket="default",
            filters={"domain": "memory"},
            tier_policy="derived_then_ingested",
            min_confidence=0.75,
            top_k=8,
            exact=True,
            hydrate_evidence=True,
            log_replay=True,
        )
        assert hits.escalated is True
        assert hits[0].tier == "ingested"

    run = store.ruminate(
        bucket="default",
        mode="consolidate_and_prune",
        max_candidates=250,
    )
    assert run.parent_epoch == 1
    assert run.epoch == 2
    assert run.consolidated_memories >= 1

    # Now same query hits Tier 1 derived memory directly without escalating
    t1_hits = store.recall(
        query="how does tier 1 escalate to tier 2 spans?",
        bucket="default",
        filters={"domain": "memory"},
        tier_policy="derived_then_ingested",
        min_confidence=0.75,
        hydrate_evidence=True,
    )
    assert t1_hits.escalated is False
    assert t1_hits.served_tier == "derived"
    assert t1_hits[0].tier == "derived"
    assert len(t1_hits[0].source_refs) >= 1

    diff = store.replay_diff(
        baseline_epoch=run.parent_epoch,
        target_epoch=run.epoch,
        bucket="default",
    )
    assert diff.baseline_escalation_rate == 1.0
    assert diff.target_escalation_rate == 0.0
    assert diff.all_citations_preserved is True

    # Acceptance 3: Staleness propagation on update + retirement
    mem_id = run.created_memory_ids[0]
    store.put_object(
        bucket="default",
        key="docs/architecture.md",
        data=b"# Tiered Recall v2\n\nUpdated tier 2 ground truth.\n",
        metadata={"domain": "memory"},
        index_now=True,
    )
    lineage = store.get_lineage(mem_id, bucket="default")
    assert lineage.stale is True
    assert len(lineage.superseded_by) >= 1

    retire_run = store.ruminate(bucket="default", mode="retire_stale")
    assert mem_id in retire_run.retired_memory_ids
    assert store.verify().ok is True


def test_python_errors_and_binary_unsupported(tmp_path: Path) -> None:
    store = MemoryStore.open(tmp_path / "store")

    with pytest.raises(NotFoundError):
        store.get_object("default", "missing.txt")

    with pytest.raises(InvalidInputError):
        store.put_object(bucket="../bad", key="x.txt", data=b"nope")

    bin_ver = store.put_object(
        bucket="default",
        key="blob.bin",
        data=b"\x00\x01\x02\x03binary",
        index_now=True,
    )
    assert bin_ver.index_status == "unsupported"
    _, raw = store.get_object("default", "blob.bin")
    assert raw == b"\x00\x01\x02\x03binary"


def test_http_server_connect_and_concurrent_writers(tmp_path: Path) -> None:
    store_dir = tmp_path / "srv_store"
    cli_bin = Path(sys.executable).parent / "ruminex"
    port = _free_port()
    token = "py-test-token"

    proc = subprocess.Popen(
        [
            str(cli_bin),
            "serve",
            "--path",
            str(store_dir),
            "--bind",
            f"127.0.0.1:{port}",
            "--workers",
            "4",
            "--token",
            token,
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        base = f"http://127.0.0.1:{port}"
        # Wait for /health
        for _ in range(50):
            try:
                with urllib.request.urlopen(f"{base}/health", timeout=0.5) as r:
                    if r.status == 200:
                        break
            except Exception:
                time.sleep(0.1)
        else:
            raise AssertionError("ruminex serve did not become healthy")

        client = MemoryStore.connect(base, token=token)

        def write_doc(i: int) -> str:
            v = client.put_object(
                bucket="default",
                key=f"team/doc_{i}.md",
                data=f"# Note {i}\n\nSerialized writer actor test document {i}.\n".encode(),
                metadata={"batch": "http"},
                index_now=True,
            )
            return v.version_id

        with ThreadPoolExecutor(max_workers=6) as ex:
            vids = list(ex.map(write_doc, range(12)))
        assert len(vids) == 12

        res = client.recall(
            query="Serialized writer actor test document 5",
            bucket="default",
            filters={"batch": "http"},
            hydrate_evidence=True,
        )
        assert len(res) > 0
        assert "document 5" in (res[0].evidence or "")

        stats = client.stats()
        assert stats.object_count == 12
        assert client.verify().ok is True

        # Verify Nordic UI loads at /
        with urllib.request.urlopen(f"{base}/", timeout=2.0) as ui_resp:
            html = ui_resp.read().decode("utf-8")
            assert "#F8FAFC" in html
            assert "Lineage &amp; Span Explorer" in html

        # Switch built-in embedder dim over HTTP (/v1/embedder) and verify recall still works
        new_emb = client.set_embedder(LocalEmbedder(dim=128), reembed=True)
        assert new_emb.dim == 128
        assert client.embedder_info().dim == 128
        res2 = client.recall(
            query="Serialized writer actor test document 5",
            bucket="default",
            filters={"batch": "http"},
        )
        assert len(res2) > 0
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


def test_custom_python_callable_embedder_and_runtime_switch(tmp_path: Path) -> None:
    def my_embedder(texts: list[str]) -> list[list[float]]:
        out = []
        for t in texts:
            tl = t.lower()
            out.append([
                1.0 if "tier" in tl else 0.1,
                1.0 if "blake3" in tl else 0.1,
                1.0 if "incident" in tl else 0.1,
                0.5,
            ])
        return out

    # Start with built-in default embedder (256d)
    store = MemoryStore.open(tmp_path / "emb_store")
    assert store.embedder_info().name == "local-deterministic-v1"
    assert store.embedder_info().dim == 256

    store.put_object(
        bucket="default",
        key="notes/cas.md",
        data=b"# CAS\n\nAll chunks are verified with blake3 hashes.\n",
        index_now=True,
    )

    # Switch at runtime to a custom 4-dim Python callable embedder (auto-infers dim & re-embeds)
    info = store.set_embedder(my_embedder, embedder_name="my-custom-4d", reembed=True)
    assert info.name == "my-custom-4d"
    assert info.dim == 4
    assert store.stats().embedding_dim == 4

    hits = store.recall(query="blake3 hashes", bucket="default", exact=True)
    assert len(hits) == 1
    assert hits[0].vector_score > 0.95


def test_agent_get_more_graph_and_snapshots(tmp_path: Path) -> None:
    store = MemoryStore.open(tmp_path / "agent_graph_store")

    ver = store.put_object(
        bucket="default",
        key="docs/tiered.md",
        data=(
            b"# Intro\n\nRuminex is a tiered memory engine.\n\n"
            b"## Escalation\n\nTier 1 escalates to Tier 2 when confidence is low.\n\n"
            b"## Citations\n\nExact byte ranges point back into immutable CAS packs.\n"
        ),
        metadata={"domain": "memory"},
        index_now=True,
    )
    spans = store.get_spans("default", "docs/tiered.md")
    assert len(spans) >= 3

    objs = store.list_objects("default")
    assert len(objs) == 1
    assert objs[0].key == "docs/tiered.md"

    win = store.expand_span(
        bucket="default",
        key="docs/tiered.md",
        version_id=ver.version_id,
        span_id=spans[1].span_id,
        before=1,
        after=1,
    )
    assert len(win.spans) == 3
    assert win.spans[1].is_target is True
    assert "Tier 1 escalates" in win.spans[1].text

    for _ in range(2):
        store.recall(query="Tier 1 escalates to Tier 2 confidence low", bucket="default")
    run = store.ruminate(bucket="default", mode="consolidate_and_prune", min_hits_to_consolidate=2)
    assert run.epoch == 2
    assert len(run.created_memory_ids) >= 1

    mem_id = run.created_memory_ids[0]
    nb = store.neighbors(mem_id, bucket="default", limit=10)
    assert nb.node_id == mem_id
    assert len(nb.neighbors) >= 1

    graph = store.bucket_graph("default")
    assert graph.epoch == 2
    assert len(graph.nodes) >= 2
    assert len(graph.edges) >= 1

    snap = store.epoch_snapshot(2, bucket="default")
    assert snap.epoch == 2
    assert snap.tier1_active >= 1
    assert snap.tier2_bytes > 0

    # Verify structured knowledge extraction, Distill schedule/runs, and leaf restore
    mems = store.list_memories("default", include_retired=True)
    assert len(mems) >= 1
    assert mems[0].title
    assert len(mems[0].facts) >= 1
    assert mems[0].vitality > 0.0

    sched = store.get_distill_schedule()
    assert sched.cadence == "nightly"
    assert store.extractor_info().name == "local-knowledge-v1"

    distill_run = store.distill(bucket="default", trigger="manual", retire_unused=False)
    assert distill_run.trigger == "manual"
    assert len(store.list_distill_runs()) == 1

    store.retire_memory("default", mem_id)
    restored = store.restore_memory("default", mem_id)
    assert restored.retired is False
    assert restored.vitality > 0.4


def test_python_agent_integrations_langgraph_openai_retriever(tmp_path: Path) -> None:
    from ruminex.integrations import RuminexMemory

    store = MemoryStore.open(tmp_path / "integrations_store")
    # Verify MemoryStore.ingest / store / search aliases
    store.ingest("policies/direct.md", "Direct store ingest works cleanly.")
    direct_res = store.search("direct store ingest", top_k=5)
    assert any("Direct store ingest" in h.text for h in direct_res.hits)

    mem = RuminexMemory(store, agent_id="sre-bot", user_id="alice")
    mem.ingest("policies/sla.md", "# SLA\n\nP1 incidents must be acknowledged within 5 minutes.")
    mem.save_turn(
        "sess-1",
        "What is our P1 acknowledgement SLA?",
        "P1 incidents must be acknowledged within 5 minutes.",
        auto_distill=True,
    )

    ctx = mem.search("P1 acknowledgement 5 minutes", k=10)
    assert "5 minutes" in ctx
    # Backwards-compatible aliases continue to work
    assert "5 minutes" in mem.recall_context("P1 acknowledgement 5 minutes", k=10)

    docs = mem.as_retriever(top_k=5).invoke("P1 acknowledgement SLA")
    assert len(docs) >= 1
    assert any("5 minutes" in d.page_content for d in docs)

    node = mem.as_langgraph_node()
    out = node({"query": "P1 acknowledgement SLA"})
    assert "5 minutes" in out["memory_context"]

    tools = mem.as_openai_tools()
    assert len(tools) == 2
    assert tools[0]["function"]["name"] == "ruminex_search"
    assert tools[1]["function"]["name"] == "ruminex_ingest"
    searched = mem.dispatch_tool("ruminex_search", {"query": "P1 acknowledgement SLA", "top_k": 5})
    assert "5 minutes" in searched
    # Legacy tool name alias also works
    recalled = mem.dispatch_tool("ruminex_recall", {"query": "P1 acknowledgement SLA", "top_k": 5})
    assert "5 minutes" in recalled


def test_python_open_auto_bridges_to_running_server_on_custom_port(tmp_path: Path) -> None:
    import subprocess
    import sys
    import time

    store_dir = tmp_path / "served_store"
    proc = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import sys; from ruminex._cli import main; sys.argv = ['ruminex', 'serve', '--path', sys.argv[1], '--bind', '127.0.0.1:0', '--workers', '2']; main()",
            str(store_dir),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        lock_file = store_dir / "server.json"
        deadline = time.time() + 10.0
        while not lock_file.exists() and time.time() < deadline:
            time.sleep(0.05)
        assert lock_file.exists(), "expected ruminex serve to write server.json"

        # Opening the exact same store path while `ruminex serve` holds the redb lock
        # transparently bridges through the live HTTP server on its custom port!
        store = MemoryStore.open(store_dir)
        assert store._http is not None
        store.ingest("live/doc.md", "Python MemoryStore.open bridges seamlessly to ruminex serve.")
        res = store.search("bridges seamlessly", top_k=5)
        assert any("bridges seamlessly" in h.text for h in res.hits)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()




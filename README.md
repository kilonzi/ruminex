<div align="center">

# Ruminex

**Local-first, Rust-backed agentic memory & hybrid retrieval engine.**

*Fast AI-distilled Atomic Statements (`Derived`) grounded by exact byte offsets in immutable BLAKE3 storage (`Core`) — with a single binary, native MCP server, memory proxy, Python & TypeScript SDKs, and an embedded Nordic workbench UI.*

[![CI](https://github.com/kilonzi/ruminex/actions/workflows/ci.yml/badge.svg)](https://github.com/kilonzi/ruminex/actions/workflows/ci.yml)
[![Release](https://img.shields.io/badge/release-v1.2.6-059669.svg)](https://github.com/kilonzi/ruminex/releases/tag/v1.2.6)
[![PyPI](https://img.shields.io/pypi/v/ruminex.svg)](https://pypi.org/project/ruminex/)
[![License](https://img.shields.io/badge/license-Apache--2.0-2563EB.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/rust-1.89+-orange.svg)](Cargo.toml)
[![Python](https://img.shields.io/badge/python-3.10+-344B63.svg)](pyproject.toml)
[![MCP](https://img.shields.io/badge/MCP-HTTP%20%2B%20stdio-0891B2.svg)](#1-plug-into-claude-code--cursor--windsurf-mcp)

<br />

<img src="docs/assets/search-results.png" alt="Ruminex Blended Search Results and Byte-Grounded Document Viewer (Light Theme)" width="100%" />

<br /><br />

<img src="docs/assets/search-home.png" alt="Ruminex Google-Style Search Home with B/D/C Recent Search Stats (Light Theme)" width="100%" />

<br /><br />

<img src="docs/assets/overview-light.png" alt="Ruminex Concentric Derived and Core Memory Overview (Light Theme)" width="100%" />

</div>

---

## Why Ruminex?

Most agent memory stacks bolt together 3–4 heavy services (Postgres + Qdrant + Neo4j + worker queues) and still serve **stale**, **ungrounded**, or **duplicate** chunks.

Ruminex compiles into **one local-first Rust binary** (`redb` + `tantivy` + `mmap` HNSW + `blake3` CAS packs + `axum`):

- **Derived vs. Core Architecture:** Raw documents live immutably in **Core** (BLAKE3 content-addressed pack segments + exact UTF-8 byte-offset chunks). Demanded hot chunks + their vector nearest neighbors are distilled by AI into clean, deduplicated **Derived Atomic Statements**.
- **Blended Hybrid Search (`k = 10` default):** Ranks Derived statements and undistilled Core chunks together using Reciprocal Rank Fusion (RRF), automatically excluding Core chunks already represented by a matching Derived statement.
- **Exact Byte Grounding:** Every Derived statement stores immutable `SourceRef` byte offsets (`byte_start..byte_end`) back into raw Core documents — zero hallucinated citations.
- **Self-Updating Memory (`SUPERSEDES` & Falling Leaves):** Policy updates (`30 days` → `60 days`) automatically mark older statements stale with inline word diffs and lineage timelines, while unused leaves gently fade and shed (unless locked immortal).
- **Universal Format & Cloud Ingest:** Pure-Rust extractors for PDF (with page citations), DOCX, PPTX, XLSX/XLS/ODS, EPUB, ODT, RTF, EML, SRT/VTT, `.zip` archives, Vision/OCR images, Markdown, and code — locally with live OS file watching & delete reconciliation, or directly from bundled `s3://`, `gs://`, and `az://` cloud buckets.
- **Zero-Friction Agent Drop-In:** Ships with **Streamable HTTP MCP (`/mcp`)** + lock-free stdio **`ruminex mcp`**, **`ruminex proxy`** (drop-in OpenAI/Ollama memory proxy), **Python SDK & adapters** (`.ingest()` / `.search()`, LangGraph, OpenAI Agents, CrewAI, LlamaIndex), **TypeScript SDK** (`@ruminex/client`), **OpenAPI 3.1 (`/openapi.json`)**, and embedded Stripe-style **`/docs`** with a live API/MCP playground.

---

## Architecture

```
Raw Docs / Code / HTML / CSV / Episodes
          │
          ▼  [ Ingest ]  (Zero LLM cost · BLAKE3 CAS packs + BM25 + mmap HNSW vectors)
        CORE  ◄──────────────────────────────────────────────┐
          │                                                  │
          │  Agents search Blended (Derived + Core, k=10)    │ Exact SourceRef
          ▼                                                  │ byte grounding
      [ Distill ]  Demanded hot chunks + NN neighbors        │
          │        ──▶ Ollama / OpenAI / Claude / Gemini     │
          ▼                                                  │
       DERIVED  ──▶ Atomic Statements · Dedup/Reinforce ─────┘
                    DERIVED_FROM · SUPERSEDES · RELATES_TO
                    (Stale & unpopular leaves fade and shed)
```

<div align="center">
  <img src="docs/assets/derived-light.png" alt="Ruminex Derived Knowledge Graph and Falling Leaves (Light Theme)" width="100%" />
</div>

---

## Install & Setup Guide (`v1.2.6`)

### Step 1: Install Ruminex

**Option A — Python (`pip`, prebuilt wheels for macOS / Linux / Windows — includes both the `ruminex` CLI and Python SDK):**
```bash
pip install ruminex
```

**Option B — Docker (GHCR, zero local build):**
```bash
docker run -p 7420:7420 -v $(pwd)/data:/data ghcr.io/kilonzi/ruminex:v1.2.6
```

**Option C — Prebuilt Single Binary (macOS / Linux):**
Download `ruminex-macos-arm64.tar.gz`, `ruminex-macos-x86_64.tar.gz`, or `ruminex-linux-x86_64.tar.gz` from [GitHub Releases](https://github.com/kilonzi/ruminex/releases/latest), extract it onto your `PATH`, or build from source:
```bash
cargo build --release -p ruminex-cli
```

### Step 2: Initialize & Start (Zero-Config Defaults)
Every CLI command defaults `--path` to `$RUMINEX_STORE_PATH` or `./ruminex_store`:
```bash
ruminex init     # creates ./ruminex_store and prints UI, Docs, API & MCP setup
ruminex serve    # starts Web UI, /docs, /v1 API, /mcp, /openapi.json & live file watcher
```
Open **`http://127.0.0.1:7420`** for the Web UI or **`http://127.0.0.1:7420/docs`** for the interactive Stripe-style developer docs & live API/MCP playground. If local **Ollama** is running (e.g. `nomic-embed-text`), Ruminex auto-detects it for 1-click semantic embeddings in **Settings → AI & API Keys**.

Ingest any local folder or cloud bucket right from the CLI (files stay in place by default):
```bash
ruminex ingest-folder ./docs
ruminex ingest-folder s3://my-bucket/runbooks/
ruminex search "refund policy window" --hydrate
```

### Step 3: Configure Your AI Distill Provider (Optional — Works Offline Too)

By default Ruminex works 100% offline with zero API keys. To extract rich AI Atomic Statements during Distill (or Vision/OCR on images), configure a provider in **Settings → AI & API Keys** or create a `.env` file (see [`.env.example`](.env.example)):

```bash
# Option 1: Local Ollama (100% private & free)
ollama pull llama3.2:latest
cat << 'EOF' > .env
RUMINEX_EXTRACTOR_PROVIDER=ollama
RUMINEX_EXTRACTOR_MODEL=llama3.2:latest
RUMINEX_EXTRACTOR_BASE_URL=http://127.0.0.1:11434/v1
EOF

# Option 2: OpenAI / Anthropic / Gemini
# RUMINEX_EXTRACTOR_PROVIDER=openai      # + OPENAI_API_KEY=...
# RUMINEX_EXTRACTOR_PROVIDER=anthropic   # + ANTHROPIC_API_KEY=...
# RUMINEX_EXTRACTOR_PROVIDER=gemini      # + GEMINI_API_KEY=...
```

### Step 4: Connect Your Agents

#### 1. Plug into Claude Code / Cursor / Windsurf (MCP — Streamable HTTP or Stdio)
When `ruminex serve` is running, connect directly via **Streamable HTTP** (`http://127.0.0.1:7420/mcp`) or via the lock-free stdio bridge (`ruminex mcp` automatically bridges to `/mcp` when the server is running):
```json
{
  "mcpServers": {
    "ruminex": {
      "url": "http://127.0.0.1:7420/mcp?bucket=default"
    }
  }
}
```
Or for stdio-only clients (Claude Desktop):
```json
{
  "mcpServers": {
    "ruminex": {
      "command": "ruminex",
      "args": ["mcp", "--url", "http://127.0.0.1:7420/mcp", "--bucket", "default"]
    }
  }
}
```
Exposes 6 native tools: `ruminex_recall` (also accepts `ruminex_search`), `ruminex_ingest`, `ruminex_distill`, `ruminex_expand_context`, `ruminex_neighbors`, and `ruminex_stats`.

#### 2. Drop-In Local Memory Proxy (Any OpenAI / Ollama Client)
```bash
ruminex proxy --upstream http://127.0.0.1:11434/v1
```
Point any OpenAI SDK at `http://127.0.0.1:7421/v1` — Ruminex automatically injects top grounded memories into prompts and records turns into `episodes/`.

#### 3. Python SDK & Agent Framework Adapters
```python
from ruminex import MemoryStore
from ruminex.integrations import RuminexMemory

# Direct store API (defaults to ./ruminex_store, or MemoryStore.connect("http://127.0.0.1:7420"))
store = MemoryStore.open()
store.ingest("policies/refunds.md", "Refunds are allowed within 30 days.")
res = store.search("refund window", top_k=10)

# Drop-in agent memory adapter (LangGraph, OpenAI Agents, CrewAI, LlamaIndex)
mem = RuminexMemory(store, agent_id="sre-bot")
mem.ingest("policies/sla.md", "# SLA\n\nP1 incidents require 5-minute acknowledgement.")
context = mem.search("P1 acknowledgement SLA", k=10)

langgraph_node = mem.as_langgraph_node()
retriever = mem.as_retriever(top_k=10)
openai_tools = mem.as_openai_tools()  # exposes ruminex_search + ruminex_ingest
```

#### 4. TypeScript / Node.js SDK ([sdk/typescript](sdk/typescript))
```ts
import { RuminexClient } from "@ruminex/client";

const client = new RuminexClient({ baseUrl: "http://127.0.0.1:7420" });
await client.ingest("policies/refunds.md", "Refunds are allowed within 30 days.");
const res = await client.search({ query: "refund window", tier_policy: "blended", top_k: 10 });
console.log(res.hits, res.deduped_core_count);
```

---

## Multi-Provider AI Distillation (`.env`)

Copy [`.env.example`](.env.example) to `.env` and choose any provider — Ruminex handles strict JSON extraction, retries with exponential backoff, input/call cost guardrails, and graceful offline fallback:

| Provider | `RUMINEX_EXTRACTOR_PROVIDER` | Default Model | API Key Env |
| :--- | :--- | :--- | :--- |
| **Ollama (Local)** | `ollama` | `llama3.2:latest` | *(none)* |
| **OpenAI** | `openai` | `gpt-4o-mini` | `OPENAI_API_KEY` |
| **Anthropic (Claude)** | `anthropic` | `claude-3-5-haiku-latest` | `ANTHROPIC_API_KEY` |
| **Google Gemini** | `gemini` | `gemini-2.5-flash` | `GEMINI_API_KEY` |
| **vLLM / Groq / OpenRouter** | `openai_compatible` | *(custom)* | `RUMINEX_EXTRACTOR_API_KEY` |
| **Offline Deterministic** | `local` | `local-knowledge-v1` | *(none)* |

---

## Reproducible Benchmarks

Run locally with `.venv/bin/python benchmarks/run_benchmarks.py` (measured on Apple Silicon, 250 multi-section documents / 1,000 Core chunks):

| Metric | Measured Result |
| :--- | :--- |
| Corpus size | 250 docs / **1,000 Core chunks** |
| Core CAS disk footprint | **112 KB** (`blake3` deduplicated packs) |
| Derived-only recall (`k=10`) | **5.61 ms** p50 · **6.19 ms** p95 |
| Blended Derived + Core recall (`k=10`) | **18.41 ms** p50 · **20.51 ms** p95 |
| Core candidates pruned before exact rerank | **87.4%** |
| Policy update (`30d → 60d`) `SUPERSEDES` freshness | **100% PASS** |
| BLAKE3 CAS integrity verification | **0 errors (PASS)** |

---

## Operations & Portability

- **OpenAPI 3.1 & Interactive Docs:** `GET /openapi.json` exposes the full HTTP/MCP schema, and `/docs` embeds interactive Stripe-style documentation with a live API & MCP playground.
- **Live SSE Events:** `GET /v1/events` streams recalls, ingests, Distill progress, live job logs (`job_log`), and leaf sheds in real time (`RUMINEX_WEBHOOK_URL` forwards events to webhooks).
- **Prometheus Metrics:** `GET /metrics` exposes `ruminex_objects_total`, `ruminex_derived_active`, `ruminex_recalls_total`, `ruminex_candidates_pruned_total`, and pack byte gauges.
- **Hardening & Scoped Multi-Tenant Keys:** Configure `--token`, `RUMINEX_API_KEYS="tok_ro:read:default,tok_rw:write:*"`, and `--fs-root` / `--disable-fs-browse` (UI automatically prompts for Bearer token on `401`).
- **Portable `.rmx` Snapshots & Compaction:**
  ```bash
  ruminex snapshot --output backup.rmx
  ruminex restore  --path ./restored_store --input backup.rmx
  ruminex verify
  ruminex compact
  ```

---

## Development & Tests

```bash
# Rust tests (core, server, CLI, MCP, HNSW, snapshots)
cargo test -p ruminex-core -p ruminex-server -p ruminex-cli

# Python bindings & agent integration tests
maturin develop
pytest -v
```

## License

Apache-2.0 — see [LICENSE](LICENSE).

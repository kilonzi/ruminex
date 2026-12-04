<div align="center">

# Ruminex

**Local-first, Rust-backed agentic memory & hybrid retrieval engine.**

*Fast AI-distilled Atomic Statements (`Derived`) grounded by exact byte offsets in immutable BLAKE3 storage (`Core`) — with a single binary, native MCP server, memory proxy, Python & TypeScript SDKs, and an embedded Nordic workbench UI.*

[![CI](https://github.com/kilonzi/ruminex/actions/workflows/ci.yml/badge.svg)](https://github.com/kilonzi/ruminex/actions/workflows/ci.yml)
[![Release](https://img.shields.io/badge/release-v1.2.3-059669.svg)](https://github.com/kilonzi/ruminex/releases/tag/v1.2.3)
[![License](https://img.shields.io/badge/license-Apache--2.0-2563EB.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/rust-1.89+-orange.svg)](Cargo.toml)
[![Python](https://img.shields.io/badge/python-3.10+-344B63.svg)](pyproject.toml)
[![MCP](https://img.shields.io/badge/MCP-stdio%20ready-0891B2.svg)](#2-plug-into-claude-code--cursor--windsurf-mcp)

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
- **Zero-Friction Agent Drop-In:** Ships with **`ruminex mcp`** (Claude Code / Cursor / Windsurf), **`ruminex proxy`** (drop-in OpenAI/Ollama memory proxy), **Python adapters** (LangGraph, OpenAI Agents, CrewAI, LlamaIndex), and a **TypeScript SDK** (`@ruminex/client`).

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

## Install & Setup Guide (`v1.2.3`)

### Step 1: Install Ruminex

**Option A — Python (`pip`, includes both the `ruminex` CLI and Python SDK):**
```bash
# From PyPI
pip install ruminex

# Or install directly from the v1.2.3 GitHub Release tag
pip install "git+https://github.com/kilonzi/ruminex.git@v1.2.3"
```

**Option B — Docker (GHCR, zero local build):**
```bash
docker run -p 7420:7420 -v $(pwd)/data:/data ghcr.io/kilonzi/ruminex:v1.2.3
```

**Option C — Prebuilt Single Binary (macOS / Linux):**
Download `ruminex-macos-arm64.tar.gz`, `ruminex-macos-x86_64.tar.gz`, or `ruminex-linux-x86_64.tar.gz` from [GitHub Releases](https://github.com/kilonzi/ruminex/releases/latest), extract it onto your `PATH`, or build from source:
```bash
cargo build --release -p ruminex-cli
```

### Step 2: Configure Your AI Distill Provider (Optional — Works Offline Too)

By default Ruminex works 100% offline with zero API keys. To extract rich AI Atomic Statements during Distill, create a `.env` file (or copy [`.env.example`](.env.example)):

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

### Step 3: Start the Server & Open the Workbench UI
```bash
ruminex serve --path ./ruminex_store --bind 127.0.0.1:7420 --workers 4 --ui true
```
Open **`http://127.0.0.1:7420`** in your browser. On a fresh store, click **Load Sample Memory** on Overview to seed runbooks, incidents, and billing policies immediately.

### Step 4: Connect Your Agents

#### 1. Plug into Claude Code / Cursor / Windsurf (MCP)
Add to your MCP config (`claude_desktop_config.json` / `.cursor/mcp.json`):
```json
{
  "mcpServers": {
    "ruminex": {
      "command": "ruminex",
      "args": ["mcp", "--path", "./ruminex_store", "--bucket", "default"]
    }
  }
}
```
Exposes 6 native tools: `ruminex_recall`, `ruminex_ingest`, `ruminex_distill`, `ruminex_expand_context`, `ruminex_neighbors`, and `ruminex_stats`.

### 3. Drop-In Local Memory Proxy (Any OpenAI / Ollama Client)
```bash
ruminex proxy \
  --path ./ruminex_store \
  --bind 127.0.0.1:7421 \
  --upstream http://127.0.0.1:11434/v1
```
Point any OpenAI SDK at `http://127.0.0.1:7421/v1` — Ruminex automatically injects top grounded memories into prompts and records turns into `episodes/`.

### 4. Python SDK & Agent Framework Adapters
```python
from ruminex import MemoryStore
from ruminex.integrations import RuminexMemory

store = MemoryStore.open("./ruminex_store")
mem = RuminexMemory(store, agent_id="sre-bot")

# Ingest & Blended Search (k=10 default)
mem.remember("policies/sla.md", "# SLA\n\nP1 incidents require 5-minute acknowledgement.")
context = mem.recall_context("P1 acknowledgement SLA", k=10)

# Drop-in LangGraph node, LangChain/LlamaIndex retriever, or OpenAI tool schemas
langgraph_node = mem.as_langgraph_node()
retriever = mem.as_retriever(top_k=10)
openai_tools = mem.as_openai_tools()
```

### 5. TypeScript / Node.js SDK ([sdk/typescript](sdk/typescript))
```ts
import { RuminexClient } from "@ruminex/client";

const client = new RuminexClient({ baseUrl: "http://127.0.0.1:7420" });
const res = await client.recall({ query: "refund window", tier_policy: "blended", top_k: 10 });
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

- **Live SSE Events:** `GET /v1/events` streams recalls, ingests, Distill progress, and leaf sheds in real time (`RUMINEX_WEBHOOK_URL` forwards events to webhooks).
- **Prometheus Metrics:** `GET /metrics` exposes `ruminex_objects_total`, `ruminex_derived_active`, `ruminex_recalls_total`, `ruminex_candidates_pruned_total`, and pack byte gauges.
- **Scoped Multi-Tenant Keys:** Configure `RUMINEX_API_KEYS="tok_ro:read:default,tok_rw:write:*"` alongside master `--token`.
- **Portable `.rmx` Snapshots & Compaction:**
  ```bash
  ruminex snapshot --path ./ruminex_store --output backup.rmx
  ruminex restore  --path ./restored_store --input backup.rmx
  ruminex compact  --path ./ruminex_store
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

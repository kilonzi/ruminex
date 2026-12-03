# Ruminex

**Local-first, Rust-backed agentic memory & hybrid retrieval engine.**

Ruminex gives AI agents a fast, inspectable, self-improving memory layer backed by content-addressed storage — with zero external database dependencies and a built-in Nordic workbench UI.

---

## How It Works

```
Raw Documents ──▶ [ Ingest ] ──▶ Core (BLAKE3 CAS packs + byte-offset chunks + BM25 + mmap vectors)
                                        │
                         Agents search Blended (Derived + Core)
                                        ▼
                                 [ Distill ]
         Demanded hot Core chunks + nearest-neighbor chunks ──▶ AI (Ollama / OpenAI / Claude / Gemini)
                                        │
                                        ▼
                                 [ Derived ]
         First-class Atomic Statements · Dedup/Reinforce · DERIVED_FROM · SUPERSEDES · RELATES_TO
                             (Stale & unpopular leaves fade and shed)
```

### Core Capabilities
- **Derived vs. Core Architecture:** Immutable BLAKE3-verified CAS pack segments (`Core`) paired with distilled, self-improving **Atomic Statements** (`Derived`).
- **Blended Hybrid Search (`k = 10` default):** Ranks Derived statements and undistilled Core chunks together by accuracy, automatically deduplicating Core chunks already represented by a matching Derived statement.
- **Exact Byte Grounding:** Every Derived statement holds immutable `SourceRef` byte offsets (`byte_start..byte_end`) back into raw Core documents — zero hallucinated citations.
- **Demand + Nearest-Neighbor Distill:** Only hot, demanded Core chunks (plus their vector nearest neighbors) are distilled via AI (`Ollama`, `OpenAI`, `Anthropic`, `Gemini`, or any OpenAI-compatible server), with automatic `SUPERSEDES` invalidation, reinforcement deduplication, and Falling Leaves retirement.
- **Schema-on-Read (Late Binding):** Project structured JSON/tables from raw Core documents without re-ingesting.
- **Single Binary + Python SDK + HTTP Server:** Powered by Rust (`redb`, `tantivy`, `memmap2`, `blake3`, `axum`), exposed via CLI, HTTP/JSON, and PyO3 Python bindings.

---

## Quick Start

### 1. Build & Start the Server + Workbench UI
```bash
cargo build --release -p ruminex-cli
./target/release/ruminex serve --path ./ruminex_store --bind 127.0.0.1:7420 --workers 4 --ui true
```
Open **`http://127.0.0.1:7420`** to explore **Overview · Search · Core · Distill · Derived**.

### 2. Configure AI Statement Extraction (`.env`)
Copy `.env.example` to `.env` and pick any provider:
```bash
cp .env.example .env
```
Supported providers:
- `ollama` (default local: `llama3.2:latest` at `http://127.0.0.1:11434/v1`)
- `openai` (`gpt-4o-mini` / `OPENAI_API_KEY`)
- `anthropic` (`claude-3-5-haiku-latest` / `ANTHROPIC_API_KEY`)
- `gemini` (`gemini-2.5-flash` / `GEMINI_API_KEY`)
- `openai_compatible` (vLLM, OpenRouter, Groq, LM Studio)
- `local` (deterministic offline extraction, zero network calls)

### 3. Python API
```python
from ruminex import MemoryStore

store = MemoryStore.open("./ruminex_store")
store.put_object(
    bucket="default",
    key="policies/billing.md",
    data=b"# Billing\n\nEnterprise credits have a 60-day refund window.",
    metadata={"domain": "billing"},
)

res = store.recall(query="refund window", tier_policy="blended", top_k=10, hydrate_evidence=True)
for hit in res.hits:
    print(hit.tier, round(hit.score * 100), hit.title, hit.text)
```

---

## Development & Tests
```bash
# Rust tests (core, server, CLI)
cargo test -p ruminex-core -p ruminex-server -p ruminex-cli

# Python bindings & tests
maturin develop
pytest -v
```

## License
Apache-2.0

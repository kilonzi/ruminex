# `@ruminex/client`

Official TypeScript / JavaScript client for [Ruminex](https://github.com/kilonzi/ruminex) — local-first, Rust-backed tiered agentic memory & hybrid retrieval engine.

## Install

```bash
npm install @ruminex/client
```

## Quickstart

```ts
import { RuminexClient } from "@ruminex/client";

const client = new RuminexClient({
  baseUrl: "http://127.0.0.1:7420",
  // token: process.env.RUMINEX_TOKEN,
  defaultBucket: "default",
});

// 1. Ingest a document or fact into Core storage
await client.ingest(
  "policies/sla.md",
  "# SLA\n\nP1 incidents require 5-minute acknowledgement.",
  { domain: "ops" },
);

// 2. Blended hybrid search (Derived + Core, BM25 + Vector + Graph)
const res = await client.search({
  query: "P1 acknowledgement SLA",
  tier_policy: "blended",
  top_k: 10,
  hydrate_evidence: true,
});

for (const hit of res.hits) {
  console.log(`[${hit.tier}] ${(hit.score * 100).toFixed(0)}% ${hit.title}: ${hit.text}`);
}

// 3. Trigger Distill
await client.distill();
```

## Methods

- `client.ingest(key, content, metadata?, bucket?, indexNow?)` *(alias: `putObject`)*
- `client.search(opts)` *(alias: `recall`)*
- `client.putEpisode(opts)`
- `client.distill(bucket?, opts?)`
- `client.updateMemory(memoryId, opts, bucket?)`
- `client.expandSpan(opts)`
- `client.neighbors(nodeId, bucket?, limit?)`
- `client.stats()`

## License

Apache-2.0

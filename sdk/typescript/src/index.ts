export type TierPolicy =
  | "blended"
  | "derived_then_ingested"
  | "derived_only"
  | "ingested_only";

export type MemoryTier = "derived" | "ingested";

export interface SourceRef {
  bucket: string;
  key: string;
  version_id: string;
  span_id: string;
  byte_start: number;
  byte_end: number;
  content_hash: string;
}

export interface RecallHit {
  id: string;
  tier: MemoryTier;
  kind: string;
  score: number;
  lexical_score: number;
  vector_score: number;
  confidence: number;
  title: string;
  text: string;
  facts: string[];
  entities: string[];
  evidence: string | null;
  source_refs: SourceRef[];
  metadata: Record<string, string>;
  stale: boolean;
  related_ids: string[];
}

export interface RecallOptions {
  query: string;
  bucket?: string;
  filters?: Record<string, string>;
  tier_policy?: TierPolicy;
  min_confidence?: number;
  top_k?: number;
  exact?: boolean;
  hydrate_evidence?: boolean;
  log_replay?: boolean;
  as_of_ms?: number;
}

export interface RecallResponse {
  query: string;
  bucket: string;
  epoch: number;
  tier_policy: TierPolicy;
  served_tier: MemoryTier;
  escalated: boolean;
  candidates_scanned: number;
  candidates_pruned: number;
  deduped_core_count: number;
  latency_ms: number;
  hits: RecallHit[];
}

export interface EpisodeTurn {
  role: "user" | "assistant" | "system" | string;
  content: string;
  ts_ms?: number;
}

export interface PutEpisodeOptions {
  bucket?: string;
  session_id: string;
  agent_id?: string;
  user_id?: string;
  turns: EpisodeTurn[];
  auto_distill?: boolean;
}

export interface UpdateMemoryOptions {
  title?: string;
  text?: string;
  kind?: string;
  pinned?: boolean;
  valid_until_ms?: number;
}

export interface RuminexClientOptions {
  baseUrl?: string;
  token?: string;
  defaultBucket?: string;
}

export class RuminexClient {
  readonly baseUrl: string;
  readonly token?: string;
  readonly defaultBucket: string;

  constructor(opts: RuminexClientOptions = {}) {
    this.baseUrl = (opts.baseUrl ?? "http://127.0.0.1:7420").replace(/\/+$/, "");
    this.token = opts.token;
    this.defaultBucket = opts.defaultBucket ?? "default";
  }

  private async request<T>(path: string, init: RequestInit = {}): Promise<T> {
    const headers: Record<string, string> = {
      "Content-Type": "application/json",
      ...((init.headers as Record<string, string>) ?? {}),
    };
    if (this.token) {
      headers["Authorization"] = `Bearer ${this.token}`;
    }
    const res = await fetch(`${this.baseUrl}${path}`, { ...init, headers });
    if (!res.ok) {
      throw new Error(`Ruminex HTTP ${res.status}: ${await res.text()}`);
    }
    return (await res.json()) as T;
  }

  async putObject(
    key: string,
    content: string,
    metadata: Record<string, string> = {},
    bucket = this.defaultBucket,
    indexNow = true,
  ) {
    return this.request("/v1/objects", {
      method: "POST",
      body: JSON.stringify({
        bucket,
        key,
        data_utf8: content,
        metadata,
        index_now: indexNow,
      }),
    });
  }

  async ingest(
    key: string,
    content: string,
    metadata: Record<string, string> = {},
    bucket = this.defaultBucket,
    indexNow = true,
  ) {
    return this.putObject(key, content, metadata, bucket, indexNow);
  }

  async search(opts: RecallOptions): Promise<RecallResponse> {
    return this.recall(opts);
  }

  async recall(opts: RecallOptions): Promise<RecallResponse> {
    return this.request<RecallResponse>("/v1/recall", {
      method: "POST",
      body: JSON.stringify({
        query: opts.query,
        bucket: opts.bucket ?? this.defaultBucket,
        filters: opts.filters ?? {},
        tier_policy: opts.tier_policy ?? "blended",
        min_confidence: opts.min_confidence ?? 0.75,
        top_k: opts.top_k ?? 10,
        exact: opts.exact ?? false,
        hydrate_evidence: opts.hydrate_evidence ?? true,
        log_replay: opts.log_replay ?? false,
        as_of_ms: opts.as_of_ms,
      }),
    });
  }

  async putEpisode(opts: PutEpisodeOptions) {
    return this.request("/v1/episodes", {
      method: "POST",
      body: JSON.stringify({
        bucket: opts.bucket ?? this.defaultBucket,
        ...opts,
      }),
    });
  }

  async distill(
    bucket = this.defaultBucket,
    opts: { min_core_hits?: number; retire_unused?: boolean } = {},
  ) {
    return this.request("/v1/distill/run", {
      method: "POST",
      body: JSON.stringify({ bucket, ...opts }),
    });
  }

  async previewDistill(bucket = this.defaultBucket, minCoreHits?: number) {
    return this.request("/v1/distill/preview", {
      method: "POST",
      body: JSON.stringify({ bucket, min_core_hits: minCoreHits }),
    });
  }

  async listMemories(bucket = this.defaultBucket, includeRetired = false) {
    return this.request(
      `/v1/memories/${encodeURIComponent(bucket)}?include_retired=${includeRetired}`,
    );
  }

  async updateMemory(
    memoryId: string,
    patch: UpdateMemoryOptions,
    bucket = this.defaultBucket,
  ) {
    return this.request(
      `/v1/memories/${encodeURIComponent(bucket)}/${encodeURIComponent(memoryId)}`,
      { method: "PATCH", body: JSON.stringify(patch) },
    );
  }

  async neighbors(nodeId: string, limit = 12, bucket = this.defaultBucket) {
    return this.request(
      `/v1/neighbors/${encodeURIComponent(bucket)}/${encodeURIComponent(nodeId)}?limit=${limit}`,
    );
  }

  async stats() {
    return this.request("/v1/stats");
  }

  async verify() {
    return this.request("/v1/verify", { method: "POST", body: "{}" });
  }

  async ingestSource(opts: {
    source_uri: string;
    bucket?: string;
    keep_in_place?: boolean;
    include_globs?: string[];
    exclude_globs?: string[];
    metadata?: Record<string, string>;
    index_now?: boolean;
  }) {
    return this.request("/v1/jobs/ingest", {
      method: "POST",
      body: JSON.stringify({
        bucket: opts.bucket ?? this.defaultBucket,
        keep_in_place: opts.keep_in_place ?? true,
        include_globs: opts.include_globs ?? [],
        exclude_globs: opts.exclude_globs ?? [],
        metadata: opts.metadata ?? {},
        index_now: opts.index_now ?? true,
        source_uri: opts.source_uri,
      }),
    });
  }

  async listJobs(kind?: string, limit = 50) {
    const qs = `?limit=${limit}${kind ? `&kind=${encodeURIComponent(kind)}` : ""}`;
    return this.request(`/v1/jobs${qs}`);
  }

  async getJob(jobId: string) {
    return this.request(`/v1/jobs/${encodeURIComponent(jobId)}`);
  }
}

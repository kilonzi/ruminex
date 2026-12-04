use serde_json::{json, Value};

pub fn openapi_spec() -> Value {
    json!({
        "openapi": "3.1.0",
        "info": {
            "title": "Ruminex Memory & Hybrid Retrieval API",
            "version": env!("CARGO_PKG_VERSION"),
            "description": "Local-first, Rust-backed tiered agentic memory and hybrid BM25 + vector + graph retrieval engine with Streamable HTTP MCP, live OS file watching, and BLAKE3 CAS."
        },
        "servers": [
            { "url": "http://127.0.0.1:7420", "description": "Local Ruminex server" }
        ],
        "components": {
            "securitySchemes": {
                "bearerAuth": {
                    "type": "http",
                    "scheme": "bearer"
                }
            }
        },
        "paths": {
            "/health": {
                "get": {
                    "summary": "Server health & store metadata",
                    "responses": { "200": { "description": "OK" } }
                }
            },
            "/openapi.json": {
                "get": {
                    "summary": "OpenAPI 3.1 schema",
                    "responses": { "200": { "description": "OpenAPI document" } }
                }
            },
            "/mcp": {
                "get": {
                    "summary": "Streamable HTTP MCP server capabilities & tool manifest",
                    "responses": { "200": { "description": "MCP info JSON" } }
                },
                "post": {
                    "summary": "Streamable HTTP MCP JSON-RPC 2.0 endpoint",
                    "requestBody": {
                        "required": true,
                        "content": {
                            "application/json": {
                                "example": {
                                    "jsonrpc": "2.0",
                                    "id": 1,
                                    "method": "tools/list",
                                    "params": {}
                                }
                            }
                        }
                    },
                    "responses": { "200": { "description": "JSON-RPC 2.0 response" } }
                }
            },
            "/v1/stats": {
                "get": {
                    "summary": "Store counts, recall telemetry, and disk footprint",
                    "responses": { "200": { "description": "StoreStats JSON" } }
                }
            },
            "/v1/recall": {
                "post": {
                    "summary": "Hybrid BM25 + vector + graph search across Derived and Core memory",
                    "requestBody": {
                        "required": true,
                        "content": {
                            "application/json": {
                                "example": {
                                    "bucket": "default",
                                    "query": "refund policy window",
                                    "tier_policy": "blended",
                                    "top_k": 10,
                                    "hydrate_evidence": true
                                }
                            }
                        }
                    },
                    "responses": { "200": { "description": "RecallResponse" } }
                }
            },
            "/v1/objects": {
                "post": {
                    "summary": "Ingest a single document (UTF-8 or base64 binary like PDF/DOCX/XLSX/image)",
                    "responses": { "200": { "description": "ObjectVersion" } }
                }
            },
            "/v1/objects/{bucket}": {
                "get": {
                    "summary": "List objects in a bucket",
                    "parameters": [{ "name": "bucket", "in": "path", "required": true, "schema": { "type": "string" } }],
                    "responses": { "200": { "description": "Array of ObjectSummary" } }
                }
            },
            "/v1/objects/{bucket}/{key}": {
                "get": {
                    "summary": "Fetch raw bytes or ?extracted=true text (sets X-Ruminex-Drift header on reference-mode drift)",
                    "parameters": [
                        { "name": "bucket", "in": "path", "required": true, "schema": { "type": "string" } },
                        { "name": "key", "in": "path", "required": true, "schema": { "type": "string" } }
                    ],
                    "responses": { "200": { "description": "Document bytes or extracted text" } }
                },
                "delete": {
                    "summary": "Soft-delete object and mark dependent Derived memories stale",
                    "parameters": [
                        { "name": "bucket", "in": "path", "required": true, "schema": { "type": "string" } },
                        { "name": "key", "in": "path", "required": true, "schema": { "type": "string" } }
                    ],
                    "responses": { "200": { "description": "Deletion summary" } }
                }
            },
            "/v1/sources": {
                "get": { "summary": "List registered local & cloud data sources", "responses": { "200": { "description": "Array of DataSourceRecord" } } },
                "post": { "summary": "Register and optionally watch & sync a local folder or cloud bucket (s3://, gs://, az://)", "responses": { "200": { "description": "DataSourceRecord + optional JobRecord" } } }
            },
            "/v1/sources/{source_id}/sync": {
                "post": {
                    "summary": "Trigger incremental source sync + delete reconciliation",
                    "parameters": [{ "name": "source_id", "in": "path", "required": true, "schema": { "type": "string" } }],
                    "responses": { "200": { "description": "JobRecord" } }
                }
            },
            "/v1/jobs": {
                "get": { "summary": "List active running jobs (with streamed logs) and persisted job history", "responses": { "200": { "description": "Array of JobRecord" } } }
            },
            "/v1/distill/preview": {
                "post": { "summary": "Dry-run Distill hot chunk grouping & token estimate (0 LLM calls)", "responses": { "200": { "description": "DistillPreview" } } }
            },
            "/v1/distill/run": {
                "post": { "summary": "Run a Distill pass to promote hot Core chunks into Derived statements", "responses": { "200": { "description": "DistillRunRecord" } } }
            },
            "/v1/distill/schedules": {
                "get": { "summary": "List unified schedules (distill, ingest, verify, compact)", "responses": { "200": { "description": "Array of DistillSchedule" } } },
                "post": { "summary": "Create a unified schedule", "responses": { "200": { "description": "DistillSchedule" } } }
            },
            "/v1/embedder": {
                "get": { "summary": "Get active embedder configuration", "responses": { "200": { "description": "EmbedderInfo" } } },
                "post": { "summary": "Switch embedder (local or OpenAI/Ollama compatible) and optionally re-embed", "responses": { "200": { "description": "EmbedderInfo" } } }
            },
            "/v1/embedder/discover": {
                "get": { "summary": "Probe local Ollama for available neural embedding and LLM models", "responses": { "200": { "description": "Discovery report" } } }
            },
            "/v1/extractor": {
                "get": { "summary": "Get active Distill LLM extractor", "responses": { "200": { "description": "ExtractorInfo" } } },
                "post": { "summary": "Configure Distill & Vision LLM extractor", "responses": { "200": { "description": "ExtractorInfo" } } }
            },
            "/v1/events": {
                "get": { "summary": "Server-Sent Events (SSE) live stream of recall, ingest, distill, and job_log events", "responses": { "200": { "description": "text/event-stream" } } }
            },
            "/v1/snapshot/export": {
                "get": { "summary": "Download portable BLAKE3-verified .rmx backup archive", "responses": { "200": { "description": "application/octet-stream" } } }
            },
            "/v1/snapshot/import": {
                "post": { "summary": "Restore a .rmx snapshot archive", "responses": { "200": { "description": "SnapshotSummary" } } }
            }
        }
    })
}

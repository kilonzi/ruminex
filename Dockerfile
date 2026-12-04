# Multi-stage Dockerfile for Ruminex (single static-ish Rust server + embedded Nordic UI)
FROM rust:1-slim-bookworm AS builder
WORKDIR /src
RUN apt-get update && apt-get install -y --no-install-recommends pkg-config libssl-dev ca-certificates && rm -rf /var/lib/apt/lists/*
COPY Cargo.toml Cargo.lock ./
COPY crates ./crates
RUN cargo build --release -p ruminex-cli

FROM debian:bookworm-slim
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates && rm -rf /var/lib/apt/lists/*
COPY --from=builder /src/target/release/ruminex /usr/local/bin/ruminex
VOLUME ["/data"]
ENV RUMINEX_FS_ROOT=/data
EXPOSE 7420
ENTRYPOINT ["ruminex"]
CMD ["serve", "--path", "/data/ruminex_store", "--bind", "0.0.0.0:7420", "--workers", "4", "--ui", "true", "--fs-root", "/data"]

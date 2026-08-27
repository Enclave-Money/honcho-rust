<!-- markdownlint-disable MD033 -->
<div align="center">
  <a href="https://github.com/Enclave-Money/honcho-rust" target="_blank">
    <img src="assets/honcho.svg" alt="Honcho" width="400">
  </a>
</div>
<!-- markdownlint-enable MD033 -->

---

[![GitHub](https://img.shields.io/badge/GitHub-Enclave--Money%2Fhoncho--rust-181717?logo=github)](https://github.com/Enclave-Money/honcho-rust)
[![Discord](https://img.shields.io/discord/1016845111637839922?style=flat&logo=discord&logoColor=23ffffff&label=Plastic%20Labs&labelColor=235865F2)](https://discord.gg/honcho)

**Honcho is memory infrastructure for building stateful agents that understand changing people, agents, groups, projects, and ideas over time.**

This repo is a **Rust rewrite** of [plastic-labs/honcho](https://github.com/plastic-labs/honcho). It speaks the same v3 HTTP API, so existing Python and TypeScript clients still work against it. The server is Axum plus SQLite. The first-party client in this tree is the `honcho` crate.

Store messages and events, let Honcho reason in the background, then query peer representations, session context, search results, or natural-language insights.

## Contents

- [Start Here](#start-here)
- [Why Honcho](#why-honcho)
- [The Honcho Loop](#the-honcho-loop)
- [Quickstart](#quickstart)
- [What Honcho Gives You](#what-honcho-gives-you)
- [Core Concepts](#core-concepts)
- [Python vs Rust](#python-vs-rust)
- [Self-hosting](#self-hosting)
- [Crates](#crates)
- [Configuration](#configuration)
- [Learn More](#learn-more)
- [License](#license)

## Start Here

| I want to... | Path | Get started |
| --- | --- | --- |
| Add memory to a Rust app | `honcho` crate | [Quickstart](#quickstart) |
| Run the server | `honcho-server` | [Self-hosting](#self-hosting) |
| Point an existing Python/TS SDK at this server | same v3 HTTP API | `HONCHO_URL=http://localhost:8000` |

## Why Honcho

| Capability | What it means |
| --- | --- |
| Reasoning-first memory | Extracts conclusions from conversations and events, not just matching chunks. |
| Peer-centric model | Tracks users, agents, groups, projects, and ideas as entities that change over time. |
| Multi-peer perspective | Models what one peer knows about another when configured. |
| Drop-in HTTP | Same `/v3` routes as upstream Honcho. |
| Fast local core | Rust + SQLite for ingest, list, search, and representation. |

## The Honcho Loop

1. **Store** conversations, events, documents, or tool traces as messages on a session.
2. **Reason**: Honcho processes the queue in the background and updates peer representations.
3. **Query**: ask Honcho for context, search results, peer representations, or a natural-language answer.
4. **Inject**: drop the result into any LLM call or agent framework.

Workspaces hold peers, peers participate in sessions, messages live on sessions, and Honcho builds a per-peer representation you query through chat or `representation`.

## Quickstart

Run the server locally (see [Self-hosting](#self-hosting)), then add the client:

```toml
# Cargo.toml
[dependencies]
honcho = { git = "https://github.com/Enclave-Money/honcho-rust" }
tokio = { version = "1", features = ["full"] }
```

```rust
use honcho::Honcho;

#[tokio::main]
async fn main() -> honcho::Result<()> {
    // Defaults to HONCHO_URL, or http://localhost:8000.
    let honcho = Honcho::new("my-app-testing")
        .base_url("http://localhost:8000");

    let alice = honcho.peer("alice");
    let tutor = honcho.peer("tutor");
    let session = honcho.session("session-1");

    // 1. Store
    session
        .add_messages([
            alice.message("Hey there, can you help me with my math homework?"),
            tutor.message("Absolutely. Send me your first problem!"),
        ])
        .await?;

    // 2. Reason: happens asynchronously in the background.

    // 3. Query
    let answer = alice
        .chat("What learning styles does the user respond to best?")
        .await?;
    let context = session.context(true, 10_000).await?;

    // 4. Inject: context.messages is prompt-ready.
    println!("{answer}");
    println!("{} messages in context", context.messages.len());
    Ok(())
}
```

Auth is off by default. If you turn it on, chain `.api_key(...)` or set `HONCHO_API_KEY`.

A slightly longer smoke of the same SDK lives at `crates/honcho/examples/sensible.rs`:

```bash
cargo run -p honcho --example sensible -- http://127.0.0.1:8000
```

Background reasoning is asynchronous. Newly added messages may take a moment to show up in chat. For a low-latency snapshot, call `peer.representation()`.

## What Honcho Gives You

| Need | Rust API |
| --- | --- |
| Save interaction history | `session.add_messages(...)` |
| Ask what Honcho knows about a peer | `peer.chat(...)` |
| Get prompt-ready context | `session.context(summary, tokens)` |
| Search | `peer.search(...)`, `session.search(...)`, `honcho.search(...)` |
| Low-latency static representations | `peer.representation(...)` |
| Inspect background processing | `honcho.queue_status(...)` |

The HTTP surface is the Honcho [v3 API](https://honcho.dev/docs/v3/api-reference/introduction). Python (`honcho-ai`) and TypeScript (`@honcho-ai/sdk`) clients talk to this server unchanged.

## Core Concepts

Honcho organises everything around **peers**. Humans and AI agents are first-class entities. Peers exchange messages in sessions. Honcho reasons over those messages and builds a representation of each peer.

- **Workspace**: top-level container. Isolates data between use cases.
- **Peer**: any participant, human or agent.
- **Session**: a conversation. Many-to-many with peers.
- **Message**: an atomic data unit on a session.

What you query out:

- **Conclusions**: extracted facts (deductive and inductive).
- **Representations**: static snapshots of what Honcho knows about a peer.
- **Peer cards**: compact identity summaries.
- **Session context / summaries**: prompt-ready bundles for long-running conversations.

## Python vs Rust

Measured 2026-08-27 3:46 PM IST on an 8-thread Intel Xeon (16 GB RAM). **Deriver and LLM disabled** on both sides, so these are API + database times, not the model provider. Python is FastAPI/uvicorn + Postgres. Rust is release `honcho-server` (`rustc 1.85.0`) + SQLite.

| Workload | Python | Rust | Python / Rust |
| --- | --- | --- | --- |
| GET `/health` (50 req) | 0.64 ms (med 0.60, n=50) | 1.12 ms (med 1.05, n=50) | 0.57× |
| Create workspace + 2 peers + session + 20 messages | 39.50 ms (med 39.32, n=5) | 11.61 ms (med 11.58, n=5) | 3.4× |
| List messages | 4.58 ms (med 4.78, n=5) | 1.29 ms (med 1.20, n=5) | 3.56× |
| Keyword search | 3.26 ms (med 3.18, n=5) | 1.14 ms (med 1.08, n=5) | 2.87× |
| Peer representation (no chat LLM) | 2.80 ms (med 2.83, n=5) | 1.11 ms (med 1.06, n=5) | 2.52× |
| POST 1 message × 50 | 9.70 ms (med 9.56, n=50) | 1.55 ms (med 1.52, n=50) | 6.24× |
| 20 parallel GET `/health` (wall) | 13.46 ms (1486 rps) | 37.55 ms (533 rps) | 0.36× |

Rust is about **6× faster** posting a single message and about **3×** on session setup, list, search, and representation. Tiny `/health` (and 20-way parallel health) is still quicker on Python/uvicorn.

Chat and deriver wall time is dominated by the model provider. Those paths were not timed here.

## Self-hosting

```bash
git clone https://github.com/Enclave-Money/honcho-rust.git
cd honcho-rust
cargo run -p honcho-server --release
```

Listens on `0.0.0.0:8000`. Health check: `GET /health`.

```rust
let honcho = Honcho::new("my-app-testing").base_url("http://localhost:8000");
```

Or `export HONCHO_URL=http://localhost:8000`.

## Crates

| Crate | What it is |
| --- | --- |
| `honcho-server` | Axum HTTP API (`cargo run -p honcho-server`) |
| `honcho` | Async Rust client SDK |
| `honcho-core` | Types, SQLite storage, deriver |

```bash
cargo test
cargo build --release
```

## Configuration

| Variable | Default | Meaning |
| --- | --- | --- |
| `HONCHO_DB_PATH` or `DATABASE_URL` | `honcho.db` | SQLite path (`sqlite://` prefix stripped; `:memory:` supported) |
| `HONCHO_HOST` | `0.0.0.0` | Bind address |
| `HONCHO_PORT` | `8000` | Bind port |
| `DERIVER_ENABLED` | `true` | Background reasoning |
| `DERIVER_INLINE` | `false` | Process the deriver queue inside the request (useful in tests) |
| `AUTH_USE_AUTH` | `false` | Require `Authorization: Bearer` |
| `AUTH_JWT_SECRET` | unset | HS256 secret when auth is on |
| `HONCHO_API_KEY` | unset | SDK bearer token |
| `LLM_OPENAI_API_KEY` | unset | OpenAI-compatible key for deriver / chat / embeddings |
| `LLM_OPENAI_BASE_URL` | unset | Override base URL (OpenRouter, local, etc.) |
| `RUST_LOG` | `info` | `tracing` filter |

When `DERIVER_INLINE` is false the server ticks the queue every 250ms. Chat, representation, and context still work if the queue has not caught up.

## Learn More

- [Honcho docs](https://honcho.dev/docs/): product, HTTP API, and the original Python/TS SDKs.
- [plastic-labs/honcho](https://github.com/plastic-labs/honcho): upstream Python server.
- [Plastic Labs blog](https://blog.plasticlabs.ai/): design philosophy.

## License

AGPL-3.0. See [LICENSE](./LICENSE).

# `context-gc` — Generational Garbage Collection for LLM Context Windows

[![CI](https://github.com/kallurisandeepkumar/context-gc/actions/workflows/ci.yml/badge.svg)](https://github.com/kallurisandeepkumar/context-gc/actions/workflows/ci.yml) [![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/downloads/) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE) [![Zero dependencies](https://img.shields.io/badge/dependencies-zero-brightgreen.svg)](#drop-it-into-an-existing-agent-2-options)

## Drop it into an existing agent (2 options)

> Not on PyPI yet — install from GitHub: `pip install git+https://github.com/kallurisandeepkumar/context-gc` (or clone the repo and run with `PYTHONPATH=src`, as below).

### Option 1: Proxy (no code changes)

Run the local proxy, then point your existing OpenAI-compatible client at it:

```bash
PYTHONPATH=src python3 -m context_gc proxy --port 8787
export OPENAI_BASE_URL=http://127.0.0.1:8787
```

### Option 2: Python SDK

```python
from context_gc import ContextGC, GCConfig

gc = ContextGC(
    session_id="agent-run-42",
    config=GCConfig(pricing_preset="anthropic_sonnet"),
)

# Drop-in optimizer for any OpenAI-format agent loop
opt_messages, opt_tools, events, cost = gc.optimize_openai_messages(
    messages, tools=tools
)
```

> **JVM-style generational memory management, deterministic liveness analysis, KV-cache-aware compaction, and reversible page-fault recall for long-running AI agents.**

Zero external dependencies in the core package (Python 3.9+ stdlib), with optional extras for `tiktoken` and `rich`.

---

## Why Naive Context Compression Fails (The KV-Cache Trap)

Most agent frameworks manage growing context windows with two blunt hacks:
1. **Sliding-window truncation** — shifts out early messages, silently forgetting initial constraints *and* busting the LLM provider's prompt cache on every turn.
2. **Naive deletion / summarization** — mutates or summarizes old messages frequently, destroying exact symbols/line numbers and triggering expensive **KV-cache rewrites**.

Under modern prompt caching (e.g., Anthropic Sonnet: **\$3.75 / 1M cache write** vs **\$0.30 / 1M cached read** — a **12.5×** penalty), mutating message #3 on turn 15 invalidates the cached prefix for messages #4–15. **Deleting dead tokens every turn (`aggressive_gc`) actually costs +26% to +27% MORE than doing no GC at all!**

`context-gc` solves this by bringing **Generational Garbage Collection** from OS/VM runtimes to LLM context windows.

---

## Architecture: The Watermark Generational Boundary

Because LLM prompts require strict chronological ordering and byte-identical prefixes for KV-cache hits, `context-gc` partitions the heap using two watermarks without scrambling message order:

```text
Index:  0 ────────── gen0_end ──────────────── old_watermark ──────────── N
        ┌─────────────┬──────────────────────────┬────────────────────────┐
        │ Gen 0       │ Gen 1 (Old / Tenured)    │ Gen 2 (Young / Eden)   │
        │ Pinned Root │ Frozen during Minor GC   │ Append-only until full │
        │ 100% Cached │ ROI-gated Major GC only  │ Batched Minor GC sweep │
        └─────────────┴──────────────────────────┴────────────────────────┘
                                                       │ (evict dead/stale)
                                                       ▼
                                         SQLite Cold Store (Swap Space)
                                       Reversible via context_recall(ref_id)
```

### Core Systems Primitives

1. **Deterministic Liveness & Reachability (`liveness.py`, Zero-LLM Fast Path)**
   - **GC Roots (Gen 0 / Pinned):** System prompts, tool schemas, initial user goal, and explicit `@pin` constraints are never evicted.
   - **Supersession (Dead Writes & Stale Reads):** Re-reading `src/auth.py` marks the earlier `read_file("src/auth.py")` payload `DEAD`; editing `src/auth.py` marks prior reads `STALE_READ`; repeated searches supersede earlier dumps.
   - **Resolved Exec Failures:** A passing `pytest` run (`exit_code == 0`) marks earlier verbose failing tracebacks of the same test command `DEAD`.
   - **Working-Set Protection & Ephemeral Aging:** The *latest* read of any actively edited file stays `LIVE`; unreferenced one-off doc/grep dumps age into `EVICTABLE`.

2. **Batched Eden-Fill Minor GC + O(1) Promotion (`engine.py`)**
   - Young Gen stays **append-only** between collections so consecutive turns enjoy ~85–95% KV-cache hits.
   - When Young Gen hits its Eden budget (or tail ROI turns positive), **Minor GC** sweeps all accumulated Young garbage in **one single batch** without touching `[0 .. old_watermark)`.
   - Promotion simply advances `old_watermark` past clean survivors in **O(1)** with **zero byte mutations**.

3. **KV-Cache-Aware Major GC ROI Model (`cost_model.py`)**
   Old Gen compaction only fires when expected future cached-read savings beat the one-time KV-cache invalidation penalty (or hard context pressure triggers):

   $$\text{Dead Tokens} \times P_{\text{cached\_read}} \times E[\text{remaining turns}] \;>\; \text{Surviving Prefix} \times (P_{\text{cache\_write}} - P_{\text{cached\_read}}) \times \text{margin}$$

4. **Reversible Cold Store & Page-Fault Recall (`store.py`)**
   Evicted payloads are persisted in SQLite and replaced with a compact tombstone:
   ```text
   [GC: offloaded read_file(src/auth/jwt_service.py) | superseded_read(src/auth/jwt_service.py) | 2840 tok -> mem://gc_0001_a4f91b; call context_recall('mem://gc_0001_a4f91b') if needed]
   ```
   Agents can fault any offloaded payload back on demand via `context_recall(ref_id)`.

---

## Live Coding-Agent Benchmark

Context GC used **15.1% fewer end-to-end tokens** than full-history prompting
across four synthetic Python coding tasks run with GPT-6.1 Terra through the
Codex CLI. Both configurations passed **all 60 acceptance checks**. Token totals
are the CLI-reported input plus output for every model call, including recall.

| Task | Full history | Context GC | Token reduction |
| :--- | ---: | ---: | ---: |
| Retry backoff | 47,305 | 40,147 | 15.1% |
| Catalog pagination | 47,148 | 40,030 | 15.1% |
| Invoice total | 47,063 | 39,908 | 15.2% |
| Support ticket routing | 47,162 | 40,010 | 15.2% |
| **Combined** | **188,678** | **160,095** | **15.1%** |

In the routing task, prefetch recovered two thresholds from the same older
revision. That reduced the GC run from five model calls in the earlier pilot to
three in this run.

From the repository root, use Python 3.9+ and a signed-in Codex CLI with access
to `gpt-6.1-terra`. The runner needs no Python dependencies beyond the standard
library and this checkout.

```bash
codex login status
python3 benchmarks/live_context_benchmark.py --prefetch-recall-chars 240 \
  --task retry --task pagination --task invoice --task routing --output live-results.json
python3 benchmarks/live_context_benchmark.py --score --output live-results.json
```

The first command pair checks sign-in and collects live usage. Scoring runs
locally against the same 15 cases per task for both configurations. Each live
run may produce different token counts or model outputs. To check the published
run offline, omit `--output` and pass the recorded JSON to `--score`:

```bash
python3 benchmarks/live_context_benchmark.py --score benchmarks/results/gpt-6.1-terra.json
```

[Benchmark runner](benchmarks/live_context_benchmark.py) · [Recorded usage and scores](benchmarks/results/gpt-6.1-terra.json)

## Simulated Benchmark Results

Run via `PYTHONPATH=src python3 -m context_gc benchmark --pricing anthropic_sonnet`:

### `swe_coding_agent` (22 turns, Anthropic Sonnet prompt caching)

| Policy | Total Input Tok | Peak Tok | KV Cache Hit | Real Input Cost | vs NoGC | Min/Maj GC | Active Retention | Lossless Recall |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| `no_gc` | 755,284 | 52,346 | 93.1% | \$0.4072 | baseline | 0 / 0 | 100.0% | 100.0% |
| `sliding_window` | 133,322 | 8,511 | 60.4% | \$0.2219 | -45.5% | 0 / 9 | **83.3%** | **62.5%** |
| `naive_summary` | 168,698 | 14,994 | 52.1% | \$0.3291 | -19.2% | 0 / 9 | **83.3%** | **62.5%** |
| `aggressive_gc` *(naive per-turn)* | 309,604 | 23,086 | 60.2% | \$0.5179 | **+27.2%** | 0 / 9 | 100.0% | 100.0% |
| **`generational_gc`** | **447,116** | **39,728** | **82.9%** | **\$0.3984** | **-2.1%** | **3 / 1** | **100.0%** | **100.0%** |

### `flaky_ci_debug_loop` (19 turns, Anthropic Sonnet prompt caching)

| Policy | Total Input Tok | Peak Tok | KV Cache Hit | Real Input Cost | vs NoGC | Min/Maj GC | Active Retention | Lossless Recall |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| `no_gc` | 448,016 | 36,785 | 91.6% | \$0.2634 | baseline | 0 / 0 | 100.0% | 100.0% |
| `sliding_window` | 145,651 | 8,463 | 43.0% | \$0.3293 | **+25.1%** | 0 / 9 | 100.0% | **66.7%** |
| `naive_summary` | 134,516 | 8,671 | 68.9% | \$0.1841 | -30.1% | 0 / 4 | 100.0% | **66.7%** |
| `aggressive_gc` | 169,360 | 15,517 | 67.6% | \$0.2398 | -8.9% | 0 / 5 | 100.0% | 100.0% |
| **`generational_gc`** | **207,022** | **15,829** | **77.3%** | **\$0.2235** | **-15.1%** | **4 / 0** | **100.0%** | **100.0%** |

### `deep_research_agent` (17 turns, Anthropic Sonnet prompt caching)

| Policy | Total Input Tok | Peak Tok | KV Cache Hit | Real Input Cost | vs NoGC | Min/Maj GC | Active Retention | Lossless Recall |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| `no_gc` | 189,590 | 14,281 | 92.1% | \$0.1083 | baseline | 0 / 0 | 100.0% | 100.0% |
| `sliding_window` | 113,222 | 7,911 | 73.2% | \$0.1381 | **+27.6%** | 0 / 3 | **60.0%** | **66.7%** |
| `naive_summary` | 91,850 | 9,329 | 82.3% | \$0.0830 | -23.3% | 0 / 1 | 100.0% | **66.7%** |
| `aggressive_gc` | 67,225 | 7,814 | 49.6% | \$0.1364 | **+26.0%** | 0 / 5 | 100.0% | 100.0% |
| **`generational_gc`** | **86,252** | **13,588** | **80.1%** | **\$0.0845** | **-21.9%** | **1 / 0** | **100.0%** | **100.0%** |

*Under OpenAI GPT-4o pricing (`--pricing openai_gpt4o`), `generational_gc` cuts input costs by **-43% to -52%** vs `no_gc` while keeping **100% active retention and 100% lossless recall**.*

---

## Quickstart

### 1. Run Benchmarks & Live Heap Visualizer
```bash
cd context-gc

# Head-to-head benchmark suite (anthropic_sonnet, openai_gpt4o, vllm_local)
PYTHONPATH=src python3 -m context_gc benchmark --pricing anthropic_sonnet

# Live step-by-step generational heap walkthrough + page-fault recall demo
PYTHONPATH=src python3 -m context_gc demo
```

### 2. Python SDK Usage
```python
from context_gc import ContextGC, GCConfig

gc = ContextGC(
    session_id="agent-run-42",
    config=GCConfig(pricing_preset="anthropic_sonnet"),
)

# Drop-in optimizer for any OpenAI-format agent loop
opt_messages, opt_tools, events, cost = gc.optimize_openai_messages(
    messages, tools=tools
)

# Page-fault any evicted object if the model calls context_recall(ref_id)
original_payload = gc.recall("mem://gc_0001_a4f91b")
```

Set `GCConfig(prefetch_recall_chars=240)` to let the OpenAI-format SDK attach a
short, verbatim excerpt when a user asks for historical context such as an
"original contract". The SDK restores the matching lines in source order when
they come from a single visible cold-store revision and fit the combined cap.
For that request, the excerpt replaces the tombstone in its original tool
result. This can save a second model call and can invalidate the cached suffix
from that result onward. The full payload remains available through `gc.recall()`.

### 3. Drop-In OpenAI / Anthropic HTTP Proxy
Point any existing agent (`OPENAI_BASE_URL=http://127.0.0.1:8787` or `ANTHROPIC_BASE_URL=http://127.0.0.1:8787`) at the proxy with zero code changes:

```bash
# Dry-run mode (no API keys required)
PYTHONPATH=src python3 -m context_gc proxy --port 8787 --dry-run

# Live proxy mode forwarding to OpenAI / Anthropic
PYTHONPATH=src python3 -m context_gc proxy --port 8787 --db .context_gc/cold_store.db
```

Live inspection endpoints exposed by the proxy:
- `GET /_gc/health` — liveness check
- `GET /_gc/stats` — aggregate & per-session tokens reclaimed, KV-cache hit rate, and cold store metrics
- `GET /_gc/heap?session_id=<id>` — live Gen 0 / Gen 1 / Gen 2 object map
- `GET /_gc/recall/<ref_id>` — fault any evicted object directly from SQLite Cold Store

### 4. Run Tests
```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

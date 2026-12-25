"""Command-line interface for `context-gc` (benchmark, demo, proxy, inspect)."""

from __future__ import annotations

import argparse
import json
import sys
from typing import List, Optional

from .benchmarks.runner import run_benchmark_suite
from .benchmarks.traces import build_swe_coding_trace, get_all_workloads
from .cost_model import PRICING_PRESETS, get_pricing_model
from .engine import GenerationalGCEngine
from .heap import ContextHeap
from .proxy import ContextGCProxyServer, ProxySessionManager
from .store import ColdStore
from .types import GCConfig
from .visualizer import (
    render_benchmark_table,
    render_gc_event,
    render_heap_bar,
    render_heap_table,
)


def cmd_benchmark(args: argparse.Namespace) -> int:
    workloads = [args.workload] if args.workload else None
    suite = run_benchmark_suite(
        pricing_preset=args.pricing,
        workload_names=workloads,
    )
    if args.json:
        serializable = {
            name: [r.__dict__ for r in res_list] for name, res_list in suite.items()
        }
        print(json.dumps(serializable, indent=2))
        return 0

    print()
    for name, results in suite.items():
        print(render_benchmark_table(name, results))
        print()
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    """Step-by-step live walkthrough of Generational GC on the SWE coding trace."""
    trace = build_swe_coding_trace()
    pricing = get_pricing_model(args.pricing)
    cfg = GCConfig(pricing_preset=args.pricing)
    store = ColdStore(":memory:")
    engine = GenerationalGCEngine(config=cfg, store=store, pricing=pricing)
    heap = ContextHeap(session_id="demo_swe")

    print("=" * 102)
    print(f"context-gc Live Walkthrough — {trace.name} (pricing={args.pricing})")
    print("=" * 102)

    turns_map = {}
    for step in trace.steps:
        turns_map.setdefault(step.turn_index, []).append(step)

    for turn in sorted(turns_map.keys()):
        heap.current_turn = turn
        for step in turns_map[turn]:
            heap.allocate(
                role=step.role,
                content=step.content,
                turn_index=step.turn_index,
                pinned=step.pinned,
                tool_name=step.tool_name,
                tool_call_id=step.tool_call_id,
                tool_calls=step.tool_calls,
                exit_code=step.exit_code,
            )
        if turn == 0:
            continue

        events = engine.collect(heap)
        if events or turn in (3, 8, 12, 17, 22):
            print(f"\n>>> Turn {turn}")
            for evt in events:
                print(render_gc_event(evt))
            print(render_heap_bar(heap))

    print("\n" + "=" * 102)
    print("Final Generational Heap Layout:")
    print("=" * 102)
    print(render_heap_table(heap))

    # Demonstrate reversible Page-Fault Recall from ColdStore
    stored = store.list_session("demo_swe")
    if stored:
        sample = stored[0]
        print("\n" + "=" * 102)
        print(f"Page-Fault Recall Demo: context_recall('{sample.ref_id}')")
        recalled = engine.handle_recall(heap, sample.ref_id, max_chars=220)
        print(f"Recovered {sample.token_count} tok ({sample.tool_name} / {sample.resource_key}):")
        print(f"  {recalled}")
        print("=" * 102)

    store.close()
    return 0


def cmd_proxy(args: argparse.Namespace) -> int:
    cfg = GCConfig(
        pricing_preset=args.pricing,
        max_context_tokens=args.max_tokens,
    )
    manager = ProxySessionManager(
        config=cfg,
        db_path=args.db,
        upstream_openai=args.upstream_openai,
        upstream_anthropic=args.upstream_anthropic,
        dry_run=args.dry_run,
    )
    server = ContextGCProxyServer(host=args.host, port=args.port, manager=manager)
    print(f"context-gc proxy listening on http://{server.host}:{server.port}")
    print(f"  OpenAI endpoint:    POST http://{server.host}:{server.port}/v1/chat/completions")
    print(f"  Anthropic endpoint: POST http://{server.host}:{server.port}/v1/messages")
    print(f"  Heap inspector:     GET  http://{server.host}:{server.port}/_gc/stats")
    print(f"  Cold store DB:      {args.db}")
    print(f"  Pricing model:      {args.pricing} | dry_run={args.dry_run}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down context-gc proxy.")
        server.close()
    return 0


def cmd_inspect(args: argparse.Namespace) -> int:
    store = ColdStore(args.db)
    records = store.list_session(args.session)
    stats = store.stats(args.session)
    print(f"Cold Store: {args.db}")
    print(
        f"Objects: {stats['stored_objects']} | Stored Tokens: {stats['stored_tokens']:,} | "
        f"Page Faults: {stats['total_page_faults']}"
    )
    print("-" * 100)
    for r in records:
        print(
            f"{r.ref_id:<22} turn={r.turn_index:<3} tok={r.token_count:<5} "
            f"recalls={r.recall_count:<2} {r.tool_name or r.role:<14} {r.reason}"
        )
    store.close()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="context-gc",
        description="Generational Garbage Collection for LLM Context Windows.",
    )
    sub = parser.add_subparsers(dest="command")

    p_bench = sub.add_parser("benchmark", help="Run head-to-head GC policy benchmarks")
    p_bench.add_argument(
        "--pricing",
        default="anthropic_sonnet",
        choices=sorted(PRICING_PRESETS.keys()),
        help="KV-cache pricing preset to simulate",
    )
    p_bench.add_argument(
        "--workload",
        default=None,
        choices=[w.name for w in get_all_workloads()],
        help="Run a specific workload (default: all)",
    )
    p_bench.add_argument("--json", action="store_true", help="Output raw JSON metrics")
    p_bench.set_defaults(func=cmd_benchmark)

    p_demo = sub.add_parser("demo", help="Live step-by-step generational heap visualization")
    p_demo.add_argument(
        "--pricing",
        default="anthropic_sonnet",
        choices=sorted(PRICING_PRESETS.keys()),
    )
    p_demo.set_defaults(func=cmd_demo)

    p_proxy = sub.add_parser("proxy", help="Start drop-in OpenAI/Anthropic HTTP reverse proxy")
    p_proxy.add_argument("--host", default="127.0.0.1")
    p_proxy.add_argument("--port", type=int, default=8787)
    p_proxy.add_argument("--db", default=".context_gc/cold_store.db")
    p_proxy.add_argument(
        "--pricing",
        default="anthropic_sonnet",
        choices=sorted(PRICING_PRESETS.keys()),
    )
    p_proxy.add_argument("--max-tokens", type=int, default=64_000)
    p_proxy.add_argument("--upstream-openai", default="https://api.openai.com")
    p_proxy.add_argument("--upstream-anthropic", default="https://api.anthropic.com")
    p_proxy.add_argument(
        "--dry-run",
        action="store_true",
        help="Return simulated responses locally without forwarding to external LLM APIs",
    )
    p_proxy.set_defaults(func=cmd_proxy)

    p_inspect = sub.add_parser("inspect", help="Inspect offloaded objects in a Cold Store SQLite DB")
    p_inspect.add_argument("db", help="Path to SQLite cold store DB")
    p_inspect.add_argument("--session", default=None, help="Filter by session ID")
    p_inspect.set_defaults(func=cmd_inspect)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not hasattr(args, "func"):
        parser.print_help()
        return 0
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())

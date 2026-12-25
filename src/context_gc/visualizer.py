"""Terminal Heap Visualizer (Rich when installed, clean ANSI fallback in pure stdlib)."""

from __future__ import annotations

import os
import sys
from typing import List

from .benchmarks.runner import BenchmarkResult
from .heap import ContextHeap
from .types import GCEvent, GCPhase, Generation, LivenessState

# ANSI color codes (disabled cleanly if NO_COLOR is set)
_USE_COLOR = sys.stdout.isatty() and not os.environ.get("NO_COLOR")


def _c(text: str, code: str) -> str:
    if not _USE_COLOR:
        return text
    return f"\033[{code}m{text}\033[0m"


def _bold(t: str) -> str:
    return _c(t, "1")


def _cyan(t: str) -> str:
    return _c(t, "36")


def _blue(t: str) -> str:
    return _c(t, "34")


def _green(t: str) -> str:
    return _c(t, "32")


def _yellow(t: str) -> str:
    return _c(t, "33")


def _magenta(t: str) -> str:
    return _c(t, "35")


def _red(t: str) -> str:
    return _c(t, "31")


def _dim(t: str) -> str:
    return _c(t, "2")


def render_heap_bar(heap: ContextHeap, width: int = 60) -> str:
    """Render a proportional 3-generation memory bar showing the watermark boundary."""
    s = heap.stats()
    total = max(1, s.total_tokens)

    g0_w = max(1 if s.gen0_tokens > 0 else 0, round(width * s.gen0_tokens / total))
    g1_live = max(0, s.gen1_tokens - s.gen1_dead_tokens)
    g1_live_w = round(width * g1_live / total)
    g1_dead_w = round(width * s.gen1_dead_tokens / total)
    g2_w = max(0, width - g0_w - g1_live_w - g1_dead_w)

    bar = (
        _cyan("█" * g0_w)
        + _blue("█" * g1_live_w)
        + _yellow("▒" * g1_dead_w)
        + _bold("|")
        + _green("▓" * g2_w)
    )
    legend = (
        f"  {_cyan('█ Gen0 Pinned')}: {s.gen0_tokens:,} tok ({s.gen0_objects} obj)  "
        f"{_blue('█ Gen1 Old')}: {s.gen1_tokens:,} tok ({s.gen1_objects} obj, dead={s.gen1_dead_tokens:,})  "
        f"{_green('▓ Gen2 Young')}: {s.gen2_tokens:,} tok ({s.gen2_objects} obj)  "
        f"{_magenta('Tombstones')}: {s.tombstone_count}"
    )
    header = (
        f"{_bold('HEAP')} [turn={heap.current_turn} | total={s.total_tokens:,} tok | "
        f"watermark=idx:{s.old_watermark} | prefix_hash={heap.prefix_hash()[:8]}]"
    )
    return f"{header}\n  [{bar}]\n{legend}"


def render_heap_table(heap: ContextHeap) -> str:
    """Render detailed per-object generational heap table."""
    lines = [
        _bold(
            f"{'ID':<9} {'Turn':>4} {'Gen':<11} {'State':<11} {'Tok':>6} "
            f"{'Ref':>3} {'Role/Tool':<18} {'Resource / Preview'}"
        ),
        "-" * 102,
    ]
    for idx, obj in enumerate(heap.objects):
        if idx == heap.old_watermark and idx > heap.gen0_end:
            lines.append(_dim(f"{'--- old_watermark (KV-cache stable boundary above | Young Gen below) ---':^102}"))

        gen_label = {
            Generation.GEN0_PINNED: _cyan("GEN0_PIN   "),
            Generation.GEN1_OLD: _blue("GEN1_OLD   "),
            Generation.GEN2_YOUNG: _green("GEN2_YOUNG "),
        }[obj.generation]

        state_str = f"{obj.liveness.value:<11}"
        if obj.liveness == LivenessState.ROOT:
            state_label = _cyan(state_str)
        elif obj.liveness == LivenessState.LIVE:
            state_label = _green(state_str)
        elif obj.liveness in (LivenessState.DEAD, LivenessState.STALE_READ):
            state_label = _red(state_str)
        elif obj.liveness == LivenessState.EVICTABLE:
            state_label = _yellow(state_str)
        else:
            state_label = _magenta(state_str)

        role_tool = f"{obj.role}:{obj.tool_name}" if obj.tool_name else obj.role
        role_tool = role_tool[:18]
        detail = obj.resource_key or obj.content.replace("\n", " ")[:40]
        if obj.is_tombstone and obj.cold_ref_id:
            detail = f"{obj.cold_ref_id} ({obj.liveness_reason})"

        lines.append(
            f"{obj.obj_id:<9} {obj.turn_index:>4} {gen_label} {state_label} "
            f"{obj.token_count:>6} {obj.ref_count:>3} {role_tool:<18} {detail[:42]}"
        )
    return "\n".join(lines)


def render_gc_event(evt: GCEvent) -> str:
    """Format a single GC event for live step-by-step logs."""
    badge_map = {
        GCPhase.MINOR: _green("[MINOR GC]"),
        GCPhase.PROMOTE: _blue("[PROMOTE ]"),
        GCPhase.MAJOR: _yellow("[MAJOR GC]"),
        GCPhase.EMERGENCY: _red("[EMERG GC]"),
        GCPhase.NONE: _dim("[NO-OP   ]"),
    }
    badge = badge_map[evt.phase]
    cache_tag = _red("PREFIX_INVALIDATED") if evt.prefix_invalidated else _cyan("KV_PREFIX_PRESERVED")
    return (
        f"  {badge} turn={evt.turn_index:<2} "
        f"evicted={evt.objects_evicted:<2} promoted={evt.objects_promoted:<2} "
        f"reclaimed={evt.tokens_reclaimed:>5} tok "
        f"({evt.tokens_before:,} -> {evt.tokens_after:,}) | {cache_tag} | {evt.reason}"
    )


def render_benchmark_table(workload_name: str, results: List[BenchmarkResult]) -> str:
    """Render a clean comparative benchmark table for a workload."""
    preset = results[0].pricing_preset if results else "unknown"
    turns = results[0].turns if results else 0
    title = _bold(f"Workload: {workload_name} ({turns} billed turns | pricing={preset})")
    sep = "=" * 118
    subsep = "-" * 118
    header = (
        f"{'Policy':<16} {'Total Tok':>10} {'Peak Tok':>9} {'Cache Hit':>10} "
        f"{'Input Cost':>11} {'vs NoGC':>9} {'Avg TTFT':>9} "
        f"{'Min/Maj':>8} {'Active Ret':>11} {'Lossless':>9}"
    )

    lines = [sep, title, subsep, _bold(header), subsep]
    for r in results:
        delta_str = f"{r.cost_vs_nogc_pct:+.1f}%" if r.policy != "no_gc" else "baseline"
        gc_str = f"{r.minor_gc_count}/{r.major_gc_count}"
        row = (
            f"{r.policy:<16} {r.total_input_tokens:>10,} {r.peak_context_tokens:>9,} "
            f"{r.cache_hit_ratio * 100:>9.1f}% ${r.total_input_cost_usd:>9.4f} "
            f"{delta_str:>9} {r.avg_ttft_ms:>7.0f}ms {gc_str:>8} "
            f"{r.active_retention_pct:>10.1f}% {r.lossless_recall_pct:>8.1f}%"
        )
        if r.policy == "generational_gc":
            lines.append(_green(_bold(row)))
        elif r.policy == "no_gc":
            lines.append(_dim(row))
        else:
            lines.append(row)
    lines.append(sep)
    return "\n".join(lines)

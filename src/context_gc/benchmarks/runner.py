"""Head-to-head benchmark runner comparing context management & GC policies."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from ..cost_model import PrefixCacheSimulator, get_pricing_model
from ..engine import (
    AggressiveGCCollector,
    BaseCollector,
    GenerationalGCEngine,
    NaiveSummarizationCollector,
    NoGCCollector,
    SlidingWindowCollector,
)
from ..heap import ContextHeap
from ..store import ColdStore
from ..types import GCConfig, GCPhase
from .traces import WorkloadTrace, get_all_workloads


@dataclass
class BenchmarkResult:
    """Aggregated telemetry and retention scores for one (workload, policy) run."""

    workload: str
    policy: str
    pricing_preset: str
    turns: int
    total_input_tokens: int
    peak_context_tokens: int
    final_context_tokens: int
    cache_hit_ratio: float
    total_input_cost_usd: float
    avg_ttft_ms: float
    minor_gc_count: int
    major_gc_count: int
    prefix_invalidations: int
    tokens_reclaimed: int
    active_retention_pct: float
    lossless_recall_pct: float
    cost_vs_nogc_pct: float = 0.0
    tokens_vs_nogc_pct: float = 0.0


def _evaluate_retention(
    trace: WorkloadTrace,
    heap: ContextHeap,
    store: Optional[ColdStore],
) -> Tuple[float, float]:
    """Compute (active_retention_pct, lossless_recall_pct) against ground-truth probes."""
    active_blob = "\n".join(obj.content for obj in heap.objects)
    cold_blob = ""
    if store is not None:
        cold_blob = "\n".join(r.content for r in store.list_session(heap.session_id))

    active_probes = [p for p in trace.probes if p.must_be_active]
    active_hits = sum(1 for p in active_probes if p.needle in active_blob)
    active_pct = (100.0 * active_hits / len(active_probes)) if active_probes else 100.0

    lossless_hits = sum(
        1
        for p in trace.probes
        if (p.needle in active_blob) or (p.needle in cold_blob)
    )
    lossless_pct = (100.0 * lossless_hits / len(trace.probes)) if trace.probes else 100.0
    return (active_pct, lossless_pct)


def _run_single_policy(
    trace: WorkloadTrace,
    policy_name: str,
    collector: BaseCollector,
    store: Optional[ColdStore],
    pricing_preset: str,
) -> BenchmarkResult:
    pricing = get_pricing_model(pricing_preset)
    heap = ContextHeap(session_id=f"bench_{trace.name}_{policy_name}")
    sim = PrefixCacheSimulator(pricing)

    # Group steps by turn_index so each turn represents a realistic LLM call boundary
    turns_map: Dict[int, List] = {}
    for step in trace.steps:
        turns_map.setdefault(step.turn_index, []).append(step)

    sorted_turns = sorted(turns_map.keys())
    peak_tokens = 0
    minor_cnt = 0
    major_cnt = 0
    invalidations = 0
    total_reclaimed = 0

    for turn in sorted_turns:
        heap.current_turn = turn
        for step in turns_map[turn]:
            obj = heap.allocate(
                role=step.role,
                content=step.content,
                turn_index=step.turn_index,
                pinned=step.pinned,
                tool_name=step.tool_name,
                tool_call_id=step.tool_call_id,
                tool_calls=step.tool_calls,
                exit_code=step.exit_code,
            )
            if step.resource_key:
                obj.resource_key = step.resource_key

        # Skip billing turn 0 (system prompt alone before user prompt arrives)
        if turn == 0:
            continue

        events = collector.collect(heap)
        for evt in events:
            if evt.phase == GCPhase.MINOR:
                minor_cnt += 1
            elif evt.phase in (GCPhase.MAJOR, GCPhase.EMERGENCY):
                major_cnt += 1
            if evt.prefix_invalidated:
                invalidations += 1
            total_reclaimed += evt.tokens_reclaimed

        cur_tokens = heap.stats().total_tokens
        if cur_tokens > peak_tokens:
            peak_tokens = cur_tokens

        sim.record_turn(turn_index=turn, objects=heap.objects, output_tokens=220)

    active_pct, lossless_pct = _evaluate_retention(trace, heap, store)
    final_tokens = heap.stats().total_tokens

    return BenchmarkResult(
        workload=trace.name,
        policy=policy_name,
        pricing_preset=pricing_preset,
        turns=len([t for t in sorted_turns if t > 0]),
        total_input_tokens=sim.total_input_tokens,
        peak_context_tokens=peak_tokens,
        final_context_tokens=final_tokens,
        cache_hit_ratio=sim.average_cache_hit_ratio,
        total_input_cost_usd=sim.total_input_cost_usd,
        avg_ttft_ms=sim.average_ttft_ms,
        minor_gc_count=minor_cnt,
        major_gc_count=major_cnt,
        prefix_invalidations=invalidations,
        tokens_reclaimed=total_reclaimed,
        active_retention_pct=active_pct,
        lossless_recall_pct=lossless_pct,
    )


def run_workload_comparison(
    trace: WorkloadTrace,
    pricing_preset: str = "anthropic_sonnet",
    config: Optional[GCConfig] = None,
) -> List[BenchmarkResult]:
    """Run all 5 policies on a single WorkloadTrace and compute relative deltas."""
    cfg = config or GCConfig(pricing_preset=pricing_preset)
    pricing = get_pricing_model(pricing_preset)

    agg_store = ColdStore(":memory:")
    gen_store = ColdStore(":memory:")

    policies: List[Tuple[str, BaseCollector, Optional[ColdStore]]] = [
        ("no_gc", NoGCCollector(), None),
        ("sliding_window", SlidingWindowCollector(max_tokens=8_500), None),
        ("naive_summary", NaiveSummarizationCollector(trigger_tokens=10_000, keep_recent=4), None),
        ("aggressive_gc", AggressiveGCCollector(cfg, agg_store), agg_store),
        ("generational_gc", GenerationalGCEngine(cfg, gen_store, pricing), gen_store),
    ]

    results: List[BenchmarkResult] = []
    for name, collector, store in policies:
        res = _run_single_policy(trace, name, collector, store, pricing_preset)
        results.append(res)

    agg_store.close()
    gen_store.close()

    # Compute cost & token deltas relative to no_gc baseline
    baseline = results[0]
    for r in results:
        if baseline.total_input_cost_usd > 0:
            r.cost_vs_nogc_pct = (
                (r.total_input_cost_usd - baseline.total_input_cost_usd)
                / baseline.total_input_cost_usd
                * 100.0
            )
        if baseline.total_input_tokens > 0:
            r.tokens_vs_nogc_pct = (
                (r.total_input_tokens - baseline.total_input_tokens)
                / baseline.total_input_tokens
                * 100.0
            )

    return results


def run_benchmark_suite(
    pricing_preset: str = "anthropic_sonnet",
    workload_names: Optional[List[str]] = None,
) -> Dict[str, List[BenchmarkResult]]:
    """Run the full benchmark suite across all (or selected) workloads."""
    workloads = get_all_workloads()
    if workload_names:
        wanted = set(workload_names)
        workloads = [w for w in workloads if w.name in wanted]

    suite_results: Dict[str, List[BenchmarkResult]] = {}
    for w in workloads:
        suite_results[w.name] = run_workload_comparison(w, pricing_preset=pricing_preset)
    return suite_results

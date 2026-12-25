"""KV-cache-aware pricing model, prefix-cache simulator, and Major GC ROI math."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from .types import HeapObject, TurnCostBreakdown


@dataclass(frozen=True)
class PricingModel:
    """Provider-specific token pricing and KV-cache economics."""

    name: str
    base_input_per_m: float       # $/1M uncached input tokens
    cache_write_per_m: float      # $/1M tokens written to prompt cache (e.g. 1.25x Anthropic, 1.0x OpenAI)
    cached_read_per_m: float      # $/1M tokens read from prompt cache (e.g. 0.10x Anthropic, 0.25-0.50x OpenAI)
    output_per_m: float           # $/1M output tokens
    min_cacheable_tokens: int = 1024
    # Latency model (milliseconds)
    base_ttft_ms: float = 180.0
    uncached_ms_per_1k: float = 42.0   # Prefill compute cost
    cached_ms_per_1k: float = 4.5      # KV-cache memory fetch cost

    @property
    def cache_miss_penalty_per_m(self) -> float:
        """Extra $/1M paid when a surviving token loses its cached prefix status."""
        return max(0.0, self.cache_write_per_m - self.cached_read_per_m)


PRICING_PRESETS: Dict[str, PricingModel] = {
    "anthropic_sonnet": PricingModel(
        name="anthropic_sonnet",
        base_input_per_m=3.00,
        cache_write_per_m=3.75,
        cached_read_per_m=0.30,
        output_per_m=15.00,
        min_cacheable_tokens=1024,
        base_ttft_ms=220.0,
        uncached_ms_per_1k=45.0,
        cached_ms_per_1k=4.0,
    ),
    "anthropic_opus": PricingModel(
        name="anthropic_opus",
        base_input_per_m=15.00,
        cache_write_per_m=18.75,
        cached_read_per_m=1.50,
        output_per_m=75.00,
        min_cacheable_tokens=1024,
        base_ttft_ms=320.0,
        uncached_ms_per_1k=65.0,
        cached_ms_per_1k=6.0,
    ),
    "openai_gpt4o": PricingModel(
        name="openai_gpt4o",
        base_input_per_m=2.50,
        cache_write_per_m=2.50,
        cached_read_per_m=1.25,
        output_per_m=10.00,
        min_cacheable_tokens=1024,
        base_ttft_ms=200.0,
        uncached_ms_per_1k=38.0,
        cached_ms_per_1k=5.0,
    ),
    "openai_reasoning": PricingModel(
        name="openai_reasoning",
        base_input_per_m=2.00,
        cache_write_per_m=2.00,
        cached_read_per_m=0.50,
        output_per_m=8.00,
        min_cacheable_tokens=1024,
        base_ttft_ms=250.0,
        uncached_ms_per_1k=40.0,
        cached_ms_per_1k=4.5,
    ),
    "vllm_local": PricingModel(
        name="vllm_local",
        base_input_per_m=0.50,
        cache_write_per_m=0.50,
        cached_read_per_m=0.05,
        output_per_m=1.50,
        min_cacheable_tokens=256,
        base_ttft_ms=45.0,
        uncached_ms_per_1k=32.0,
        cached_ms_per_1k=2.5,
    ),
}


def get_pricing_model(name: str) -> PricingModel:
    if name not in PRICING_PRESETS:
        valid = ", ".join(sorted(PRICING_PRESETS.keys()))
        raise ValueError(f"Unknown pricing preset '{name}'. Valid presets: {valid}")
    return PRICING_PRESETS[name]


@dataclass
class MajorGCROIDecision:
    """Cost-benefit analysis for compacting Old Gen vs. preserving KV-cache prefix."""

    should_compact: bool
    reclaimable_tokens: int
    affected_surviving_tokens: int
    one_time_invalidation_cost_usd: float
    expected_future_savings_usd: float
    net_roi_usd: float
    reason: str


def evaluate_major_gc_roi(
    pricing: PricingModel,
    reclaimable_tokens: int,
    affected_surviving_tokens: int,
    expected_remaining_turns: int,
    roi_margin: float = 1.15,
    min_reclaim_tokens: int = 800,
    hard_pressure: bool = False,
) -> MajorGCROIDecision:
    """Decide whether Old Gen compaction pays for its KV-cache invalidation penalty.

    Deleting tokens at index i invalidates the cached prefix for every surviving
    token at index >= i. That triggers a one-time cache-write penalty on the next
    turn, which must be repaid by reduced cached-read costs over future turns.
    """
    invalidation_cost = (
        affected_surviving_tokens / 1_000_000.0
    ) * pricing.cache_miss_penalty_per_m
    future_savings = (
        (reclaimable_tokens / 1_000_000.0)
        * pricing.cached_read_per_m
        * max(1, expected_remaining_turns)
    )
    net_roi = future_savings - invalidation_cost

    if hard_pressure:
        return MajorGCROIDecision(
            should_compact=True,
            reclaimable_tokens=reclaimable_tokens,
            affected_surviving_tokens=affected_surviving_tokens,
            one_time_invalidation_cost_usd=invalidation_cost,
            expected_future_savings_usd=future_savings,
            net_roi_usd=net_roi,
            reason="hard_context_pressure",
        )

    if reclaimable_tokens < min_reclaim_tokens:
        return MajorGCROIDecision(
            should_compact=False,
            reclaimable_tokens=reclaimable_tokens,
            affected_surviving_tokens=affected_surviving_tokens,
            one_time_invalidation_cost_usd=invalidation_cost,
            expected_future_savings_usd=future_savings,
            net_roi_usd=net_roi,
            reason=f"below_min_reclaim ({reclaimable_tokens} < {min_reclaim_tokens})",
        )

    # If cache miss penalty is zero or savings beat penalty by roi_margin, compact.
    if future_savings > invalidation_cost * roi_margin:
        return MajorGCROIDecision(
            should_compact=True,
            reclaimable_tokens=reclaimable_tokens,
            affected_surviving_tokens=affected_surviving_tokens,
            one_time_invalidation_cost_usd=invalidation_cost,
            expected_future_savings_usd=future_savings,
            net_roi_usd=net_roi,
            reason=(
                f"positive_roi (save ${future_savings:.5f} > "
                f"invalidate ${invalidation_cost:.5f} * {roi_margin:.2f})"
            ),
        )

    return MajorGCROIDecision(
        should_compact=False,
        reclaimable_tokens=reclaimable_tokens,
        affected_surviving_tokens=affected_surviving_tokens,
        one_time_invalidation_cost_usd=invalidation_cost,
        expected_future_savings_usd=future_savings,
        net_roi_usd=net_roi,
        reason=(
            f"deferred_to_protect_kv_cache (save ${future_savings:.5f} <= "
            f"invalidate ${invalidation_cost:.5f} * {roi_margin:.2f})"
        ),
    )


def fingerprint_object(obj: HeapObject) -> str:
    """Stable byte-level hash of a serialized message for prefix-match checking."""
    h = hashlib.sha256()
    h.update(obj.role.encode("utf-8"))
    h.update(b"\x00")
    h.update(obj.content.encode("utf-8"))
    if obj.tool_call_id:
        h.update(b"\x01" + obj.tool_call_id.encode("utf-8"))
    if obj.tool_calls:
        h.update(b"\x02" + repr(obj.tool_calls).encode("utf-8"))
    return h.hexdigest()[:16]


class PrefixCacheSimulator:
    """Simulates provider KV-cache / RadixAttention prefix matching across turns.

    Keeps an LRU set of recent message-fingerprint sequences so we compute exact
    longest-common-prefix (LCP) hits and exact cache-write / cache-read costs.
    """

    def __init__(self, pricing: PricingModel, max_cached_prefixes: int = 8) -> None:
        self.pricing = pricing
        self.max_cached_prefixes = max_cached_prefixes
        # Each entry is a list of (fingerprint, token_count) representing a sent turn
        self._warm_sequences: List[List[Tuple[str, int]]] = []
        self.turn_history: List[TurnCostBreakdown] = []

    def reset(self) -> None:
        self._warm_sequences.clear()
        self.turn_history.clear()

    def longest_cached_prefix_tokens(
        self, sequence: List[Tuple[str, int]]
    ) -> int:
        """Return the maximum prefix token count matching any warm KV-cache entry."""
        best = 0
        for cached in self._warm_sequences:
            matched = 0
            limit = min(len(cached), len(sequence))
            for idx in range(limit):
                if cached[idx][0] == sequence[idx][0]:
                    matched += sequence[idx][1]
                else:
                    break
            if matched > best:
                best = matched
        return best

    def record_turn(
        self,
        turn_index: int,
        objects: List[HeapObject],
        output_tokens: int = 250,
    ) -> TurnCostBreakdown:
        """Bill a single LLM forward pass given the exact ordered heap objects."""
        sequence = [(fingerprint_object(obj), obj.token_count) for obj in objects]
        total_input = sum(tok for _, tok in sequence)
        matched_tokens = self.longest_cached_prefix_tokens(sequence)

        if matched_tokens >= self.pricing.min_cacheable_tokens:
            cached_read = matched_tokens
            cache_write = total_input - cached_read
            uncached_input = 0
        else:
            cached_read = 0
            if total_input >= self.pricing.min_cacheable_tokens:
                cache_write = total_input
                uncached_input = 0
            else:
                cache_write = 0
                uncached_input = total_input

        input_cost = (
            (cached_read / 1_000_000.0) * self.pricing.cached_read_per_m
            + (cache_write / 1_000_000.0) * self.pricing.cache_write_per_m
            + (uncached_input / 1_000_000.0) * self.pricing.base_input_per_m
        )
        output_cost = (output_tokens / 1_000_000.0) * self.pricing.output_per_m
        hit_ratio = (cached_read / total_input) if total_input > 0 else 0.0

        uncached_total = cache_write + uncached_input
        ttft_ms = (
            self.pricing.base_ttft_ms
            + (cached_read / 1000.0) * self.pricing.cached_ms_per_1k
            + (uncached_total / 1000.0) * self.pricing.uncached_ms_per_1k
        )

        # Store this prefix in the warm KV-cache pool (LRU eviction)
        if total_input >= self.pricing.min_cacheable_tokens:
            self._warm_sequences.append(sequence)
            if len(self._warm_sequences) > self.max_cached_prefixes:
                self._warm_sequences.pop(0)

        breakdown = TurnCostBreakdown(
            turn_index=turn_index,
            total_input_tokens=total_input,
            cached_read_tokens=cached_read,
            cache_write_tokens=cache_write,
            uncached_input_tokens=uncached_input,
            output_tokens=output_tokens,
            cache_hit_ratio=hit_ratio,
            input_cost_usd=input_cost,
            output_cost_usd=output_cost,
            total_cost_usd=input_cost + output_cost,
            estimated_ttft_ms=ttft_ms,
        )
        self.turn_history.append(breakdown)
        return breakdown

    @property
    def total_input_tokens(self) -> int:
        return sum(t.total_input_tokens for t in self.turn_history)

    @property
    def total_cached_tokens(self) -> int:
        return sum(t.cached_read_tokens for t in self.turn_history)

    @property
    def total_cost_usd(self) -> float:
        return sum(t.total_cost_usd for t in self.turn_history)

    @property
    def total_input_cost_usd(self) -> float:
        return sum(t.input_cost_usd for t in self.turn_history)

    @property
    def average_cache_hit_ratio(self) -> float:
        total_in = self.total_input_tokens
        return (self.total_cached_tokens / total_in) if total_in > 0 else 0.0

    @property
    def average_ttft_ms(self) -> float:
        if not self.turn_history:
            return 0.0
        return sum(t.estimated_ttft_ms for t in self.turn_history) / len(self.turn_history)

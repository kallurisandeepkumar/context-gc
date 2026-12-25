"""Generational Garbage Collection Engine and pluggable baseline collectors."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List, Optional, Tuple

from .cost_model import MajorGCROIDecision, PricingModel, evaluate_major_gc_roi, get_pricing_model
from .heap import ContextHeap
from .liveness import LivenessAnalyzer
from .store import ColdStore
from .types import GCConfig, GCEvent, GCPhase, HeapObject, LivenessState

_RECLAIMABLE_STATES = {
    LivenessState.DEAD,
    LivenessState.STALE_READ,
    LivenessState.EVICTABLE,
}


def format_tombstone(obj: HeapObject, ref_id: str, include_recall_hint: bool = True) -> str:
    """Create a compact, LLM-friendly tombstone preserving provenance & recall handle."""
    label = obj.tool_name or obj.role
    if obj.resource_key:
        label = f"{label}({obj.resource_key})"
    hint = f"; call context_recall('{ref_id}') if needed" if include_recall_hint else ""
    return (
        f"[GC: offloaded {label} | {obj.liveness_reason} | "
        f"{obj.token_count} tok -> {ref_id}{hint}]"
    )


class BaseCollector(ABC):
    """Interface for pluggable context management / GC policies."""

    name: str = "base"

    @abstractmethod
    def collect(self, heap: ContextHeap) -> List[GCEvent]:
        """Run one collection cycle on the heap and return emitted GC events."""


class NoGCCollector(BaseCollector):
    """Baseline: never evicts anything (full unbounded context)."""

    name = "no_gc"

    def collect(self, heap: ContextHeap) -> List[GCEvent]:
        return []


class SlidingWindowCollector(BaseCollector):
    """Baseline: drops oldest non-Gen0 messages whenever tokens exceed a budget.

    Demonstrates the classic KV-cache trap: shifting out index 1 busts the
    prompt cache for the entire remaining conversation on almost every turn.
    """

    name = "sliding_window"

    def __init__(self, max_tokens: int = 8_000) -> None:
        self.max_tokens = max_tokens

    def collect(self, heap: ContextHeap) -> List[GCEvent]:
        stats = heap.stats()
        if stats.total_tokens <= self.max_tokens:
            return []

        before = stats.total_tokens
        to_remove: List[int] = []
        running = before
        # Keep Gen0 and at least the 2 most recent messages
        limit = max(heap.gen0_end, len(heap.objects) - 2)
        for idx in range(heap.gen0_end, limit):
            if running <= self.max_tokens:
                break
            to_remove.append(idx)
            running -= heap.objects[idx].token_count

        if not to_remove:
            return []

        reclaimed = heap.remove_indices(to_remove)
        after = heap.stats().total_tokens
        return [
            GCEvent(
                turn_index=heap.current_turn,
                phase=GCPhase.MAJOR,
                objects_evicted=len(to_remove),
                tokens_before=before,
                tokens_after=after,
                tokens_reclaimed=reclaimed,
                prefix_invalidated=True,
                reason=f"sliding_window_drop(budget={self.max_tokens})",
            )
        ]


class NaiveSummarizationCollector(BaseCollector):
    """Baseline: collapses history into a single lossy summary when over budget.

    Destroys exact symbols/line numbers and invalidates 100% of post-Gen0 KV cache.
    """

    name = "naive_summary"

    def __init__(self, trigger_tokens: int = 10_000, keep_recent: int = 4) -> None:
        self.trigger_tokens = trigger_tokens
        self.keep_recent = keep_recent

    def collect(self, heap: ContextHeap) -> List[GCEvent]:
        stats = heap.stats()
        if stats.total_tokens <= self.trigger_tokens:
            return []
        end_idx = len(heap.objects) - self.keep_recent
        if end_idx <= heap.gen0_end + 1:
            return []

        before = stats.total_tokens
        slice_objs = heap.objects[heap.gen0_end:end_idx]

        # Build a coarse extractive summary (loses exact code lines / values)
        bullets: List[str] = []
        for obj in slice_objs:
            snippet = obj.content.replace("\n", " ").strip()[:80]
            bullets.append(f"- [{obj.role}] {snippet}")
        summary_text = (
            "[Conversation Summary — compacted earlier turns]\n"
            + "\n".join(bullets[:12])
        )

        # Replace first compacted object with summary and delete the rest
        first_idx = heap.gen0_end
        target = heap.objects[first_idx]
        target.role = "assistant"
        target.content = summary_text
        target.tool_name = None
        target.tool_call_id = None
        target.tool_calls = []
        target.token_count = heap.token_counter.count_message(target.to_openai_message())
        target.liveness = LivenessState.LIVE
        target.liveness_reason = "naive_summary_blob"

        remove_range = list(range(first_idx + 1, end_idx))
        heap.remove_indices(remove_range)
        after = heap.stats().total_tokens

        return [
            GCEvent(
                turn_index=heap.current_turn,
                phase=GCPhase.MAJOR,
                objects_evicted=len(remove_range),
                tokens_before=before,
                tokens_after=after,
                tokens_reclaimed=max(0, before - after),
                prefix_invalidated=True,
                reason="naive_full_summarization",
            )
        ]


class AggressiveGCCollector(BaseCollector):
    """Foil baseline: uses the same liveness rules, but evicts dead objects EVERY turn.

    Ignores generational boundaries and KV-cache invalidation penalties — proving
    experimentally why cache-aware Generational GC outperforms naive deletion.
    """

    name = "aggressive_gc"

    def __init__(self, config: GCConfig, store: ColdStore) -> None:
        self.config = config
        self.store = store
        self.analyzer = LivenessAnalyzer(config)

    def collect(self, heap: ContextHeap) -> List[GCEvent]:
        self.analyzer.annotate_and_analyze(heap)
        before = heap.stats().total_tokens
        evicted_refs: List[str] = []
        reclaimed = 0
        invalidated_old = False

        for idx in range(heap.gen0_end, len(heap.objects)):
            obj = heap.objects[idx]
            if obj.liveness in _RECLAIMABLE_STATES and not obj.is_tombstone:
                ref_id = self.store.offload(heap.session_id, obj, obj.liveness_reason)
                tombstone = format_tombstone(obj, ref_id, self.config.enable_recall_tool)
                reclaimed += heap.replace_with_tombstone(idx, tombstone, ref_id)
                evicted_refs.append(ref_id)
                if idx < len(heap.objects) - 2:
                    invalidated_old = True

        if not evicted_refs:
            return []

        after = heap.stats().total_tokens
        return [
            GCEvent(
                turn_index=heap.current_turn,
                phase=GCPhase.MAJOR,
                objects_evicted=len(evicted_refs),
                tokens_before=before,
                tokens_after=after,
                tokens_reclaimed=reclaimed,
                prefix_invalidated=invalidated_old,
                reason="aggressive_immediate_sweep",
                evicted_refs=evicted_refs,
            )
        ]


class GenerationalGCEngine(BaseCollector):
    """KV-Cache-Aware Generational Garbage Collector for LLM Context Windows.

    Lifecycle per turn:
      1. Mark:    LivenessAnalyzer annotates roots, supersession, failures, refs.
      2. MinorGC: Sweeps dead/stale/ephemeral objects ONLY in Gen 2 (Young Gen)
                  at or after `old_watermark` -> preserves Gen 0 + Gen 1 KV cache.
      3. Promote: Advances `old_watermark` in O(1) over surviving aged objects so
                  they join the stable cached prefix (zero byte mutations).
      4. MajorGC: Evaluates ROI of compacting dead Gen 1 (Old Gen) objects vs.
                  one-time KV-cache invalidation penalty. Runs only when ROI > 0
                  or hard context pressure triggers.
      5. Recall:  Supports reversible page-faults from ColdStore via mem:// refs.
    """

    name = "generational_gc"

    def __init__(
        self,
        config: Optional[GCConfig] = None,
        store: Optional[ColdStore] = None,
        pricing: Optional[PricingModel] = None,
    ) -> None:
        self.config = config or GCConfig()
        self.store = store or ColdStore(":memory:")
        self.pricing = pricing or get_pricing_model(self.config.pricing_preset)
        self.analyzer = LivenessAnalyzer(self.config)
        self.last_minor_gc_turn: int = -999
        self.last_major_gc_turn: int = -999
        self.last_roi_decision: Optional[MajorGCROIDecision] = None
        self.events_history: List[GCEvent] = []

    def collect(self, heap: ContextHeap) -> List[GCEvent]:
        events: List[GCEvent] = []

        # 1. Mark Phase (deterministic, zero-LLM)
        self.analyzer.annotate_and_analyze(heap)

        # 2. Minor GC — Young Gen ONLY [old_watermark .. N)
        minor_evt = self._run_minor_gc(heap)
        if minor_evt is not None:
            events.append(minor_evt)

        # 3. Promotion — advance old_watermark in O(1) over clean aged Young objects
        promo_evt = self._run_promotion(heap, minor_just_ran=(minor_evt is not None))
        if promo_evt is not None:
            events.append(promo_evt)

        # 4. Major GC — ROI-gated Old Gen [gen0_end .. old_watermark) compaction
        major_evt = self._run_major_gc_if_profitable(heap)
        if major_evt is not None:
            events.append(major_evt)

        # 5. Emergency pressure relief if still over hard limit
        emerg_evt = self._run_emergency_gc_if_needed(heap)
        if emerg_evt is not None:
            events.append(emerg_evt)

        self.events_history.extend(events)
        return events

    def _run_minor_gc(self, heap: ContextHeap) -> Optional[GCEvent]:
        """Batched Eden-Fill Minor GC inside Gen 2 (Young Gen) ONLY.

        Just like JVM Eden space, Young Gen stays append-only between Minor GC
        cycles so the entire conversation gets 85-95% KV-cache hits while Eden
        fills. When Eden crosses its pressure budget OR the accumulated Young
        dead tokens beat the tail KV-cache rewrite penalty (or a dead object
        has not been transmitted yet), Minor GC sweeps ALL dead Young objects
        in ONE single batch — avoiding per-turn cascading cache misses!
        """
        start, end = heap.gen2_slice()
        if start >= end:
            return None

        candidates: List[int] = []
        reclaimable_tokens = 0
        for idx in range(start, end):
            obj = heap.objects[idx]
            if obj.is_tombstone or obj.liveness == LivenessState.ROOT:
                continue
            if obj.liveness in _RECLAIMABLE_STATES:
                candidates.append(idx)
                reclaimable_tokens += max(
                    0, obj.token_count - (25 if self.config.keep_tombstones else 0)
                )

        if not candidates:
            return None

        stats = heap.stats()
        first_dead = candidates[0]
        candidate_set = set(candidates)
        # Surviving tokens *after* first_dead in Young Gen lose their cached prefix
        affected_tail_surviving = sum(
            heap.objects[i].token_count
            for i in range(first_dead, end)
            if i not in candidate_set
        )

        # Trigger batched Minor GC when:
        #   (a) Young Gen (Eden) reaches its token budget (classic JVM Eden-full), OR
        #   (b) Hard context pressure, OR
        #   (c) Tail-only ROI is strictly positive AND cooldown elapsed, OR
        #   (d) Zero surviving tokens follow the dead object (free tail sweep).
        hard_limit = int(self.config.max_context_tokens * self.config.hard_pressure_ratio)
        eden_full = stats.gen2_tokens >= self.config.young_gen_max_tokens
        hard_pressure = stats.total_tokens >= hard_limit
        free_tail_sweep = affected_tail_surviving == 0 and reclaimable_tokens >= 200
        turns_since_minor = heap.current_turn - self.last_minor_gc_turn

        if not (eden_full or hard_pressure or free_tail_sweep):
            if turns_since_minor < self.config.minor_gc_cooldown_turns:
                return None

        tail_roi = evaluate_major_gc_roi(
            pricing=self.pricing,
            reclaimable_tokens=reclaimable_tokens,
            affected_surviving_tokens=affected_tail_surviving,
            expected_remaining_turns=self.config.expected_remaining_turns,
            roi_margin=self.config.major_gc_roi_margin,
            min_reclaim_tokens=self.config.minor_gc_min_reclaim_tokens,
            hard_pressure=eden_full or hard_pressure or free_tail_sweep,
        )
        if not tail_roi.should_compact:
            return None

        before = stats.total_tokens
        reclaimed = 0
        evicted_refs: List[str] = []

        for idx in candidates:
            obj = heap.objects[idx]
            ref_id = self.store.offload(heap.session_id, obj, obj.liveness_reason)
            tombstone = format_tombstone(obj, ref_id, self.config.enable_recall_tool)
            reclaimed += heap.replace_with_tombstone(idx, tombstone, ref_id)
            evicted_refs.append(ref_id)

        self.last_minor_gc_turn = heap.current_turn
        after = heap.stats().total_tokens
        trigger_tag = (
            "eden_full_batch"
            if eden_full
            else ("free_tail_sweep" if free_tail_sweep else "positive_tail_roi_batch")
        )
        return GCEvent(
            turn_index=heap.current_turn,
            phase=GCPhase.MINOR,
            objects_evicted=len(evicted_refs),
            tokens_before=before,
            tokens_after=after,
            tokens_reclaimed=reclaimed,
            prefix_invalidated=False,  # Gen 0 + Gen 1 prefix untouched!
            estimated_roi_usd=tail_roi.net_roi_usd,
            reason=f"young_gen_{trigger_tag}({len(evicted_refs)}_objs)",
            evicted_refs=evicted_refs,
        )

    def _run_promotion(self, heap: ContextHeap, minor_just_ran: bool = False) -> Optional[GCEvent]:
        """Advance old_watermark in O(1) over clean surviving Young objects.

        When Minor GC just swept Eden, immediately tenure the cleaned prefix
        up to the protected recent tail so those newly compacted bytes freeze
        into the Gen 1 KV-cache prefix for all future turns.
        """
        start, end = heap.gen2_slice()
        if start >= end:
            return None

        stats = heap.stats()
        under_young_pressure = stats.gen2_tokens > self.config.young_gen_max_tokens

        new_watermark = start
        for idx in range(start, end):
            obj = heap.objects[idx]
            # Keep brand-new turns in Young Gen until they pass the grace window
            if obj.age_turns < self.config.protect_recent_turns:
                break
            # Never promote still-reclaimable garbage unless it was already tombstoned
            if obj.liveness in _RECLAIMABLE_STATES:
                break
            if (
                minor_just_ran
                or obj.age_turns >= self.config.promotion_age_turns
                or under_young_pressure
            ):
                new_watermark = idx + 1
            else:
                break

        if new_watermark <= start:
            return None

        promoted_count = heap.promote_boundary(new_watermark)
        tokens_now = heap.stats().total_tokens
        return GCEvent(
            turn_index=heap.current_turn,
            phase=GCPhase.PROMOTE,
            objects_promoted=promoted_count,
            tokens_before=tokens_now,
            tokens_after=tokens_now,
            tokens_reclaimed=0,
            prefix_invalidated=False,  # Advancing watermark is zero-mutation!
            reason=f"tenured_{promoted_count}_objects_to_gen1",
        )

    def _inspect_old_gen_candidates(
        self, heap: ContextHeap
    ) -> Tuple[List[int], int, int]:
        """Return (reclaimable_indices, reclaimable_tokens, affected_surviving_tokens)."""
        g1_start, g1_end = heap.gen1_slice()
        candidates: List[int] = []
        reclaimable_tokens = 0

        for idx in range(g1_start, g1_end):
            obj = heap.objects[idx]
            if obj.is_tombstone or obj.liveness == LivenessState.ROOT:
                continue
            if obj.liveness in _RECLAIMABLE_STATES:
                candidates.append(idx)
                # Account for small residual tombstone overhead (~25 tokens)
                est_savings = max(0, obj.token_count - (25 if self.config.keep_tombstones else 0))
                reclaimable_tokens += est_savings

        if not candidates:
            return ([], 0, 0)

        first_dead = candidates[0]
        candidate_set = set(candidates)
        # Every surviving token at or after first_dead loses KV-cache prefix match
        affected_surviving = sum(
            heap.objects[i].token_count
            for i in range(first_dead, len(heap.objects))
            if i not in candidate_set
        )
        return (candidates, reclaimable_tokens, affected_surviving)

    def _run_major_gc_if_profitable(self, heap: ContextHeap) -> Optional[GCEvent]:
        """Compact Old Gen ONLY if expected future savings outweigh KV-cache rebuild cost."""
        candidates, reclaimable_tokens, affected_surviving = self._inspect_old_gen_candidates(heap)
        if not candidates:
            return None

        stats = heap.stats()
        hard_limit = int(self.config.max_context_tokens * self.config.hard_pressure_ratio)
        hard_pressure = stats.total_tokens >= hard_limit

        turns_since_major = heap.current_turn - self.last_major_gc_turn
        if not hard_pressure and turns_since_major < self.config.major_gc_cooldown_turns:
            return None

        decision = evaluate_major_gc_roi(
            pricing=self.pricing,
            reclaimable_tokens=reclaimable_tokens,
            affected_surviving_tokens=affected_surviving,
            expected_remaining_turns=self.config.expected_remaining_turns,
            roi_margin=self.config.major_gc_roi_margin,
            min_reclaim_tokens=self.config.major_gc_min_reclaim_tokens,
            hard_pressure=hard_pressure,
        )
        self.last_roi_decision = decision

        if not decision.should_compact:
            return None

        before = stats.total_tokens
        reclaimed = 0
        evicted_refs: List[str] = []

        if self.config.keep_tombstones and not self.config.drop_tombstones_on_major_gc:
            for idx in candidates:
                obj = heap.objects[idx]
                ref_id = self.store.offload(heap.session_id, obj, obj.liveness_reason)
                tombstone = format_tombstone(obj, ref_id, self.config.enable_recall_tool)
                reclaimed += heap.replace_with_tombstone(idx, tombstone, ref_id)
                evicted_refs.append(ref_id)
        else:
            for idx in candidates:
                obj = heap.objects[idx]
                ref_id = self.store.offload(heap.session_id, obj, obj.liveness_reason)
                evicted_refs.append(ref_id)
            reclaimed = heap.remove_indices(candidates)

        self.last_major_gc_turn = heap.current_turn
        after = heap.stats().total_tokens

        return GCEvent(
            turn_index=heap.current_turn,
            phase=GCPhase.MAJOR,
            objects_evicted=len(evicted_refs),
            tokens_before=before,
            tokens_after=after,
            tokens_reclaimed=reclaimed,
            prefix_invalidated=True,
            estimated_roi_usd=decision.net_roi_usd,
            reason=decision.reason,
            evicted_refs=evicted_refs,
        )

    def _run_emergency_gc_if_needed(self, heap: ContextHeap) -> Optional[GCEvent]:
        """Last-resort pressure relief if heap still exceeds hard_pressure_ratio."""
        hard_limit = int(self.config.max_context_tokens * self.config.hard_pressure_ratio)
        stats = heap.stats()
        if stats.total_tokens <= hard_limit:
            return None

        before = stats.total_tokens
        running = before
        reclaimed = 0
        evicted_refs: List[str] = []

        # Evict oldest non-root, non-tombstone objects (tool outputs first, then aged prose)
        protected_tail = max(heap.gen0_end, len(heap.objects) - 2)
        order = sorted(
            range(heap.gen0_end, protected_tail),
            key=lambda i: (0 if heap.objects[i].role == "tool" else 1, i),
        )
        for idx in order:
            if running <= int(hard_limit * 0.80):
                break
            obj = heap.objects[idx]
            if obj.is_tombstone or obj.liveness == LivenessState.ROOT or obj.token_count < 60:
                continue
            ref_id = self.store.offload(heap.session_id, obj, "emergency_memory_pressure")
            tombstone = format_tombstone(obj, ref_id, self.config.enable_recall_tool)
            saved = heap.replace_with_tombstone(idx, tombstone, ref_id)
            reclaimed += saved
            running -= saved
            evicted_refs.append(ref_id)

        if not evicted_refs:
            return None

        after = heap.stats().total_tokens
        return GCEvent(
            turn_index=heap.current_turn,
            phase=GCPhase.EMERGENCY,
            objects_evicted=len(evicted_refs),
            tokens_before=before,
            tokens_after=after,
            tokens_reclaimed=reclaimed,
            prefix_invalidated=True,
            reason=f"emergency_pressure_relief(limit={hard_limit})",
            evicted_refs=evicted_refs,
        )

    def handle_recall(
        self,
        heap: ContextHeap,
        ref_id: str,
        *,
        max_chars: Optional[int] = None,
        allocate_to_heap: bool = False,
        tool_call_id: Optional[str] = None,
    ) -> Optional[str]:
        """Page-fault an evicted object back from ColdStore."""
        record = self.store.recall(ref_id, max_chars=max_chars)
        if record is None:
            return None
        if allocate_to_heap:
            heap.allocate(
                role="tool",
                content=record.content,
                turn_index=heap.current_turn,
                tool_name="context_recall",
                tool_call_id=tool_call_id,
            )
        return record.content

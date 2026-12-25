"""Tests for KV-cache prefix simulation, Major GC ROI gating, and Minor GC prefix safety."""

from __future__ import annotations

import json
import unittest

from context_gc import (
    ColdStore,
    ContextHeap,
    GCConfig,
    GCPhase,
    GenerationalGCEngine,
    PrefixCacheSimulator,
    evaluate_major_gc_roi,
    get_pricing_model,
)


class TestCostModelAndGC(unittest.TestCase):
    def test_major_gc_roi_defers_when_invalidation_beats_savings(self) -> None:
        pricing = get_pricing_model("anthropic_sonnet")
        # Reclaiming 1,000 tokens over 5 turns saves ~1,000 * $0.30/1M * 5 = $0.0015
        # Invalidating 10,000 surviving tokens costs ~10,000 * ($3.75 - $0.30)/1M = $0.0345
        decision = evaluate_major_gc_roi(
            pricing=pricing,
            reclaimable_tokens=1_000,
            affected_surviving_tokens=10_000,
            expected_remaining_turns=5,
        )
        self.assertFalse(decision.should_compact)
        self.assertLess(decision.net_roi_usd, 0.0)

    def test_major_gc_roi_triggers_when_reclaim_is_large_relative_to_surviving(self) -> None:
        pricing = get_pricing_model("anthropic_sonnet")
        # Reclaiming 20,000 dead tokens over 12 turns saves $0.072
        # Invalidating 2,000 surviving tokens costs $0.0069 -> massive positive ROI!
        decision = evaluate_major_gc_roi(
            pricing=pricing,
            reclaimable_tokens=20_000,
            affected_surviving_tokens=2_000,
            expected_remaining_turns=12,
        )
        self.assertTrue(decision.should_compact)
        self.assertGreater(decision.net_roi_usd, 0.0)

    def test_minor_gc_never_mutates_old_gen_prefix(self) -> None:
        cfg = GCConfig(
            pricing_preset="anthropic_sonnet",
            protect_recent_turns=1,
            young_age_evict_turns=1,
            promotion_age_turns=2,
            young_gen_max_tokens=1_200,
            ephemeral_min_tokens=80,
        )
        store = ColdStore(":memory:")
        engine = GenerationalGCEngine(config=cfg, store=store)
        heap = ContextHeap(session_id="t_minor")

        heap.allocate("system", "System rules. " * 220, turn_index=0)
        heap.allocate("user", "Build feature X.", turn_index=1)
        heap.allocate("assistant", "Design locked in.", turn_index=1)

        # Advance turns so turn 1 gets promoted into Gen 1
        heap.allocate("user", "Step 2", turn_index=4)
        engine.collect(heap)
        self.assertGreater(heap.old_watermark, heap.gen0_end)

        # Snapshot Gen0 + Gen1 prefix hash before Minor GC activity in Gen 2
        old_prefix_hash = heap.prefix_hash()

        # Allocate large duplicate read inside Young Gen (Gen 2)
        heap.allocate(
            "assistant",
            "Read big file",
            turn_index=5,
            tool_calls=[
                {
                    "id": "r1",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": json.dumps({"path": "big.py"})},
                }
            ],
        )
        heap.allocate("tool", "x = 1\n" * 300, turn_index=5, tool_name="read_file", tool_call_id="r1")

        heap.allocate(
            "assistant",
            "Re-read big file",
            turn_index=6,
            tool_calls=[
                {
                    "id": "r2",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": json.dumps({"path": "big.py"})},
                }
            ],
        )
        heap.allocate("tool", "x = 2\n" * 300, turn_index=6, tool_name="read_file", tool_call_id="r2")

        events = engine.collect(heap)
        minor_events = [e for e in events if e.phase == GCPhase.MINOR]
        self.assertEqual(len(minor_events), 1)
        self.assertFalse(minor_events[0].prefix_invalidated)
        self.assertGreater(minor_events[0].tokens_reclaimed, 200)

        # Gen 0 + Gen 1 prefix bytes MUST be 100% identical!
        self.assertEqual(heap.prefix_hash(end_index=heap.old_watermark)[:16], heap.prefix_hash()[:16])
        self.assertEqual(heap.prefix_hash(end_index=3), old_prefix_hash)
        store.close()

    def test_prefix_cache_simulator_exact_hit_ratio(self) -> None:
        pricing = get_pricing_model("anthropic_sonnet")
        sim = PrefixCacheSimulator(pricing)
        heap = ContextHeap(session_id="t_sim")

        # Turn 1: > 1024 tokens -> cache write (0% hit)
        heap.allocate("system", "Detailed system policy block.\n" * 260, turn_index=0)
        heap.allocate("user", "Initial question.", turn_index=1)
        b1 = sim.record_turn(1, heap.objects)
        self.assertEqual(b1.cached_read_tokens, 0)
        self.assertGreater(b1.cache_write_tokens, 1024)

        # Turn 2: append assistant + user -> entire Turn 1 prefix is a KV-cache hit!
        heap.allocate("assistant", "Short answer.", turn_index=2)
        heap.allocate("user", "Follow-up question.", turn_index=2)
        b2 = sim.record_turn(2, heap.objects)
        self.assertEqual(b2.cached_read_tokens, b1.total_input_tokens)
        self.assertGreater(b2.cache_hit_ratio, 0.90)


if __name__ == "__main__":
    unittest.main()

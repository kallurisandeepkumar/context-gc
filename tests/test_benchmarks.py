"""Verification tests for the multi-turn benchmark suite."""

from __future__ import annotations

import unittest

from context_gc.benchmarks import run_benchmark_suite


class TestBenchmarks(unittest.TestCase):
    def test_generational_gc_wins_on_cost_cache_and_retention(self) -> None:
        suite = run_benchmark_suite(pricing_preset="anthropic_sonnet")
        self.assertEqual(len(suite), 3)

        for workload_name, results in suite.items():
            by_policy = {r.policy: r for r in results}
            nogc = by_policy["no_gc"]
            gen = by_policy["generational_gc"]
            agg = by_policy["aggressive_gc"]
            sliding = by_policy["sliding_window"]

            # 1. Generational GC must beat unbounded NoGC on BOTH tokens and real dollar cost
            self.assertLess(
                gen.total_input_tokens,
                nogc.total_input_tokens,
                f"{workload_name}: generational_gc should reduce tokens vs no_gc",
            )
            self.assertLess(
                gen.total_input_cost_usd,
                nogc.total_input_cost_usd,
                f"{workload_name}: generational_gc should reduce real cost vs no_gc",
            )

            # 2. Generational GC must maintain 100% active retention AND 100% lossless recall
            self.assertEqual(
                gen.active_retention_pct,
                100.0,
                f"{workload_name}: generational_gc must retain 100% of active probes",
            )
            self.assertEqual(
                gen.lossless_recall_pct,
                100.0,
                f"{workload_name}: generational_gc must have 100% lossless recall",
            )

            # 3. Generational GC must beat naive per-turn Aggressive GC on BOTH cache hit & cost
            self.assertGreater(
                gen.cache_hit_ratio,
                agg.cache_hit_ratio,
                f"{workload_name}: generational_gc must beat aggressive_gc cache hit ratio",
            )
            self.assertLess(
                gen.total_input_cost_usd,
                agg.total_input_cost_usd,
                f"{workload_name}: generational_gc must cost less than aggressive_gc",
            )

            # 4. Generational GC strictly beats destructive sliding window on cache hit & lossless recall
            self.assertGreater(
                gen.cache_hit_ratio,
                sliding.cache_hit_ratio,
                f"{workload_name}: generational_gc must beat sliding_window cache hit ratio",
            )
            self.assertGreaterEqual(
                gen.lossless_recall_pct,
                sliding.lossless_recall_pct,
                f"{workload_name}: generational_gc must beat sliding_window lossless recall",
            )

    def test_openai_pricing_preset_runs_cleanly(self) -> None:
        suite = run_benchmark_suite(pricing_preset="openai_gpt4o", workload_names=["swe_coding_agent"])
        by_policy = {r.policy: r for r in suite["swe_coding_agent"]}
        self.assertLess(
            by_policy["generational_gc"].total_input_cost_usd,
            by_policy["no_gc"].total_input_cost_usd,
        )


if __name__ == "__main__":
    unittest.main()

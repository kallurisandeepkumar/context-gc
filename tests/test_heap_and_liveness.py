"""Unit tests for ContextHeap generational watermarks and deterministic LivenessAnalyzer."""

from __future__ import annotations

import json
import unittest

from context_gc import (
    ContextHeap,
    GCConfig,
    Generation,
    LivenessAnalyzer,
    LivenessState,
)


class TestHeapAndLiveness(unittest.TestCase):
    def test_three_generation_watermark_invariants(self) -> None:
        heap = ContextHeap(session_id="t_gen")
        s = heap.allocate("system", "You are a helpful coding assistant.", turn_index=0)
        u = heap.allocate("user", "Fix bug in src/app.py", turn_index=1)
        a = heap.allocate("assistant", "Reading src/app.py now.", turn_index=2)
        t = heap.allocate("tool", "print('hello')", turn_index=2, tool_name="read_file")

        self.assertEqual(s.generation, Generation.GEN0_PINNED)
        self.assertEqual(u.generation, Generation.GEN2_YOUNG)
        self.assertEqual(a.generation, Generation.GEN2_YOUNG)
        self.assertEqual(t.generation, Generation.GEN2_YOUNG)
        self.assertEqual(heap.gen0_end, 1)
        self.assertEqual(heap.old_watermark, 1)

        # Promote u and a to Old Gen in O(1) without changing prefix bytes
        before_hash = heap.prefix_hash(end_index=3)
        promoted = heap.promote_boundary(3)
        self.assertEqual(promoted, 2)
        self.assertEqual(heap.objects[0].generation, Generation.GEN0_PINNED)
        self.assertEqual(heap.objects[1].generation, Generation.GEN1_OLD)
        self.assertEqual(heap.objects[2].generation, Generation.GEN1_OLD)
        self.assertEqual(heap.objects[3].generation, Generation.GEN2_YOUNG)
        self.assertEqual(heap.prefix_hash(end_index=3), before_hash)

    def test_supersession_read_and_edit_liveness(self) -> None:
        heap = ContextHeap(session_id="t_super")
        heap.allocate("system", "System prompt.", turn_index=0)
        heap.allocate("user", "Refactor src/auth.py @pin keep JWT HS256.", turn_index=1)

        # Turn 2: Read src/auth.py (v1)
        heap.allocate(
            "assistant",
            "Reading auth.",
            turn_index=2,
            tool_calls=[
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": json.dumps({"path": "src/auth.py"})},
                }
            ],
        )
        r1 = heap.allocate(
            "tool",
            "def old_auth(): pass\n" * 40,
            turn_index=2,
            tool_name="read_file",
            tool_call_id="c1",
        )

        # Turn 5: Edit src/auth.py
        heap.allocate(
            "assistant",
            "Patching auth.",
            turn_index=5,
            tool_calls=[
                {
                    "id": "c2",
                    "type": "function",
                    "function": {"name": "edit_file", "arguments": json.dumps({"path": "src/auth.py"})},
                }
            ],
        )
        heap.allocate("tool", "Patched src/auth.py", turn_index=5, tool_name="edit_file", tool_call_id="c2")

        analyzer = LivenessAnalyzer(GCConfig(protect_recent_turns=2))
        analyzer.annotate_and_analyze(heap)

        # Initial user goal is a pinned GC root
        self.assertEqual(heap.objects[1].liveness, LivenessState.ROOT)
        # First read is invalidated by later edit
        self.assertEqual(r1.liveness, LivenessState.STALE_READ)

        # Turn 6: Re-read src/auth.py (v2) -> r1 becomes strictly DEAD
        heap.allocate(
            "assistant",
            "Re-reading auth.",
            turn_index=6,
            tool_calls=[
                {
                    "id": "c3",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": json.dumps({"path": "src/auth.py"})},
                }
            ],
        )
        r2 = heap.allocate(
            "tool",
            "def new_auth(): return True\n" * 40,
            turn_index=6,
            tool_name="read_file",
            tool_call_id="c3",
        )

        analyzer.annotate_and_analyze(heap)
        self.assertEqual(r1.liveness, LivenessState.DEAD)
        self.assertIn("superseded_read", r1.liveness_reason)
        self.assertEqual(r2.liveness, LivenessState.LIVE)

    def test_resolved_exec_failure_becomes_dead(self) -> None:
        heap = ContextHeap(session_id="t_exec")
        heap.allocate("system", "Sys", turn_index=0)
        heap.allocate("user", "Make tests pass", turn_index=1)

        heap.allocate(
            "assistant",
            "Running pytest",
            turn_index=2,
            tool_calls=[
                {
                    "id": "e1",
                    "type": "function",
                    "function": {"name": "run_tests", "arguments": json.dumps({"command": "pytest tests/test_x.py"})},
                }
            ],
        )
        fail_obj = heap.allocate(
            "tool",
            "Traceback (most recent call last):\nAssertionError: failed\nExited with code 1",
            turn_index=2,
            tool_name="run_tests",
            tool_call_id="e1",
        )

        heap.allocate(
            "assistant",
            "Re-running pytest after fix",
            turn_index=5,
            tool_calls=[
                {
                    "id": "e2",
                    "type": "function",
                    "function": {"name": "run_tests", "arguments": json.dumps({"command": "pytest tests/test_x.py"})},
                }
            ],
        )
        pass_obj = heap.allocate(
            "tool",
            "12 passed in 0.8s — ALL TESTS PASSED (exit code 0)",
            turn_index=5,
            tool_name="run_tests",
            tool_call_id="e2",
        )

        analyzer = LivenessAnalyzer(GCConfig(protect_recent_turns=2))
        analyzer.annotate_and_analyze(heap)

        self.assertEqual(fail_obj.exit_code, 1)
        self.assertEqual(pass_obj.exit_code, 0)
        self.assertEqual(fail_obj.liveness, LivenessState.DEAD)
        self.assertEqual(pass_obj.liveness, LivenessState.LIVE)


if __name__ == "__main__":
    unittest.main()

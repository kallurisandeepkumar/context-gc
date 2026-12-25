"""Tests for SQLite ColdStore durability and reversible page-fault recall."""

from __future__ import annotations

import os
import tempfile
import unittest

from context_gc import ColdStore, ContextGC, GCConfig


class TestColdStoreAndRecall(unittest.TestCase):
    def test_openai_prefetch_sends_matching_lines_from_one_revision(self) -> None:
        gc = ContextGC(config=GCConfig(
            protect_recent_turns=1,
            young_gen_max_tokens=300,
            minor_gc_min_reclaim_tokens=50,
            prefetch_recall_chars=120,
        ))
        self.addCleanup(gc.store.close)
        historical_lines = (
            "The original contract uses batch size 41.",
            "The original contract allows at most 2 concurrent batches.",
        )
        original = historical_lines[0] + "\n" + "verbose irrelevant log entry\n" * 120 + historical_lines[1]
        messages = [{"role": "user", "content": "Investigate batch sizing."}]
        for call_id, content in [("first", original), ("second", "Batch sizing is configurable.")]:
            messages.extend([
                {"role": "assistant", "content": "", "tool_calls": [{
                    "id": call_id, "type": "function", "function": {
                        "name": "read_file", "arguments": '{"path":"worker.py"}',
                    },
                }]},
                {"role": "tool", "tool_call_id": call_id, "content": content},
            ])
            gc.optimize_openai_messages(messages)

        messages.append({"role": "user", "content": "Which value did the original contract require?"})
        outgoing, _, _, cost = gc.optimize_openai_messages(messages)
        original_messages = gc.heap.to_openai_messages()
        changed = [(before, after) for before, after in zip(original_messages, outgoing) if before != after]
        self.assertEqual(len(outgoing), len(original_messages))
        self.assertEqual(len(changed), 1)
        before, after = changed[0]
        self.assertEqual(before["tool_call_id"], after["tool_call_id"])
        self.assertIn("\n".join(historical_lines), after["content"])
        self.assertNotIn("verbose irrelevant log entry", after["content"])
        expected_tokens = (gc.heap.stats().total_tokens
                           - gc.heap.token_counter.count_message(before)
                           + gc.heap.token_counter.count_message(after))
        self.assertEqual(cost.total_input_tokens, expected_tokens)
        ref_id = next(obj.cold_ref_id for obj in gc.heap.objects if obj.is_tombstone)
        self.assertEqual(gc.recall(ref_id), original)

        # Do not send a partial match when the combined excerpt exceeds the cap.
        gc.config.prefetch_recall_chars = max(map(len, historical_lines))
        outgoing, _, _, _ = gc.optimize_openai_messages(messages)
        self.assertEqual(outgoing, gc.heap.to_openai_messages())

    def test_sqlite_persistence_and_page_fault_recall(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "cold.db")
            store = ColdStore(db_path)
            cfg = GCConfig(
                protect_recent_turns=1,
                young_age_evict_turns=1,
                young_gen_max_tokens=300,
                minor_gc_min_reclaim_tokens=50,
                ephemeral_min_tokens=50,
            )
            gc = ContextGC(session_id="sess_persist", config=cfg, store=store)

            gc.add_message("system", "System instructions.", turn_index=0, pinned=True)
            gc.add_message("user", "Debug auth.", turn_index=1)
            secret_payload = "EXACT_ERROR_TOKEN_987654\n" + ("stack frame line\n" * 120)
            gc.add_tool_result(
                "read_file",
                secret_payload,
                resource_key="src/old.py",
                turn_index=2,
            )
            gc.add_message("user", "Moving on to unrelated module.", turn_index=5)
            gc.add_message("assistant", "Working on billing now.", turn_index=5)

            events, _ = gc.collect()
            self.assertTrue(any(e.objects_evicted > 0 for e in events))

            # Find the cold_ref_id stored on the tombstoned object
            tombstones = [o for o in gc.heap.objects if o.is_tombstone]
            self.assertEqual(len(tombstones), 1)
            ref_id = tombstones[0].cold_ref_id
            self.assertIsNotNone(ref_id)
            assert ref_id is not None

            # Re-open SQLite DB from disk to prove durability across restarts
            store.close()
            reopened = ColdStore(db_path)
            record = reopened.recall(ref_id)
            self.assertIsNotNone(record)
            assert record is not None
            self.assertEqual(record.content, secret_payload)
            self.assertEqual(record.recall_count, 1)

            # Search works across stored objects
            matches = reopened.search("sess_persist", "EXACT_ERROR_TOKEN_987654")
            self.assertEqual(len(matches), 1)
            self.assertEqual(matches[0].ref_id, ref_id)
            reopened.close()


if __name__ == "__main__":
    unittest.main()

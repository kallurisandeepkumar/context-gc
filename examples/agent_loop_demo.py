"""Minimal SDK example showing Generational GC, Minor/Major cycles, and Page-Fault Recall."""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Allow running directly without installing
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from context_gc import ContextGC, GCConfig
from context_gc.visualizer import render_gc_event, render_heap_bar


def main() -> None:
    gc = ContextGC(
        session_id="sdk_quickstart",
        config=GCConfig(
            pricing_preset="anthropic_sonnet",
            protect_recent_turns=1,
            young_age_evict_turns=1,
            young_gen_max_tokens=2_500,
            minor_gc_min_reclaim_tokens=500,
        ),
    )

    gc.add_message("system", "You are an autonomous systems engineer.\n" * 160, turn_index=0, pinned=True)
    gc.add_message("user", "Fix the retry bug in src/client.py. @pin MAX_RETRIES=3.", turn_index=1)

    # Turn 2: Read src/client.py (v1)
    gc.add_message(
        "assistant",
        "Reading src/client.py",
        turn_index=2,
        tool_calls=[
            {
                "id": "c1",
                "type": "function",
                "function": {"name": "read_file", "arguments": json.dumps({"path": "src/client.py"})},
            }
        ],
    )
    gc.add_tool_result("read_file", "def send_v1(): pass  # buggy\n" * 180, tool_call_id="c1", turn_index=2)
    events, cost = gc.collect()
    print(f"Turn 2: cost=${cost.input_cost_usd:.5f} | cache_hit={cost.cache_hit_ratio * 100:.1f}%")
    print(render_heap_bar(gc.heap))

    # Turn 3: Re-read src/client.py (v2) -> supersedes Turn 2 inside Young Gen!
    gc.add_message(
        "assistant",
        "Re-reading patched src/client.py",
        turn_index=3,
        tool_calls=[
            {
                "id": "c2",
                "type": "function",
                "function": {"name": "read_file", "arguments": json.dumps({"path": "src/client.py"})},
            }
        ],
    )
    gc.add_tool_result("read_file", "def send_v2(): return 'ok'\n" * 90, tool_call_id="c2", turn_index=3)
    events, cost = gc.collect()
    print(f"\nTurn 3: cost=${cost.input_cost_usd:.5f} | cache_hit={cost.cache_hit_ratio * 100:.1f}%")
    for evt in events:
        print(render_gc_event(evt))
    print(render_heap_bar(gc.heap))

    # Page-fault recall of the offloaded v1 file
    tombstones = [o for o in gc.heap.objects if o.is_tombstone]
    if tombstones and tombstones[0].cold_ref_id:
        ref = tombstones[0].cold_ref_id
        recalled = gc.recall(ref, max_chars=80)
        print(f"\nPage-fault recall({ref}): {recalled!r}")


if __name__ == "__main__":
    main()

"""Three-generation ContextHeap using the Watermark Generational Boundary.

Key Systems Invariant:
----------------------
Messages stay in strict chronological order so conversation semantics and LLM
KV-cache prefixes remain intact:

    [0 .. gen0_end)            -> Gen 0 (Pinned / PermGen — immutable prefix)
    [gen0_end .. old_watermark)-> Gen 1 (Old / Tenured — frozen during Minor GC)
    [old_watermark .. len)     -> Gen 2 (Young / Eden — actively swept in Minor GC)

Promotion from Young -> Old is O(1): simply advance `old_watermark` past
surviving messages, incurring ZERO KV-cache invalidation.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from .tokenizer import TokenCounter
from .types import Generation, HeapObject, LivenessState


@dataclass
class HeapRegionStats:
    """Token and object counts broken down by generation and liveness."""

    gen0_objects: int
    gen0_tokens: int
    gen1_objects: int
    gen1_tokens: int
    gen1_dead_tokens: int
    gen2_objects: int
    gen2_tokens: int
    gen2_dead_tokens: int
    total_objects: int
    total_tokens: int
    tombstone_count: int
    old_watermark: int
    gen0_end: int


class ContextHeap:
    """Managed, generation-partitioned message heap for an LLM session."""

    def __init__(
        self,
        session_id: str = "default",
        token_counter: Optional[TokenCounter] = None,
    ) -> None:
        self.session_id = session_id
        self.token_counter = token_counter or TokenCounter()
        self.objects: List[HeapObject] = []
        self.gen0_end: int = 0
        self.old_watermark: int = 0
        self.current_turn: int = 0
        self._next_seq: int = 1

    def _allocate_id(self) -> str:
        obj_id = f"obj_{self._next_seq:04d}"
        self._next_seq += 1
        return obj_id

    def allocate(
        self,
        role: str,
        content: str,
        *,
        turn_index: Optional[int] = None,
        pinned: bool = False,
        tool_name: Optional[str] = None,
        tool_call_id: Optional[str] = None,
        tool_calls: Optional[List[Dict[str, Any]]] = None,
        exit_code: Optional[int] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> HeapObject:
        """Allocate a new message object onto the heap."""
        if turn_index is None:
            turn_index = self.current_turn
        else:
            self.current_turn = max(self.current_turn, turn_index)

        msg_dict: Dict[str, Any] = {"role": role, "content": content}
        if tool_calls:
            msg_dict["tool_calls"] = tool_calls
        if tool_name:
            msg_dict["name"] = tool_name
        tok_count = self.token_counter.count_message(msg_dict)

        # System prompts and pinned leading messages belong in Gen 0 (immutable prefix)
        is_leading_prefix = len(self.objects) == self.gen0_end
        if role == "system" and is_leading_prefix:
            pinned = True

        if pinned and is_leading_prefix:
            generation = Generation.GEN0_PINNED
            liveness = LivenessState.ROOT
            reason = "gen0_pinned_root"
        else:
            generation = Generation.GEN2_YOUNG
            liveness = LivenessState.ROOT if pinned else LivenessState.LIVE
            reason = "pinned_root" if pinned else "fresh_allocation"

        obj = HeapObject(
            obj_id=self._allocate_id(),
            turn_index=turn_index,
            role=role,
            content=content,
            token_count=tok_count,
            generation=generation,
            liveness=liveness,
            liveness_reason=reason,
            tool_name=tool_name,
            tool_call_id=tool_call_id,
            tool_calls=list(tool_calls) if tool_calls else [],
            exit_code=exit_code,
            pinned=pinned,
            extra=dict(extra) if extra else {},
        )
        self.objects.append(obj)

        if generation == Generation.GEN0_PINNED:
            self.gen0_end = len(self.objects)
            self.old_watermark = max(self.old_watermark, self.gen0_end)

        self._sync_generations()
        return obj

    def _sync_generations(self) -> None:
        """Enforce watermark invariants across all objects in the heap."""
        n = len(self.objects)
        self.gen0_end = max(0, min(self.gen0_end, n))
        self.old_watermark = max(self.gen0_end, min(self.old_watermark, n))
        for idx, obj in enumerate(self.objects):
            if idx < self.gen0_end:
                obj.generation = Generation.GEN0_PINNED
            elif idx < self.old_watermark:
                obj.generation = Generation.GEN1_OLD
            else:
                obj.generation = Generation.GEN2_YOUNG

    def prefix_hash(self, end_index: Optional[int] = None) -> str:
        """Compute deterministic hash of objects[0:end_index] (defaults to old_watermark)."""
        limit = self.old_watermark if end_index is None else min(end_index, len(self.objects))
        h = hashlib.sha256()
        for obj in self.objects[:limit]:
            h.update(obj.role.encode("utf-8"))
            h.update(b"\x00")
            h.update(obj.content.encode("utf-8"))
            h.update(b"\x01")
        return h.hexdigest()[:16]

    def promote_boundary(self, new_watermark: int) -> int:
        """Advance old_watermark in O(1), promoting surviving Young objects to Old Gen.

        Does NOT mutate any existing message bytes, so KV-cache prefix stays 100% warm.
        Returns the number of objects promoted.
        """
        clamped = max(self.old_watermark, min(new_watermark, len(self.objects)))
        promoted = clamped - self.old_watermark
        if promoted > 0:
            self.old_watermark = clamped
            self._sync_generations()
        return promoted

    def replace_with_tombstone(
        self,
        index: int,
        tombstone_text: str,
        cold_ref_id: str,
    ) -> int:
        """Replace an object's payload with a compact reversible tombstone.

        Returns the number of tokens reclaimed.
        """
        obj = self.objects[index]
        before = obj.token_count
        obj.content = tombstone_text
        obj.liveness = LivenessState.EVICTED
        obj.cold_ref_id = cold_ref_id
        obj.is_tombstone = True
        msg_dict = obj.to_openai_message()
        obj.token_count = self.token_counter.count_message(msg_dict)
        return max(0, before - obj.token_count)

    def remove_indices(self, indices: List[int]) -> int:
        """Physically delete objects at given indices and adjust watermarks cleanly.

        Used during optional tombstone-dropping Major GC or SlidingWindow baselines.
        Returns total tokens removed.
        """
        if not indices:
            return 0
        to_remove = set(indices)
        reclaimed = 0
        new_objects: List[HeapObject] = []
        removed_before_gen0 = 0
        removed_before_old = 0

        for idx, obj in enumerate(self.objects):
            if idx in to_remove:
                reclaimed += obj.token_count
                if idx < self.gen0_end:
                    removed_before_gen0 += 1
                if idx < self.old_watermark:
                    removed_before_old += 1
            else:
                new_objects.append(obj)

        self.objects = new_objects
        self.gen0_end = max(0, self.gen0_end - removed_before_gen0)
        self.old_watermark = max(self.gen0_end, self.old_watermark - removed_before_old)
        self._sync_generations()
        return reclaimed

    def gen0_slice(self) -> Tuple[int, int]:
        return (0, self.gen0_end)

    def gen1_slice(self) -> Tuple[int, int]:
        return (self.gen0_end, self.old_watermark)

    def gen2_slice(self) -> Tuple[int, int]:
        return (self.old_watermark, len(self.objects))

    def to_openai_messages(self) -> List[Dict[str, Any]]:
        """Serialize the active heap into OpenAI chat completion messages."""
        return [obj.to_openai_message() for obj in self.objects]

    def stats(self) -> HeapRegionStats:
        """Compute current token/object distribution across all three generations."""
        g0_obj = g0_tok = 0
        g1_obj = g1_tok = g1_dead = 0
        g2_obj = g2_tok = g2_dead = 0
        tombstones = 0

        reclaimable_states = {
            LivenessState.DEAD,
            LivenessState.STALE_READ,
            LivenessState.EVICTABLE,
        }

        for obj in self.objects:
            if obj.is_tombstone:
                tombstones += 1
            if obj.generation == Generation.GEN0_PINNED:
                g0_obj += 1
                g0_tok += obj.token_count
            elif obj.generation == Generation.GEN1_OLD:
                g1_obj += 1
                g1_tok += obj.token_count
                if obj.liveness in reclaimable_states:
                    g1_dead += obj.token_count
            else:
                g2_obj += 1
                g2_tok += obj.token_count
                if obj.liveness in reclaimable_states:
                    g2_dead += obj.token_count

        return HeapRegionStats(
            gen0_objects=g0_obj,
            gen0_tokens=g0_tok,
            gen1_objects=g1_obj,
            gen1_tokens=g1_tok,
            gen1_dead_tokens=g1_dead,
            gen2_objects=g2_obj,
            gen2_tokens=g2_tok,
            gen2_dead_tokens=g2_dead,
            total_objects=len(self.objects),
            total_tokens=g0_tok + g1_tok + g2_tok,
            tombstone_count=tombstones,
            old_watermark=self.old_watermark,
            gen0_end=self.gen0_end,
        )

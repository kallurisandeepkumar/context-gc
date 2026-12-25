"""High-level Python SDK for embedding Generational Context GC in agent loops."""

from __future__ import annotations

import hashlib
import re
from dataclasses import replace
from typing import Any, Dict, List, Optional, Tuple

from .cost_model import PrefixCacheSimulator, PricingModel, get_pricing_model
from .engine import GenerationalGCEngine
from .heap import ContextHeap
from .store import (
    CONTEXT_RECALL_ANTHROPIC_TOOL,
    CONTEXT_RECALL_OPENAI_TOOL,
    ColdStore,
)
from .types import GCConfig, GCEvent, GCPhase, HeapObject, TurnCostBreakdown

_HISTORICAL_PHRASE = re.compile(
    r"\b(?:original|historical|previous|earlier|prior|legacy)[ \t]+[a-z][a-z0-9]{2,}\b",
    re.IGNORECASE,
)


def _content_to_str(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, dict):
                if "text" in item:
                    parts.append(str(item["text"]))
                elif "content" in item:
                    parts.append(_content_to_str(item["content"]))
                else:
                    parts.append(str(item))
            else:
                parts.append(str(item))
        return "\n".join(parts)
    return str(content)


def _wire_fingerprint(msg: Dict[str, Any]) -> str:
    h = hashlib.sha256()
    h.update(str(msg.get("role", "")).encode("utf-8"))
    h.update(b"\x00")
    h.update(_content_to_str(msg.get("content")).encode("utf-8"))
    if msg.get("tool_call_id"):
        h.update(b"\x01" + str(msg["tool_call_id"]).encode("utf-8"))
    if msg.get("tool_calls"):
        h.update(b"\x02" + repr(msg["tool_calls"]).encode("utf-8"))
    return h.hexdigest()[:16]


class ContextGC:
    """Ergonomic Generational GC session manager for agent loops and proxies.

    Supports two usage modes:
      1. Stateful SDK mode: call `add_message()` / `add_tool_result()` + `step()`
      2. Stateless Proxy/Adapter mode: pass the full client `messages` list into
         `optimize_openai_messages()` each turn — `ContextGC` synchronizes only
         newly appended messages onto its persistent generational heap, preserving
         tombstones, watermarks, and KV-cache prefix stability automatically!
    """

    def __init__(
        self,
        session_id: str = "default",
        config: Optional[GCConfig] = None,
        store: Optional[ColdStore] = None,
        pricing: Optional[PricingModel] = None,
    ) -> None:
        self.session_id = session_id
        self.config = config or GCConfig()
        self.pricing = pricing or get_pricing_model(self.config.pricing_preset)
        self.store = store or ColdStore(":memory:")
        self.heap = ContextHeap(session_id=session_id)
        self.engine = GenerationalGCEngine(
            config=self.config,
            store=self.store,
            pricing=self.pricing,
        )
        self.cache_sim = PrefixCacheSimulator(self.pricing)
        self._ingested_fingerprints: List[str] = []
        self._turn_counter: int = 0

    def next_turn(self) -> int:
        self._turn_counter += 1
        self.heap.current_turn = self._turn_counter
        return self._turn_counter

    def add_message(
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
        """Allocate a new message onto the managed generational heap."""
        if turn_index is None:
            if role == "user":
                self.next_turn()
            elif self._turn_counter == 0:
                self.next_turn()
            turn_index = self._turn_counter
        else:
            self._turn_counter = max(self._turn_counter, turn_index)
            self.heap.current_turn = self._turn_counter

        obj = self.heap.allocate(
            role=role,
            content=content,
            turn_index=turn_index,
            pinned=pinned,
            tool_name=tool_name,
            tool_call_id=tool_call_id,
            tool_calls=tool_calls,
            exit_code=exit_code,
            extra=extra,
        )
        self._ingested_fingerprints.append(_wire_fingerprint(obj.to_openai_message()))
        return obj

    def add_tool_result(
        self,
        tool_name: str,
        content: str,
        *,
        tool_call_id: Optional[str] = None,
        resource_key: Optional[str] = None,
        exit_code: Optional[int] = None,
        turn_index: Optional[int] = None,
    ) -> HeapObject:
        """Convenience helper for recording a tool execution output."""
        obj = self.add_message(
            role="tool",
            content=content,
            turn_index=turn_index,
            tool_name=tool_name,
            tool_call_id=tool_call_id,
            exit_code=exit_code,
        )
        if resource_key:
            obj.resource_key = resource_key.strip().lstrip("./").lower()
        return obj

    def collect(self, *, record_cost: bool = True, output_tokens: int = 250) -> Tuple[List[GCEvent], Optional[TurnCostBreakdown]]:
        """Run one generational GC cycle and optionally record KV-cache billing."""
        events = self.engine.collect(self.heap)
        cost: Optional[TurnCostBreakdown] = None
        if record_cost:
            cost = self.cache_sim.record_turn(
                turn_index=self.heap.current_turn,
                objects=self.heap.objects,
                output_tokens=output_tokens,
            )
        return events, cost

    def recall(self, ref_id: str, max_chars: Optional[int] = None, inject: bool = False) -> Optional[str]:
        """Page-fault an evicted payload back from the Cold Store."""
        return self.engine.handle_recall(
            self.heap,
            ref_id,
            max_chars=max_chars,
            allocate_to_heap=inject,
        )

    def _prefetch_recall(self, request: Dict[str, Any]) -> Optional[HeapObject]:
        """Restore matching lines from a single historical revision for this request."""
        budget = self.config.prefetch_recall_chars
        if budget <= 0 or request.get("role") != "user":
            return None
        phrases = list(dict.fromkeys(
            phrase.lower() for phrase in _HISTORICAL_PHRASE.findall(_content_to_str(request.get("content")))
        ))[:8]
        tombstones = {obj.cold_ref_id: obj for obj in self.heap.objects if obj.is_tombstone}
        if not phrases or not tombstones:
            return None
        pattern = re.compile(r"\b(?:" + "|".join(map(re.escape, phrases)) + r")\b", re.IGNORECASE)
        inspected = set()
        match = None
        for phrase in phrases:
            for record in self.store.search(self.session_id, phrase):
                if record.ref_id not in tombstones or record.ref_id in inspected:
                    continue
                inspected.add(record.ref_id)
                lines = [line for line in record.content.splitlines() if pattern.search(line)]
                if not lines:
                    continue
                if match is not None:
                    return None
                match = (record.ref_id, "\n".join(lines))
        if match is None:
            return None
        ref_id, matching_text = match
        if len(matching_text) > budget:
            return None
        excerpt = (
            f"[GC: prefetched historical excerpt from {ref_id}. The matching context has been recalled. "
            f"Use context_recall only if more of the original payload is needed.]\n{matching_text}"
        )
        replacement = replace(tombstones[ref_id], content=excerpt)
        replacement.token_count = self.heap.token_counter.count_message(replacement.to_openai_message())
        return replacement

    def optimize_openai_messages(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        *,
        inject_recall_tool: Optional[bool] = None,
    ) -> Tuple[List[Dict[str, Any]], Optional[List[Dict[str, Any]]], List[GCEvent], TurnCostBreakdown]:
        """Synchronize an incoming OpenAI messages array with the persistent heap and run GC.

        Only newly appended messages are allocated onto Young Gen, preserving all
        prior tombstones, watermarks, and KV-cache prefix alignment.
        """
        incoming_fps = [_wire_fingerprint(m) for m in messages]

        # Determine how many leading messages were already ingested in earlier calls
        already_ingested = 0
        if len(incoming_fps) >= len(self._ingested_fingerprints):
            match = True
            for i, old_fp in enumerate(self._ingested_fingerprints):
                if incoming_fps[i] != old_fp:
                    match = False
                    break
            if match:
                already_ingested = len(self._ingested_fingerprints)

        if already_ingested == 0 and self._ingested_fingerprints:
            # Conversation forked or restarted — reset heap cleanly
            self.heap = ContextHeap(session_id=self.session_id)
            self._ingested_fingerprints.clear()
            self._turn_counter = 0

        new_messages = messages[already_ingested:]
        if new_messages:
            self.next_turn()
        for msg in new_messages:
            role = str(msg.get("role", "user"))
            content = _content_to_str(msg.get("content"))
            extra = {
                k: v
                for k, v in msg.items()
                if k not in ("role", "content", "name", "tool_call_id", "tool_calls")
            }
            self.heap.allocate(
                role=role,
                content=content,
                turn_index=self._turn_counter,
                tool_name=msg.get("name"),
                tool_call_id=msg.get("tool_call_id"),
                tool_calls=msg.get("tool_calls"),
                extra=extra,
            )
            self._ingested_fingerprints.append(_wire_fingerprint(msg))

        events, _ = self.collect(record_cost=False)
        should_inject = (
            self.config.enable_recall_tool
            if inject_recall_tool is None
            else inject_recall_tool
        )
        prefetched = self._prefetch_recall(messages[-1]) if should_inject and messages else None
        outbound = self.heap.objects
        if prefetched is not None:
            outbound = [prefetched if obj.obj_id == prefetched.obj_id else obj for obj in outbound]
        cost = self.cache_sim.record_turn(turn_index=self.heap.current_turn, objects=outbound)
        optimized_msgs = [obj.to_openai_message() for obj in outbound]
        out_tools = list(tools) if tools is not None else None
        if should_inject and self.heap.stats().tombstone_count > 0:
            if out_tools is None:
                out_tools = [CONTEXT_RECALL_OPENAI_TOOL]
            elif not any(
                (t.get("function", {}).get("name") == "context_recall")
                for t in out_tools
                if isinstance(t, dict)
            ):
                out_tools.append(CONTEXT_RECALL_OPENAI_TOOL)

        return optimized_msgs, out_tools, events, cost

    def optimize_anthropic_payload(
        self,
        payload: Dict[str, Any],
    ) -> Tuple[Dict[str, Any], List[GCEvent], TurnCostBreakdown]:
        """Optimize an Anthropic `/v1/messages` request payload in place (copy)."""
        system_raw = payload.get("system")
        raw_messages = list(payload.get("messages", []))

        # Normalize to unified message list for heap ingestion
        unified: List[Dict[str, Any]] = []
        if system_raw:
            unified.append({"role": "system", "content": _content_to_str(system_raw)})
        for msg in raw_messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            # Flatten Anthropic tool_result blocks into tool-role entries for liveness
            if isinstance(content, list) and any(
                isinstance(b, dict) and b.get("type") == "tool_result" for b in content
            ):
                for block in content:
                    if isinstance(block, dict) and block.get("type") == "tool_result":
                        unified.append(
                            {
                                "role": "tool",
                                "tool_call_id": block.get("tool_use_id"),
                                "content": _content_to_str(block.get("content")),
                                "_anthropic_block": "tool_result",
                            }
                        )
                    else:
                        unified.append({"role": role, "content": _content_to_str(block)})
            elif isinstance(content, list) and any(
                isinstance(b, dict) and b.get("type") == "tool_use" for b in content
            ):
                tcs = []
                texts = []
                for block in content:
                    if isinstance(block, dict) and block.get("type") == "tool_use":
                        tcs.append(
                            {
                                "id": block.get("id"),
                                "type": "function",
                                "function": {
                                    "name": block.get("name"),
                                    "arguments": block.get("input", {}),
                                },
                            }
                        )
                    else:
                        texts.append(_content_to_str(block))
                unified.append(
                    {"role": "assistant", "content": "\n".join(texts), "tool_calls": tcs}
                )
            else:
                unified.append({"role": role, "content": _content_to_str(content)})

        opt_msgs, _, events, cost = self.optimize_openai_messages(
            unified, tools=None, inject_recall_tool=False
        )

        # Reconstruct Anthropic wire format
        out_payload = dict(payload)
        anthropic_msgs: List[Dict[str, Any]] = []
        for m in opt_msgs:
            if m["role"] == "system":
                continue
            if m["role"] == "tool" and m.get("tool_call_id"):
                anthropic_msgs.append(
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": m["tool_call_id"],
                                "content": m["content"],
                            }
                        ],
                    }
                )
            else:
                anthropic_msgs.append({"role": m["role"], "content": m["content"]})

        out_payload["messages"] = anthropic_msgs

        if self.config.enable_recall_tool and self.heap.stats().tombstone_count > 0:
            tools = list(out_payload.get("tools", []))
            if not any(t.get("name") == "context_recall" for t in tools if isinstance(t, dict)):
                tools.append(CONTEXT_RECALL_ANTHROPIC_TOOL)
                out_payload["tools"] = tools

        return out_payload, events, cost

    def stats(self) -> Dict[str, Any]:
        """Return comprehensive heap, GC, KV-cache, and cold-store telemetry."""
        h = self.heap.stats()
        c = self.store.stats(self.session_id)
        minor_count = sum(1 for e in self.engine.events_history if e.phase == GCPhase.MINOR)
        major_count = sum(1 for e in self.engine.events_history if e.phase == GCPhase.MAJOR)
        promo_count = sum(1 for e in self.engine.events_history if e.phase == GCPhase.PROMOTE)
        total_reclaimed = sum(e.tokens_reclaimed for e in self.engine.events_history)

        return {
            "session_id": self.session_id,
            "current_turn": self.heap.current_turn,
            "pricing_preset": self.pricing.name,
            "heap": {
                "total_objects": h.total_objects,
                "total_tokens": h.total_tokens,
                "gen0_pinned": {"objects": h.gen0_objects, "tokens": h.gen0_tokens},
                "gen1_old": {
                    "objects": h.gen1_objects,
                    "tokens": h.gen1_tokens,
                    "dead_tokens": h.gen1_dead_tokens,
                },
                "gen2_young": {
                    "objects": h.gen2_objects,
                    "tokens": h.gen2_tokens,
                    "dead_tokens": h.gen2_dead_tokens,
                },
                "tombstones": h.tombstone_count,
                "old_watermark": h.old_watermark,
            },
            "gc": {
                "minor_cycles": minor_count,
                "major_cycles": major_count,
                "promotions": promo_count,
                "total_tokens_reclaimed": total_reclaimed,
            },
            "cache": {
                "turns_billed": len(self.cache_sim.turn_history),
                "total_input_tokens": self.cache_sim.total_input_tokens,
                "total_cached_tokens": self.cache_sim.total_cached_tokens,
                "cache_hit_ratio": round(self.cache_sim.average_cache_hit_ratio, 4),
                "total_input_cost_usd": round(self.cache_sim.total_input_cost_usd, 6),
                "avg_ttft_ms": round(self.cache_sim.average_ttft_ms, 1),
            },
            "cold_store": c,
        }

"""Core data structures for Generational Context Garbage Collection."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Set


class Generation(str, Enum):
    """Generational heap regions ordered to preserve KV-cache prefix stability.

    GEN0_PINNED: Immutable prefix (system prompt, tool defs, explicit roots).
                 Never mutated — guarantees 100% KV-cache prefix hits.
    GEN1_OLD:    Tenured history before the old_watermark. Frozen during Minor GC;
                 only compacted during a cost-model-gated Major GC.
    GEN2_YOUNG:  Active tail (nursery/eden) at or after old_watermark. Minor GC
                 collects dead ephemerals here with minimal/zero prefix invalidation.
    """

    GEN0_PINNED = "gen0_pinned"
    GEN1_OLD = "gen1_old"
    GEN2_YOUNG = "gen2_young"


class LivenessState(str, Enum):
    """Reachability / liveness classification assigned by the liveness analyzer."""

    ROOT = "root"                # Pinned GC root; never evicted
    LIVE = "live"                # Actively referenced or within grace window
    STALE_READ = "stale_read"    # File/resource read invalidated by later edit
    DEAD = "dead"                # Provably superseded or resolved failure
    EVICTABLE = "evictable"      # Unreferenced aged ephemeral eligible for offload
    EVICTED = "evicted"          # Already offloaded to Cold Store (tombstone in heap)


class ToolActionKind(str, Enum):
    """Semantic classification of tool invocations for deterministic liveness rules."""

    READ = "read"
    WRITE = "write"
    SEARCH = "search"
    EXEC = "exec"
    RECALL = "recall"
    OTHER = "other"


class GCPhase(str, Enum):
    """Type of garbage collection cycle performed on a turn."""

    NONE = "none"
    MINOR = "minor"
    PROMOTE = "promote"
    MAJOR = "major"
    EMERGENCY = "emergency"


@dataclass
class HeapObject:
    """Single addressable allocation unit inside the ContextHeap (typically one message)."""

    obj_id: str
    turn_index: int
    role: str
    content: str
    token_count: int
    generation: Generation = Generation.GEN2_YOUNG
    liveness: LivenessState = LivenessState.LIVE
    liveness_reason: str = "initial"

    # Optional structured metadata for tool calls & tool outputs
    tool_name: Optional[str] = None
    tool_call_id: Optional[str] = None
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)
    tool_action: ToolActionKind = ToolActionKind.OTHER
    resource_key: Optional[str] = None  # e.g. file path, search query, command signature
    exit_code: Optional[int] = None     # for EXEC tools (0 = pass, nonzero = fail)

    # Liveness & reachability tracking
    pinned: bool = False
    entities: Set[str] = field(default_factory=set)
    ref_count: int = 0
    last_referenced_turn: int = 0
    age_turns: int = 0

    # Cold-store offload tracking (when liveness == EVICTED)
    cold_ref_id: Optional[str] = None
    original_token_count: int = 0
    is_tombstone: bool = False

    # Pass-through extra fields to preserve OpenAI/Anthropic wire fidelity
    extra: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.original_token_count == 0:
            self.original_token_count = self.token_count
        if self.last_referenced_turn == 0:
            self.last_referenced_turn = self.turn_index

    def to_openai_message(self) -> Dict[str, Any]:
        """Serialize back into standard OpenAI chat-completion message dict."""
        msg: Dict[str, Any] = {"role": self.role, "content": self.content}
        if self.tool_call_id is not None:
            msg["tool_call_id"] = self.tool_call_id
        if self.tool_name is not None and self.role == "tool":
            msg["name"] = self.tool_name
        if self.tool_calls:
            msg["tool_calls"] = self.tool_calls
        for k, v in self.extra.items():
            if k not in msg:
                msg[k] = v
        return msg

    def summary_dict(self) -> Dict[str, Any]:
        """Compact inspection view for CLI visualizer and /_gc/heap API."""
        preview = self.content.replace("\n", " ")[:90]
        return {
            "obj_id": self.obj_id,
            "turn": self.turn_index,
            "role": self.role,
            "generation": self.generation.value,
            "liveness": self.liveness.value,
            "reason": self.liveness_reason,
            "tokens": self.token_count,
            "original_tokens": self.original_token_count,
            "tool_name": self.tool_name,
            "resource_key": self.resource_key,
            "ref_count": self.ref_count,
            "age": self.age_turns,
            "pinned": self.pinned,
            "cold_ref_id": self.cold_ref_id,
            "preview": preview,
        }


@dataclass
class GCEvent:
    """Audit record emitted whenever a GC cycle runs."""

    turn_index: int
    phase: GCPhase
    objects_evicted: int = 0
    objects_promoted: int = 0
    tokens_before: int = 0
    tokens_after: int = 0
    tokens_reclaimed: int = 0
    prefix_invalidated: bool = False
    estimated_roi_usd: float = 0.0
    reason: str = ""
    evicted_refs: List[str] = field(default_factory=list)


@dataclass
class TurnCostBreakdown:
    """Exact KV-cache-aware billing and latency breakdown for one LLM turn."""

    turn_index: int
    total_input_tokens: int
    cached_read_tokens: int
    cache_write_tokens: int
    uncached_input_tokens: int
    output_tokens: int
    cache_hit_ratio: float
    input_cost_usd: float
    output_cost_usd: float
    total_cost_usd: float
    estimated_ttft_ms: float


@dataclass
class GCConfig:
    """Tunable parameters for Generational Context GC (analogous to JVM GC flags)."""

    # Context window budget
    max_context_tokens: int = 64_000
    hard_pressure_ratio: float = 0.85

    # Young Gen (Nursery / Eden) parameters
    young_gen_max_tokens: int = 14_000
    young_age_evict_turns: int = 3
    promotion_age_turns: int = 4
    ephemeral_min_tokens: int = 220
    minor_gc_min_reclaim_tokens: int = 1_500
    minor_gc_cooldown_turns: int = 3

    # Major GC (Old Gen Compaction) parameters
    expected_remaining_turns: int = 8
    major_gc_roi_margin: float = 1.25
    major_gc_min_reclaim_tokens: int = 2_000
    major_gc_cooldown_turns: int = 4

    # Eviction behavior
    keep_tombstones: bool = True
    drop_tombstones_on_major_gc: bool = False
    enable_recall_tool: bool = True
    protect_recent_turns: int = 2

    # Pricing / cache model preset name
    pricing_preset: str = "anthropic_sonnet"

    # Optional OpenAI SDK recall excerpt limit. Zero disables prefetch.
    prefetch_recall_chars: int = 0

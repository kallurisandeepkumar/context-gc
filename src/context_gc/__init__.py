"""context-gc: Generational Garbage Collection for LLM Context Windows."""

from __future__ import annotations

from .cost_model import (
    PRICING_PRESETS,
    MajorGCROIDecision,
    PrefixCacheSimulator,
    PricingModel,
    evaluate_major_gc_roi,
    get_pricing_model,
)
from .engine import (
    AggressiveGCCollector,
    BaseCollector,
    GenerationalGCEngine,
    NaiveSummarizationCollector,
    NoGCCollector,
    SlidingWindowCollector,
)
from .heap import ContextHeap, HeapRegionStats
from .liveness import LivenessAnalyzer, classify_tool_action, extract_entities
from .proxy import ContextGCProxyServer, ProxyRouter, ProxySessionManager
from .sdk import ContextGC
from .store import (
    CONTEXT_RECALL_ANTHROPIC_TOOL,
    CONTEXT_RECALL_OPENAI_TOOL,
    ColdRecord,
    ColdStore,
)
from .tokenizer import TokenCounter, count_tokens
from .types import (
    GCConfig,
    GCEvent,
    GCPhase,
    Generation,
    HeapObject,
    LivenessState,
    ToolActionKind,
    TurnCostBreakdown,
)

__version__ = "0.1.0"

__all__ = [
    "AggressiveGCCollector",
    "BaseCollector",
    "CONTEXT_RECALL_ANTHROPIC_TOOL",
    "CONTEXT_RECALL_OPENAI_TOOL",
    "ColdRecord",
    "ColdStore",
    "ContextGC",
    "ContextGCProxyServer",
    "ContextHeap",
    "GCConfig",
    "GCEvent",
    "GCPhase",
    "Generation",
    "GenerationalGCEngine",
    "HeapObject",
    "HeapRegionStats",
    "LivenessAnalyzer",
    "LivenessState",
    "MajorGCROIDecision",
    "NaiveSummarizationCollector",
    "NoGCCollector",
    "PRICING_PRESETS",
    "PrefixCacheSimulator",
    "PricingModel",
    "ProxyRouter",
    "ProxySessionManager",
    "SlidingWindowCollector",
    "TokenCounter",
    "ToolActionKind",
    "TurnCostBreakdown",
    "classify_tool_action",
    "count_tokens",
    "evaluate_major_gc_roi",
    "extract_entities",
    "get_pricing_model",
]

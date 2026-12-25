"""Deterministic Liveness & Reachability Analyzer (Zero-LLM Fast Path).

Performs static/structural reachability analysis over the ContextHeap:
1. GC Roots: System prompts, pinned messages, @pin directives, initial user goal.
2. Supersession (Dead Writes & Stale Reads):
   - Re-reading file X marks older read_file(X) results DEAD.
   - Writing/editing file X marks earlier read_file(X) results STALE_READ.
   - Re-running search/list_dir on same query/path marks older results DEAD.
3. Resolved Execution Failures:
   - Passing run of command C marks earlier failing tracebacks of C DEAD.
4. Reference Counting & Aging:
   - Extracts entities (file paths, URLs, identifiers, error types) per object.
   - Counts downstream references in subsequent turns.
   - Unreferenced large tool outputs in Young/Old Gen become EVICTABLE after age limit.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Set, Tuple

from .heap import ContextHeap
from .types import GCConfig, Generation, HeapObject, LivenessState, ToolActionKind

# Regexes for fast entity extraction (zero external NLP dependencies)
_FILE_PATH_RE = re.compile(
    r"(?:[\w.\-]+/)+[\w.\-]+\.[A-Za-z0-9]{1,8}|\b[\w.\-]+\.(?:py|ts|tsx|js|jsx|go|rs|java|cpp|c|h|json|yaml|yml|toml|md|sql|sh|env)\b"
)
_URL_RE = re.compile(r"https?://[^\s\)\]>\"']+")
_PIN_DIRECTIVE_RE = re.compile(r"(?:@pin\b|\[PIN\]|MUST NOT FORGET|CRITICAL CONSTRAINT)", re.IGNORECASE)
_FAIL_INDICATOR_RE = re.compile(
    r"(?:Traceback \(most recent call last\)|AssertionError|FAILED|Error:|exit code [1-9]\d*|Exited with code [1-9]\d*)",
    re.IGNORECASE,
)
_PASS_INDICATOR_RE = re.compile(
    r"(?:\b\d+ passed\b|ALL TESTS PASSED|exit code 0|Exited with code 0|OK \(\d+ tests?\))",
    re.IGNORECASE,
)

# Canonical tool classification tables
_READ_TOOLS = {
    "read_file", "view_file", "cat", "get_file", "open_file", "fetch_url", "get_document",
}
_WRITE_TOOLS = {
    "write_file", "edit_file", "patch_file", "apply_patch", "replace_file_content",
    "multi_replace_file_content", "create_file", "delete_file",
}
_SEARCH_TOOLS = {
    "grep", "grep_search", "search", "find_files", "list_dir", "ls", "glob", "web_search",
    "search_code", "ripgrep",
}
_EXEC_TOOLS = {
    "bash", "run_command", "shell", "exec", "pytest", "run_tests", "terminal",
}
_RECALL_TOOLS = {"context_recall", "gc_recall"}


def classify_tool_action(tool_name: Optional[str]) -> ToolActionKind:
    if not tool_name:
        return ToolActionKind.OTHER
    lower = tool_name.strip().lower()
    if lower in _RECALL_TOOLS:
        return ToolActionKind.RECALL
    if lower in _READ_TOOLS or "read" in lower or "view" in lower or "fetch" in lower:
        return ToolActionKind.READ
    if lower in _WRITE_TOOLS or "write" in lower or "edit" in lower or "patch" in lower:
        return ToolActionKind.WRITE
    if lower in _SEARCH_TOOLS or "search" in lower or "grep" in lower or "list" in lower or "find" in lower:
        return ToolActionKind.SEARCH
    if lower in _EXEC_TOOLS or "test" in lower or "run" in lower or "cmd" in lower or "exec" in lower:
        return ToolActionKind.EXEC
    return ToolActionKind.OTHER


def extract_entities(text: str) -> Set[str]:
    """Extract lightweight referenceable handles (file paths, URLs) from text."""
    if not text:
        return set()
    entities: Set[str] = set()
    for match in _FILE_PATH_RE.findall(text):
        entities.add(match.strip("./").lower())
    for match in _URL_RE.findall(text):
        entities.add(match.rstrip(".,;:").lower())
    return entities


def _extract_resource_from_args(args: Dict[str, Any], action: ToolActionKind) -> Optional[str]:
    """Extract canonical resource key (file path, search query, command base) from tool args."""
    if action in (ToolActionKind.READ, ToolActionKind.WRITE):
        for key in ("path", "file_path", "filename", "file", "target_file", "url"):
            val = args.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip().lstrip("./").lower()
    elif action == ToolActionKind.SEARCH:
        parts = []
        for key in ("query", "pattern", "path", "directory", "dir"):
            val = args.get(key)
            if isinstance(val, str) and val.strip():
                parts.append(f"{key}={val.strip().lower()}")
        if parts:
            return "|".join(parts)
    elif action == ToolActionKind.EXEC:
        for key in ("command", "cmd", "script"):
            val = args.get(key)
            if isinstance(val, str) and val.strip():
                # Normalize command prefix (e.g. "pytest tests/test_auth.py" -> "pytest tests/test_auth.py")
                return " ".join(val.strip().lower().split()[:4])
    return None


def _parse_tool_call_arguments(raw_args: Any) -> Dict[str, Any]:
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str):
        try:
            parsed = json.loads(raw_args)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass
    return {}


class LivenessAnalyzer:
    """Marks every HeapObject with deterministic reachability and liveness status."""

    def __init__(self, config: GCConfig) -> None:
        self.config = config

    def annotate_and_analyze(self, heap: ContextHeap) -> None:
        """Run a full mark phase across the heap (analogous to GC Mark phase)."""
        objects = heap.objects
        if not objects:
            return

        current_turn = max(heap.current_turn, objects[-1].turn_index)

        # Map tool_call_id -> (tool_name, parsed_args) from assistant tool_calls
        call_registry: Dict[str, Tuple[str, Dict[str, Any]]] = {}
        for obj in objects:
            for tc in obj.tool_calls:
                tc_id = tc.get("id")
                fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                name = fn.get("name") or tc.get("name") or ""
                args = _parse_tool_call_arguments(fn.get("arguments") or tc.get("arguments"))
                if tc_id and name:
                    call_registry[str(tc_id)] = (str(name), args)

        # Pass 1: Enrich metadata (entities, tool action, resource key, age, exit status)
        first_user_seen = False
        for obj in objects:
            obj.age_turns = max(0, current_turn - obj.turn_index)

            if obj.is_tombstone:
                obj.liveness = LivenessState.EVICTED
                continue

            obj.entities = extract_entities(obj.content)

            # Link tool response back to its assistant tool_call invocation
            if obj.role == "tool":
                if obj.tool_call_id and obj.tool_call_id in call_registry:
                    reg_name, reg_args = call_registry[obj.tool_call_id]
                    if not obj.tool_name:
                        obj.tool_name = reg_name
                    obj.tool_action = classify_tool_action(obj.tool_name)
                    if not obj.resource_key:
                        obj.resource_key = _extract_resource_from_args(reg_args, obj.tool_action)
                else:
                    obj.tool_action = classify_tool_action(obj.tool_name)

                # Fallback resource extraction from content if args weren't provided
                if not obj.resource_key and obj.entities:
                    obj.resource_key = sorted(obj.entities)[0]
                if obj.resource_key:
                    obj.entities.add(obj.resource_key)

                # Infer exit status for EXEC outputs if not explicitly supplied
                if obj.tool_action == ToolActionKind.EXEC and obj.exit_code is None:
                    if _PASS_INDICATOR_RE.search(obj.content):
                        obj.exit_code = 0
                    elif _FAIL_INDICATOR_RE.search(obj.content):
                        obj.exit_code = 1

            # Identify GC Roots:
            # - Gen 0 objects
            # - Explicitly pinned objects or @pin directives
            # - The very first user task specification
            is_first_user = (obj.role == "user" and not first_user_seen)
            if obj.role == "user":
                first_user_seen = True

            if (
                obj.generation == Generation.GEN0_PINNED
                or obj.pinned
                or is_first_user
                or _PIN_DIRECTIVE_RE.search(obj.content)
            ):
                obj.pinned = True
                obj.liveness = LivenessState.ROOT
                obj.liveness_reason = (
                    "initial_user_goal" if is_first_user else "gc_root_pinned"
                )
            else:
                # Reset non-evicted, non-root objects to LIVE before applying dead rules
                obj.liveness = LivenessState.LIVE
                obj.liveness_reason = "active"

        # Pass 2: Reference counting — count how often later turns reference an object's entities
        for idx, obj in enumerate(objects):
            if obj.is_tombstone or not obj.entities:
                obj.ref_count = 0
                continue
            refs = 0
            last_ref = obj.turn_index
            for later in objects[idx + 1:]:
                if later.is_tombstone:
                    continue
                if obj.entities & later.entities:
                    refs += 1
                    last_ref = max(last_ref, later.turn_index)
            obj.ref_count = refs
            obj.last_referenced_turn = last_ref

        # Pass 3: Deterministic Supersession & Resolved-Failure Rules
        # Track latest READ/WRITE/SEARCH/EXEC indices by resource key
        latest_read: Dict[str, int] = {}
        latest_write: Dict[str, int] = {}
        latest_search: Dict[str, int] = {}
        latest_exec_pass: Dict[str, int] = {}

        for idx, obj in enumerate(objects):
            if obj.is_tombstone or obj.role != "tool" or not obj.resource_key:
                continue
            rk = obj.resource_key
            if obj.tool_action == ToolActionKind.READ:
                latest_read[rk] = idx
            elif obj.tool_action == ToolActionKind.WRITE:
                latest_write[rk] = idx
            elif obj.tool_action == ToolActionKind.SEARCH:
                latest_search[rk] = idx
            elif obj.tool_action == ToolActionKind.EXEC and obj.exit_code == 0:
                latest_exec_pass[rk] = idx

        # Also check assistant tool_calls for WRITE actions even if tool response was tiny/unkeyed
        for idx, obj in enumerate(objects):
            if obj.role != "assistant" or not obj.tool_calls:
                continue
            for tc in obj.tool_calls:
                fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                name = fn.get("name") or tc.get("name") or ""
                action = classify_tool_action(name)
                if action == ToolActionKind.WRITE:
                    args = _parse_tool_call_arguments(fn.get("arguments") or tc.get("arguments"))
                    rk = _extract_resource_from_args(args, action)
                    if rk:
                        latest_write[rk] = max(latest_write.get(rk, -1), idx)

        for idx, obj in enumerate(objects):
            if obj.is_tombstone or obj.liveness == LivenessState.ROOT:
                continue

            # Protect the most recent turns from premature eviction
            if obj.age_turns < self.config.protect_recent_turns:
                # Still mark strictly superseded reads as DEAD if a newer full read is already present
                if (
                    obj.role == "tool"
                    and obj.tool_action == ToolActionKind.READ
                    and obj.resource_key
                    and latest_read.get(obj.resource_key, -1) > idx
                ):
                    obj.liveness = LivenessState.DEAD
                    obj.liveness_reason = f"superseded_read({obj.resource_key})"
                continue

            if obj.role == "tool" and obj.resource_key:
                rk = obj.resource_key
                # Rule 3a: Duplicate / superseded file read
                if obj.tool_action == ToolActionKind.READ:
                    if latest_read.get(rk, -1) > idx:
                        obj.liveness = LivenessState.DEAD
                        obj.liveness_reason = f"superseded_read({rk})"
                        continue
                    if latest_write.get(rk, -1) > idx:
                        obj.liveness = LivenessState.STALE_READ
                        obj.liveness_reason = f"invalidated_by_write({rk})"
                        continue

                # Rule 3b: Superseded search / directory listing
                if obj.tool_action == ToolActionKind.SEARCH:
                    if latest_search.get(rk, -1) > idx:
                        obj.liveness = LivenessState.DEAD
                        obj.liveness_reason = f"superseded_search({rk})"
                        continue

                # Rule 3c: Resolved command / test failure
                if obj.tool_action == ToolActionKind.EXEC:
                    if obj.exit_code is not None and obj.exit_code != 0:
                        if latest_exec_pass.get(rk, -1) > idx:
                            obj.liveness = LivenessState.DEAD
                            obj.liveness_reason = f"resolved_failure({rk})"
                            continue

            # Rule 4: Aged unreferenced large tool output (ephemeral garbage)
            # Protect the LATEST canonical read of any actively edited file (working set)
            # as well as the latest passing test/exec result.
            if (
                obj.role == "tool"
                and obj.tool_action != ToolActionKind.RECALL
                and obj.token_count >= self.config.ephemeral_min_tokens
                and obj.age_turns >= self.config.young_age_evict_turns
            ):
                is_latest_edited_file_read = (
                    obj.tool_action == ToolActionKind.READ
                    and obj.resource_key is not None
                    and obj.resource_key in latest_write
                    and latest_read.get(obj.resource_key) == idx
                )
                is_latest_passing_exec = (
                    obj.tool_action == ToolActionKind.EXEC
                    and obj.exit_code == 0
                    and obj.resource_key is not None
                    and latest_exec_pass.get(obj.resource_key) == idx
                )
                if is_latest_edited_file_read or is_latest_passing_exec:
                    obj.liveness = LivenessState.LIVE
                    obj.liveness_reason = "active_working_set"
                    continue

                turns_since_ref = current_turn - obj.last_referenced_turn
                if turns_since_ref >= self.config.young_age_evict_turns:
                    obj.liveness = LivenessState.EVICTABLE
                    obj.liveness_reason = (
                        f"unreferenced_ephemeral(age={obj.age_turns}, idle={turns_since_ref})"
                    )

"""Realistic multi-turn agent workload traces with ground-truth retention probes."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class AgentStep:
    """Single message allocated during a simulated agent trajectory."""

    turn_index: int
    role: str
    content: str
    pinned: bool = False
    tool_name: Optional[str] = None
    tool_call_id: Optional[str] = None
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)
    resource_key: Optional[str] = None
    exit_code: Optional[int] = None
    output_tokens: int = 220


@dataclass
class RetentionProbe:
    """Ground-truth fact checked at the end of a trajectory."""

    name: str
    needle: str
    must_be_active: bool = True  # True => must exist in active heap; False => active OR recallable


@dataclass
class WorkloadTrace:
    """Complete multi-turn benchmark scenario + retention evaluation probes."""

    name: str
    description: str
    steps: List[AgentStep]
    probes: List[RetentionProbe]


def _make_tool_call(call_id: str, name: str, args: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "id": call_id,
        "type": "function",
        "function": {
            "name": name,
            "arguments": json.dumps(args),
        },
    }


def _pad_code_file(module: str, version: str, marker: str, functions: int = 22) -> str:
    """Generate a realistic Python source file of ~1,600–2,400 tokens."""
    lines = [
        f'"""Module {module} ({version}) — marker: {marker}."""',
        "from __future__ import annotations",
        "import hashlib",
        "import logging",
        "import time",
        "from typing import Any, Dict, List, Optional",
        "",
        f"LOGGER = logging.getLogger('{module}')",
        f"MODULE_VERSION = '{version}'",
        f"VERIFICATION_MARKER = '{marker}'",
        "",
    ]
    for i in range(functions):
        lines.extend(
            [
                f"def handler_{module.replace('/', '_').replace('.', '_')}_{i}(payload: Dict[str, Any], timeout_ms: int = 4500) -> Dict[str, Any]:",
                f'    """Process stage {i} for {module} ({version}) with strict validation."""',
                "    started = time.monotonic()",
                f"    digest = hashlib.sha256(f'{{payload}}:{version}:{i}'.encode()).hexdigest()",
                "    if not payload or timeout_ms <= 0:",
                f"        LOGGER.warning('Invalid input at stage {i} in {module}')",
                "        return {'ok': False, 'stage': " + str(i) + ", 'digest': digest}",
                "    elapsed_ms = (time.monotonic() - started) * 1000.0",
                "    return {",
                "        'ok': True,",
                f"        'stage': {i},",
                f"        'marker': '{marker}',",
                "        'digest': digest[:16],",
                "        'elapsed_ms': round(elapsed_ms, 3),",
                "    }",
                "",
            ]
        )
    return "\n".join(lines)


def _pad_traceback(cmd: str, error_code: str, frames: int = 24) -> str:
    """Generate a verbose failing pytest/CI traceback (~1,100–1,400 tokens)."""
    lines = [
        f"$ {cmd}",
        "============================= test session starts ==============================",
        "platform darwin -- Python 3.11.8, pytest-8.1.1, pluggy-1.4.0",
        "collected 42 items",
        "",
        "tests/test_auth.py .....F..F....",
        "=================================== FAILURES ===================================",
        f"______________________ test_jwt_and_pool_regression [{error_code}] ______________________",
        "",
        "Traceback (most recent call last):",
    ]
    for i in range(frames):
        lines.append(
            f'  File "/workspace/app/src/core/layer_{i}.py", line {40 + i * 7}, in dispatch_frame_{i}'
        )
        lines.append(
            f"    result = self._pipeline[{i}].execute(ctx, retry_budget=3, trace_id='{error_code}_{i}')"
        )
    lines.extend(
        [
            f"AssertionError: Expected verified token under {error_code}, got status=401 (clock skew mismatch)",
            "=========================== short test summary info ============================",
            f"FAILED tests/test_auth.py::test_jwt_and_pool_regression - AssertionError: {error_code}",
            "2 failed, 40 passed in 4.82s",
            "Exited with code 1",
        ]
    )
    return "\n".join(lines)


def _pad_grep_dump(pattern: str, hits: int = 38) -> str:
    lines = [f"Search results for pattern '{pattern}' ({hits} matches):"]
    for i in range(hits):
        lines.append(
            f"src/services/module_{i % 9}.py:{15 + i * 3}: "
            f"def check_{pattern}_{i}(req, header='X-Auth-Token'): return validate_entry(req, slot={i})"
        )
    return "\n".join(lines)


def _pad_doc_page(topic: str, url: str, key_fact: str, paragraphs: int = 18) -> str:
    lines = [
        f"# {topic}",
        f"Source URL: {url}",
        f"Key Finding: {key_fact}",
        "",
    ]
    for i in range(paragraphs):
        lines.append(
            f"Section {i + 1}: Detailed engineering analysis of {topic} covering throughput, "
            f"tail-latency distributions, memory bandwidth saturation, prefix-tree eviction "
            f"policies, and multi-tenant isolation guarantees across production cluster shard #{i}. "
            f"Empirical measurements confirm p99 variance scales super-linearly when cache locality "
            f"drops below 65% under bursty agentic tool-call fan-out workloads."
        )
    return "\n".join(lines)


def build_swe_coding_trace() -> WorkloadTrace:
    """24-turn SWE-bench style debugging & refactoring session with supersession & retries."""
    system_prompt = (
        "You are an autonomous Staff Software Engineer agent working on a production Python "
        "authentication and database service. Follow strict engineering standards: verify every "
        "edit with pytest, keep changes minimal and well-typed, preserve backwards compatibility, "
        "and cite exact file paths and symbols in your final summary.\n\n"
        + "\n".join(
            f"- Policy Rule {i}: Always verify invariants, boundary conditions, logging redaction, "
            f"and deterministic error codes across module tier {i} before committing edits."
            for i in range(1, 28)
        )
    )

    steps: List[AgentStep] = [
        AgentStep(turn_index=0, role="system", content=system_prompt, pinned=True),
        AgentStep(
            turn_index=1,
            role="user",
            content=(
                "Fix the intermittent 401 JWT verification failures and DB pool exhaustion under load. "
                "@pin Hard production invariants: MAX_RETRY_WINDOW=45s, TOKEN_ALG=HS256, DB_POOL_SIZE=16. "
                "Do not change public API signatures."
            ),
            pinned=True,
        ),
    ]

    # Turn 2: Initial directory exploration (ephemeral)
    steps.append(
        AgentStep(
            turn_index=2,
            role="assistant",
            content="Let me search the repository for JWT verification and connection pool handlers.",
            tool_calls=[_make_tool_call("tc_1", "grep_search", {"pattern": "verify_token", "path": "src"})],
        )
    )
    steps.append(
        AgentStep(
            turn_index=2,
            role="tool",
            tool_name="grep_search",
            tool_call_id="tc_1",
            content=_pad_grep_dump("verify_token", hits=42),
        )
    )

    # Turn 3: Read auth/jwt_service.py (v1 — will be superseded later!)
    steps.append(
        AgentStep(
            turn_index=3,
            role="assistant",
            content="Inspecting src/auth/jwt_service.py to check clock skew and HS256 handling.",
            tool_calls=[_make_tool_call("tc_2", "read_file", {"path": "src/auth/jwt_service.py"})],
        )
    )
    steps.append(
        AgentStep(
            turn_index=3,
            role="tool",
            tool_name="read_file",
            tool_call_id="tc_2",
            content=_pad_code_file("src/auth/jwt_service.py", "v1_buggy", "JWT_V1_NO_LEEWAY", functions=24),
        )
    )

    # Turn 4: Read db/pool.py (v1 — will be superseded later!)
    steps.append(
        AgentStep(
            turn_index=4,
            role="assistant",
            content="Now reading src/db/pool.py to diagnose pool exhaustion.",
            tool_calls=[_make_tool_call("tc_3", "read_file", {"path": "src/db/pool.py"})],
        )
    )
    steps.append(
        AgentStep(
            turn_index=4,
            role="tool",
            tool_name="read_file",
            tool_call_id="tc_3",
            content=_pad_code_file("src/db/pool.py", "v1_leaky", "POOL_V1_LEAK", functions=22),
        )
    )

    # Turn 5: Read unrelated legacy docs (ephemeral noise that ages out!)
    steps.append(
        AgentStep(
            turn_index=5,
            role="assistant",
            content="Checking docs/legacy_auth_notes.md to see historical migration decisions.",
            tool_calls=[_make_tool_call("tc_4", "read_file", {"path": "docs/legacy_auth_notes.md"})],
        )
    )
    steps.append(
        AgentStep(
            turn_index=5,
            role="tool",
            tool_name="read_file",
            tool_call_id="tc_4",
            content=_pad_doc_page(
                "Legacy Auth Notes",
                "https://internal.docs/legacy-auth",
                "LEGACY_ARCHIVE_NOTE_2022",
                paragraphs=20,
            ),
        )
    )

    # Turn 6: Run pytest (FAIL #1 — will be resolved later!)
    steps.append(
        AgentStep(
            turn_index=6,
            role="assistant",
            content="Running pytest tests/test_auth.py to reproduce the failure baseline.",
            tool_calls=[_make_tool_call("tc_5", "run_tests", {"command": "pytest tests/test_auth.py"})],
        )
    )
    steps.append(
        AgentStep(
            turn_index=6,
            role="tool",
            tool_name="run_tests",
            tool_call_id="tc_5",
            exit_code=1,
            content=_pad_traceback("pytest tests/test_auth.py", "ERR_EXPIRED_CLOCK_SKEW_904", frames=26),
        )
    )

    # Turn 7: Edit jwt_service.py (invalidates Turn 3 read!)
    steps.append(
        AgentStep(
            turn_index=7,
            role="assistant",
            content="Root cause found: missing leeway window in HS256 check. Patching src/auth/jwt_service.py.",
            tool_calls=[_make_tool_call("tc_6", "edit_file", {"path": "src/auth/jwt_service.py"})],
        )
    )
    steps.append(
        AgentStep(
            turn_index=7,
            role="tool",
            tool_name="edit_file",
            tool_call_id="tc_6",
            content="Successfully patched src/auth/jwt_service.py: added leeway=30s while keeping TOKEN_ALG=HS256.",
        )
    )

    # Turn 8: Re-read jwt_service.py (v2 — supersedes Turn 3!)
    steps.append(
        AgentStep(
            turn_index=8,
            role="assistant",
            content="Verifying updated src/auth/jwt_service.py contents.",
            tool_calls=[_make_tool_call("tc_7", "read_file", {"path": "src/auth/jwt_service.py"})],
        )
    )
    steps.append(
        AgentStep(
            turn_index=8,
            role="tool",
            tool_name="read_file",
            tool_call_id="tc_7",
            content=_pad_code_file("src/auth/jwt_service.py", "v2_partial", "JWT_V2_PARTIAL", functions=22),
        )
    )

    # Turn 9: Run pytest again (FAIL #2 — pool leak still failing)
    steps.append(
        AgentStep(
            turn_index=9,
            role="assistant",
            content="Re-running pytest tests/test_auth.py after JWT leeway fix.",
            tool_calls=[_make_tool_call("tc_8", "run_tests", {"command": "pytest tests/test_auth.py"})],
        )
    )
    steps.append(
        AgentStep(
            turn_index=9,
            role="tool",
            tool_name="run_tests",
            tool_call_id="tc_8",
            exit_code=1,
            content=_pad_traceback("pytest tests/test_auth.py", "ERR_POOL_EXHAUSTED_512", frames=24),
        )
    )

    # Turn 10: Duplicate grep search (supersedes Turn 2!)
    steps.append(
        AgentStep(
            turn_index=10,
            role="assistant",
            content="Re-checking verify_token call sites to ensure connections are released on error paths.",
            tool_calls=[_make_tool_call("tc_9", "grep_search", {"pattern": "verify_token", "path": "src"})],
        )
    )
    steps.append(
        AgentStep(
            turn_index=10,
            role="tool",
            tool_name="grep_search",
            tool_call_id="tc_9",
            content=_pad_grep_dump("verify_token", hits=36),
        )
    )

    # Turn 11: Edit db/pool.py (invalidates Turn 4 read!)
    steps.append(
        AgentStep(
            turn_index=11,
            role="assistant",
            content="Fixing connection release in finally block in src/db/pool.py with DB_POOL_SIZE=16.",
            tool_calls=[_make_tool_call("tc_10", "edit_file", {"path": "src/db/pool.py"})],
        )
    )
    steps.append(
        AgentStep(
            turn_index=11,
            role="tool",
            tool_name="edit_file",
            tool_call_id="tc_10",
            content="Successfully patched src/db/pool.py: added context-manager release and MAX_RETRY_WINDOW=45s backoff.",
        )
    )

    # Turn 12: Re-read db/pool.py (v2 — supersedes Turn 4!)
    steps.append(
        AgentStep(
            turn_index=12,
            role="assistant",
            content="Reading updated src/db/pool.py to verify backoff logic.",
            tool_calls=[_make_tool_call("tc_11", "read_file", {"path": "src/db/pool.py"})],
        )
    )
    steps.append(
        AgentStep(
            turn_index=12,
            role="tool",
            tool_name="read_file",
            tool_call_id="tc_11",
            content=_pad_code_file("src/db/pool.py", "v2_fixed", "POOL_V2_ACQUIRE_BACKOFF_FIXED", functions=20),
        )
    )

    # Turn 13: Run pytest again (FAIL #3 — edge case in middleware)
    steps.append(
        AgentStep(
            turn_index=13,
            role="assistant",
            content="Running pytest tests/test_auth.py to verify pool fix.",
            tool_calls=[_make_tool_call("tc_12", "run_tests", {"command": "pytest tests/test_auth.py"})],
        )
    )
    steps.append(
        AgentStep(
            turn_index=13,
            role="tool",
            tool_name="run_tests",
            tool_call_id="tc_12",
            exit_code=1,
            content=_pad_traceback("pytest tests/test_auth.py", "ERR_REFRESH_RACE_778", frames=22),
        )
    )

    # Turn 14: Inspect unrelated metrics file (ephemeral)
    steps.append(
        AgentStep(
            turn_index=14,
            role="assistant",
            content="Checking src/telemetry/prometheus_exporter.py for any lock contention.",
            tool_calls=[_make_tool_call("tc_13", "read_file", {"path": "src/telemetry/prometheus_exporter.py"})],
        )
    )
    steps.append(
        AgentStep(
            turn_index=14,
            role="tool",
            tool_name="read_file",
            tool_call_id="tc_13",
            content=_pad_code_file("src/telemetry/prometheus_exporter.py", "v1_clean", "PROM_EXPORTER_CLEAN", functions=18),
        )
    )

    # Turn 15: Final edit to jwt_service.py (invalidates Turn 8!)
    steps.append(
        AgentStep(
            turn_index=15,
            role="assistant",
            content="Found the token refresh race condition in src/auth/jwt_service.py. Applying atomic lock fix.",
            tool_calls=[_make_tool_call("tc_14", "edit_file", {"path": "src/auth/jwt_service.py"})],
        )
    )
    steps.append(
        AgentStep(
            turn_index=15,
            role="tool",
            tool_name="edit_file",
            tool_call_id="tc_14",
            content="Successfully patched src/auth/jwt_service.py: added per-subject refresh lock.",
        )
    )

    # Turn 16: Final read of jwt_service.py (v3 — latest canonical version!)
    steps.append(
        AgentStep(
            turn_index=16,
            role="assistant",
            content="Reviewing final src/auth/jwt_service.py implementation.",
            tool_calls=[_make_tool_call("tc_15", "read_file", {"path": "src/auth/jwt_service.py"})],
        )
    )
    steps.append(
        AgentStep(
            turn_index=16,
            role="tool",
            tool_name="read_file",
            tool_call_id="tc_15",
            content=_pad_code_file("src/auth/jwt_service.py", "v3_final", "JWT_V3_ATOMIC_REFRESH_FIXED", functions=18),
        )
    )

    # Turns 17–21: Follow-up verification dialogue & additional checks (simulates sustained turns where KV-cache pays off!)
    steps.append(
        AgentStep(
            turn_index=17,
            role="assistant",
            content="Running pytest tests/test_auth.py to confirm all 42 tests pass.",
            tool_calls=[_make_tool_call("tc_16", "run_tests", {"command": "pytest tests/test_auth.py"})],
        )
    )
    steps.append(
        AgentStep(
            turn_index=17,
            role="tool",
            tool_name="run_tests",
            tool_call_id="tc_16",
            exit_code=0,
            content="42 passed in 2.14s — ALL TESTS PASSED (exit code 0) [FINAL_AUTH_SUITE_GREEN]",
        )
    )

    for extra_turn, topic in [
        (18, "Confirming src/auth/jwt_service.py preserves public signatures and initial algorithm invariant."),
        (19, "Confirming src/db/pool.py respects initial pool capacity and retry window invariants."),
        (20, "Double-checking error handling and structured logging in src/auth/jwt_service.py and src/db/pool.py."),
        (21, "Drafting concise PR description covering the final auth and connection pool patches."),
        (22, "Final sanity check before delivering report to user."),
    ]:
        steps.append(AgentStep(turn_index=extra_turn, role="user", content=f"Check item #{extra_turn}: {topic}"))
        steps.append(
            AgentStep(
                turn_index=extra_turn,
                role="assistant",
                content=f"Verified item #{extra_turn}: {topic} All checks remain green.",
            )
        )

    probes = [
        RetentionProbe("Pinned constraint MAX_RETRY_WINDOW", "MAX_RETRY_WINDOW=45s", must_be_active=True),
        RetentionProbe("Pinned constraint TOKEN_ALG", "TOKEN_ALG=HS256", must_be_active=True),
        RetentionProbe("Pinned constraint DB_POOL_SIZE", "DB_POOL_SIZE=16", must_be_active=True),
        RetentionProbe("Latest jwt_service.py v3", "JWT_V3_ATOMIC_REFRESH_FIXED", must_be_active=True),
        RetentionProbe("Latest db/pool.py v2", "POOL_V2_ACQUIRE_BACKOFF_FIXED", must_be_active=True),
        RetentionProbe("Final passing test run", "FINAL_AUTH_SUITE_GREEN", must_be_active=True),
        RetentionProbe("Cold-recall historical failure", "ERR_EXPIRED_CLOCK_SKEW_904", must_be_active=False),
        RetentionProbe("Cold-recall legacy archive note", "LEGACY_ARCHIVE_NOTE_2022", must_be_active=False),
    ]

    return WorkloadTrace(
        name="swe_coding_agent",
        description="22-turn SWE debugging loop with file re-reads, edits, failing tracebacks, and verification turns",
        steps=steps,
        probes=probes,
    )


def build_flaky_ci_debug_trace() -> WorkloadTrace:
    """20-turn retry-storm debugging loop with repeated CI failures before green build."""
    system_prompt = (
        "You are a CI/CD & Distributed Systems Debugger agent. Diagnose flaky worker scheduler "
        "failures, inspect logs, patch src/worker/scheduler.py, and verify zero flakes.\n"
        + "\n".join(
            f"- Diagnostic Guideline {i}: Inspect race conditions, lock ordering, and timeout jitter in tier {i}."
            for i in range(1, 24)
        )
    )
    steps: List[AgentStep] = [
        AgentStep(turn_index=0, role="system", content=system_prompt, pinned=True),
        AgentStep(
            turn_index=1,
            role="user",
            content="Eliminate the flaky deadlock in src/worker/scheduler.py. @pin SLA: HEARTBEAT_MS=250, MAX_WORKERS=32.",
            pinned=True,
        ),
    ]

    # 5 iterative debug-fail-patch cycles
    for cycle in range(1, 6):
        t_read = cycle * 3 - 1
        t_test = cycle * 3
        t_edit = cycle * 3 + 1

        steps.append(
            AgentStep(
                turn_index=t_read,
                role="assistant",
                content=f"Cycle {cycle}: Reading src/worker/scheduler.py.",
                tool_calls=[_make_tool_call(f"r_{cycle}", "read_file", {"path": "src/worker/scheduler.py"})],
            )
        )
        steps.append(
            AgentStep(
                turn_index=t_read,
                role="tool",
                tool_name="read_file",
                tool_call_id=f"r_{cycle}",
                content=_pad_code_file(
                    "src/worker/scheduler.py",
                    f"rev_{cycle}",
                    f"SCHEDULER_REV_{cycle}_MARKER",
                    functions=18,
                ),
            )
        )

        steps.append(
            AgentStep(
                turn_index=t_test,
                role="assistant",
                content=f"Cycle {cycle}: Running pytest tests/test_scheduler.py.",
                tool_calls=[_make_tool_call(f"t_{cycle}", "run_tests", {"command": "pytest tests/test_scheduler.py"})],
            )
        )
        if cycle < 5:
            steps.append(
                AgentStep(
                    turn_index=t_test,
                    role="tool",
                    tool_name="run_tests",
                    tool_call_id=f"t_{cycle}",
                    exit_code=1,
                    content=_pad_traceback(
                        "pytest tests/test_scheduler.py",
                        f"ERR_SCHED_DEADLOCK_CYCLE_{cycle}",
                        frames=22,
                    ),
                )
            )
            steps.append(
                AgentStep(
                    turn_index=t_edit,
                    role="assistant",
                    content=f"Cycle {cycle}: Patching lock acquisition order in src/worker/scheduler.py.",
                    tool_calls=[_make_tool_call(f"e_{cycle}", "edit_file", {"path": "src/worker/scheduler.py"})],
                )
            )
            steps.append(
                AgentStep(
                    turn_index=t_edit,
                    role="tool",
                    tool_name="edit_file",
                    tool_call_id=f"e_{cycle}",
                    content=f"Patched src/worker/scheduler.py (iteration {cycle}).",
                )
            )
        else:
            steps.append(
                AgentStep(
                    turn_index=t_test,
                    role="tool",
                    tool_name="run_tests",
                    tool_call_id=f"t_{cycle}",
                    exit_code=0,
                    content="80 passed in 3.01s — ALL TESTS PASSED (exit code 0) [SCHEDULER_SUITE_100_GREEN]",
                )
            )

    # Follow-up wrap-up turns (do not repeat pinned SLA values so retention probes test Turn 1 memory!)
    for turn in range(17, 21):
        steps.append(AgentStep(turn_index=turn, role="user", content=f"Follow-up verification #{turn} on src/worker/scheduler.py."))
        steps.append(AgentStep(turn_index=turn, role="assistant", content=f"Confirmed Turn 1 SLA parameters hold in the latest scheduler revision."))

    probes = [
        RetentionProbe("Pinned SLA HEARTBEAT_MS", "HEARTBEAT_MS=250", must_be_active=True),
        RetentionProbe("Pinned SLA MAX_WORKERS", "MAX_WORKERS=32", must_be_active=True),
        RetentionProbe("Final scheduler rev 5", "SCHEDULER_REV_5_MARKER", must_be_active=True),
        RetentionProbe("Final green CI run", "SCHEDULER_SUITE_100_GREEN", must_be_active=True),
        RetentionProbe("Cold-recall cycle 1 failure", "ERR_SCHED_DEADLOCK_CYCLE_1", must_be_active=False),
        RetentionProbe("Cold-recall rev 2 source", "SCHEDULER_REV_2_MARKER", must_be_active=False),
    ]

    return WorkloadTrace(
        name="flaky_ci_debug_loop",
        description="20-turn CI retry storm with 4 failing test runs, 5 file re-reads, and final green pass",
        steps=steps,
        probes=probes,
    )


def build_deep_research_trace() -> WorkloadTrace:
    """18-turn deep-research agent fetching large web pages and synthesizing findings."""
    system_prompt = (
        "You are a Principal Systems Researcher synthesizing distributed inference papers. "
        "Cite exact numbers, latency trade-offs, and paper references.\n"
        + "\n".join(
            f"- Research Standard {i}: Cross-check benchmark hardware, batch size, and quantization details ({i})."
            for i in range(1, 24)
        )
    )
    steps: List[AgentStep] = [
        AgentStep(turn_index=0, role="system", content=system_prompt, pinned=True),
        AgentStep(
            turn_index=1,
            role="user",
            content=(
                "Compare PagedAttention, RadixAttention, and Prefill-Decode Disaggregation for our "
                "serving roadmap. @pin Budget constraint: TARGET_GPU=8xH100, TTFT_SLA_MS=180."
            ),
            pinned=True,
        ),
    ]

    sources = [
        ("PagedAttention vLLM", "https://arxiv.org/abs/2309.06180", "FINDING_PAGED_WASTE_UNDER_4PCT"),
        ("RadixAttention SGLang", "https://arxiv.org/abs/2312.07104", "FINDING_RADIX_5X_THROUGHPUT"),
        ("DistServe Disaggregation", "https://arxiv.org/abs/2401.09670", "FINDING_DISTSERVE_GOODPUT_4X"),
        ("Sarathi Chunked Prefill", "https://arxiv.org/abs/2403.02310", "FINDING_SARATHI_STALL_FREE"),
        ("Mooncake KVCache Pool", "https://arxiv.org/abs/2407.00079", "FINDING_MOONCAKE_DISAGG_POOL"),
        ("FlashAttention-3", "https://arxiv.org/abs/2407.08608", "FINDING_FA3_FP8_TENSOR_CORE"),
    ]

    for idx, (title, url, fact) in enumerate(sources, start=2):
        steps.append(
            AgentStep(
                turn_index=idx,
                role="assistant",
                content=f"Fetching paper {title} from {url}.",
                tool_calls=[_make_tool_call(f"fetch_{idx}", "fetch_url", {"url": url})],
            )
        )
        steps.append(
            AgentStep(
                turn_index=idx,
                role="tool",
                tool_name="fetch_url",
                tool_call_id=f"fetch_{idx}",
                content=_pad_doc_page(title, url, fact, paragraphs=18),
            )
        )
        # Assistant synthesizes key finding into concise prose before moving on
        steps.append(
            AgentStep(
                turn_index=idx + 1 if idx == len(sources) + 1 else idx,
                role="assistant",
                content=f"Key takeaway from {title}: {fact}. Moving to next source.",
            )
        )

    # Sustained synthesis & Q&A turns where old raw HTML/doc dumps are ephemeral
    for turn in range(10, 19):
        steps.append(
            AgentStep(
                turn_index=turn,
                role="user",
                content=f"Refinement question #{turn}: How does this affect our target cluster deployment under our latency budget?",
            )
        )
        steps.append(
            AgentStep(
                turn_index=turn,
                role="assistant",
                content=(
                    f"Analysis #{turn}: Combining our synthesized findings across PagedAttention, "
                    f"RadixAttention, and DistServe satisfies the Turn 1 hardware and latency constraints."
                ),
            )
        )

    probes = [
        RetentionProbe("Pinned target hardware", "TARGET_GPU=8xH100", must_be_active=True),
        RetentionProbe("Pinned TTFT SLA", "TTFT_SLA_MS=180", must_be_active=True),
        RetentionProbe("Synthesized PagedAttention finding", "FINDING_PAGED_WASTE_UNDER_4PCT", must_be_active=True),
        RetentionProbe("Synthesized RadixAttention finding", "FINDING_RADIX_5X_THROUGHPUT", must_be_active=True),
        RetentionProbe("Synthesized DistServe finding", "FINDING_DISTSERVE_GOODPUT_4X", must_be_active=True),
        RetentionProbe("Cold-recall raw Mooncake doc", "FINDING_MOONCAKE_DISAGG_POOL", must_be_active=False),
    ]

    return WorkloadTrace(
        name="deep_research_agent",
        description="18-turn research agent fetching 6 long papers followed by sustained synthesis Q&A",
        steps=steps,
        probes=probes,
    )


def get_all_workloads() -> List[WorkloadTrace]:
    return [
        build_swe_coding_trace(),
        build_flaky_ci_debug_trace(),
        build_deep_research_trace(),
    ]


def get_workload(name: str) -> WorkloadTrace:
    for w in get_all_workloads():
        if w.name == name:
            return w
    valid = ", ".join(w.name for w in get_all_workloads())
    raise ValueError(f"Unknown workload '{name}'. Valid: {valid}")

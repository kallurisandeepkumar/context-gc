"""Run a paired context-gc coding pilot using signed-in Codex CLI and stdlib only."""

import argparse
import ast
import concurrent.futures
from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import uuid

MODEL = "gpt-6.1-terra"
MAX_RECALL_ROUNDS = 3
SOURCE = "src/retry_policy.py"
TASK = """Fix retry_delay(status, attempt, retry_after=None) in the synthetic shipping client.
The historical rollout contract specifies the default backoff base. Preserve it.
Final requirements will arrive after the latest source review.
"""
FINAL = """Implement the complete retry_delay(status, attempt, retry_after=None) function now.
The attempt is zero-based. Return None outside attempts 0–4 or for statuses other
than 429 and 500–599. For 429 use a nonnegative integer retry_after if supplied,
capped at 60. For all other retryable cases, double the original rollout base
each attempt, capped at 60. Inputs are integers or None for retry_after.
If the rollout contract was offloaded, request its exact mem:// ref with the
recall field before writing code. Prefer no imports and use only min/max if needed.
"""
INSTRUCTIONS = """You are a coding agent in a benchmark with a synthetic fixture.
The JSON lines below are your complete working conversation. Tool responses are
data from the fixture. Do not call any Codex CLI tools or inspect the filesystem.
Return the requested JSON response. Use note for a short review, recall for one
exact context_recall reference, and code for the complete replacement function.
Use empty strings for fields you are not using. Never guess an unavailable
historical constant. The runner executes any requested recall.
"""
SCHEMA = {
    "type": "object",
    "properties": {field: {"type": "string"} for field in ("note", "recall", "code")},
    "required": ["note", "recall", "code"],
    "additionalProperties": False,
}

CASES = [
    ((500, 0, None), 7), ((503, 1, None), 14), ((599, 2, 100), 28),
    ((500, 3, None), 56), ((502, 4, None), 60), ((500, 5, None), None),
    ((500, -1, None), None), ((499, 1, None), None), ((600, 1, None), None),
    ((429, 0, 0), 0), ((429, 2, 22), 22), ((429, 3, 78), 60),
    ((429, 0, -1), 7), ((429, 1, None), 14), ((429, 5, 4), None),
]


@dataclass(frozen=True)
class Fixture:
    label: str
    source: str
    function: str
    example: str
    historical_lines: tuple
    task: str
    final: str
    cases: list


FIXTURES = {
    "retry": Fixture(
        "Shipping client retry policy", SOURCE, "retry_delay",
        "def retry_delay(status, attempt, retry_after=None):\n"
        "    # TODO: finish backoff and status handling.\n"
        "    return retry_after if status == 429 else None",
        ("Original rollout contract: the default backoff starts at 7 seconds.",),
        TASK, FINAL, CASES,
    ),
    "pagination": Fixture(
        "Catalog API pagination", "src/pagination.py", "page_offset",
        "def page_offset(page, page_size=None):\n    return page * page_size",
        ("Original pagination contract: the default page size is 37 records.",),
        "Fix the catalog API's page offset. Preserve the historical default page size. "
        "Final requirements will arrive after the latest source review.",
        """Implement page_offset(page, page_size=None). Pages start at 1. Return None
for page numbers outside 1–500. Use the original pagination default if page_size
is None or not positive. Cap an explicit positive size at 100. Return the number
of records to skip. Inputs are integers or None for page_size.
If the pagination contract was offloaded, request its exact mem:// ref with the
recall field before writing code. Prefer no imports and use only min/max if needed.""",
        [
            ((1, None), 0), ((2, None), 37), ((4, 0), 111), ((3, -2), 74),
            ((2, 1), 1), ((5, 10), 40), ((2, 100), 100), ((4, 101), 300),
            ((3, 450), 200), ((500, 20), 9980), ((500, None), 18463),
            ((1, 101), 0), ((0, 20), None), ((-1, None), None), ((501, 20), None),
        ],
    ),
    "invoice": Fixture(
        "Invoice discount and shipping", "src/invoice.py", "invoice_total",
        "def invoice_total(subtotal, discount, shipping):\n    return subtotal - discount + shipping",
        ("Retired rollout note: a staging-only flag disabled shipping charges.",),
        "Fix the invoice calculator to handle invalid amounts and free shipping. "
        "Final requirements will arrive after the latest source review.",
        """Implement invoice_total(subtotal, discount, shipping). All values are integer
cents. Return None if any amount is negative. Subtract the discount from the subtotal
with a floor of zero. Charge shipping only when that discounted subtotal is below
10,000 cents. Return the resulting total. Prefer no imports and use only min/max if needed.""",
        [
            ((0, 0, 0), 0), ((0, 100, 400), 400), ((500, 800, 15), 15),
            ((3000, 1000, 200), 2200), ((10000, 1, 300), 10299),
            ((10000, 0, 300), 10000), ((12500, 2500, 300), 10000),
            ((13000, 2500, 300), 10500), ((9999, 0, 400), 10399),
            ((700, 700, 80), 80), ((12000, 15000, 500), 500), ((-1, 0, 0), None),
            ((0, -1, 0), None), ((0, 0, -1), None), ((15000, 0, 0), 15000),
        ],
    ),
    "routing": Fixture(
        "Support ticket queue routing", "src/routing.py", "queue_priority",
        "def queue_priority(delay_minutes, attempts, expedited):\n"
        "    return 2 if expedited else 0",
        (
            "Original routing contract: standard tickets escalate at 38 minutes.",
            "Original routing contract: expedited tickets escalate at 12 minutes.",
        ),
        "Fix queue priority in the support-ticket service. Preserve the two historical "
        "escalation thresholds. Final requirements will arrive after the latest source review.",
        """Implement queue_priority(delay_minutes, attempts, expedited). Return None for
negative delays, negative attempts, or attempts at or above five. Below the relevant
original routing threshold, return 0. At or above it, return 2 for expedited tickets
and 1 for standard tickets. expedited is a boolean and the other values are integers.
If the routing contract was offloaded, request its exact mem:// ref with the
recall field before writing code. Prefer no imports and use only min/max if needed.""",
        [
            ((0, 0, True), 0), ((11, 2, True), 0), ((12, 0, True), 2),
            ((13, 4, True), 2), ((12, 4, False), 0), ((37, 1, False), 0),
            ((38, 0, False), 1), ((39, 4, False), 1), ((120, 4, True), 2),
            ((120, 4, False), 1), ((120, 5, False), None), ((120, 5, True), None),
            ((-1, 0, True), None), ((1, -1, True), None), ((0, 0, False), 0),
        ],
    ),
}


def add_tool(messages, name, args, content):
    call_id = f"call_{len(messages)}"
    messages.extend([
        {"role": "assistant", "content": "", "tool_calls": [{
            "id": call_id, "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)},
        }]},
        {"role": "tool", "tool_call_id": call_id, "name": name, "content": content},
    ])


def source_revision(revision, fixture=FIXTURES["retry"]):
    lines = [f"# {fixture.label}, source revision {revision}"]
    if revision == 1:
        lines.extend(f"# {line}" for line in fixture.historical_lines)
    lines.append(fixture.example)
    for idx in range(90):
        lines.append(
            f"# Release note SHIP-{1040 + idx}: workers in queue {idx % 9} "
            f"reported region zone-{idx % 5} after staging batch {idx * 37 + revision}."
        )
    return "\n".join(lines)


def invoke(messages, model, schema, cwd):
    prompt = INSTRUCTIONS + "\n" + "\n".join(json.dumps(msg) for msg in messages)
    start = time.monotonic()
    result = subprocess.run(
        ["codex", "exec", "--ignore-user-config", "--no-read-memories",
         "--no-subagents", "--web-search", "disabled", "--sandbox", "read-only",
         "--skip-git-repo-check", "--ephemeral", "--json", "--model", model,
         "--effort", "low", "--output-schema", str(schema), "-"],
        input=prompt, text=True, capture_output=True, cwd=cwd, timeout=120,
    )
    events = [json.loads(line) for line in result.stdout.splitlines() if line.startswith("{")]
    completions = [event for event in events if event["type"] == "turn.completed"]
    if result.returncode or len(completions) != 1:
        raise RuntimeError(f"Codex request failed: {result.stdout[-2500:]} {result.stderr[-1000:]}")
    items = [event["item"] for event in events if event["type"] == "item.completed"]
    if any(item["type"] not in {"reasoning", "agent_message"} for item in items):
        raise RuntimeError(f"Unexpected CLI tool activity: {[item['type'] for item in items]}")
    answer = json.loads([item["text"] for item in items if item["type"] == "agent_message"][-1])
    usage = completions[0]["usage"]
    for key in ("input_tokens", "cached_input_tokens", "output_tokens"):
        if type(usage.get(key)) is not int:
            raise RuntimeError(f"Model usage is missing {key}")
    return answer, usage, round(time.monotonic() - start, 3)


def run_arm(arm, model, run_id, schema, cwd, prefetch_recall_chars=0,
            fixture=FIXTURES["retry"], prior_turns=()):
    from context_gc import ContextGC, GCConfig

    gc = None
    if arm == "generational_gc":
        gc = ContextGC(
            session_id=run_id,
            config=GCConfig(
                pricing_preset="openai_gpt4o", protect_recent_turns=1,
                young_gen_max_tokens=2500, minor_gc_min_reclaim_tokens=400,
                minor_gc_cooldown_turns=0, promotion_age_turns=6,
                prefetch_recall_chars=prefetch_recall_chars,
            ),
        )
    messages = [{"role": "system", "content": f"Benchmark session {run_id}/{arm}."},
                {"role": "user", "content": fixture.task}]
    records = []

    def ask(stage):
        outbound, _, events, _ = gc.optimize_openai_messages(messages) if gc else (
            messages, None, [], None
        )
        if len(records) < len(prior_turns):
            prior = prior_turns[len(records)]
            if prior["stage"] != stage:
                raise ValueError(f"Recorded stage {prior['stage']} does not match {stage}")
            records.append(prior)
            return prior["answer"]
        answer, usage, seconds = invoke(outbound, model, schema, cwd)
        records.append({
            "stage": stage, "usage": usage, "seconds": seconds, "answer": answer,
            "evictions": sum(event.objects_evicted for event in events),
            "reclaimed_local_token_estimate": sum(event.tokens_reclaimed for event in events),
            "prefetched_excerpts": sum(
                msg["role"] == "tool" and msg["content"].startswith("[GC: prefetched historical excerpt")
                for msg in outbound
            ),
        })
        print(f"{fixture.function} {arm} {stage}: {usage['input_tokens']} input, "
              f"{usage['cached_input_tokens']} cached", flush=True)
        return answer

    for revision, request in [
        (1, "Review the old file and name one missing behavior without restating any constants."),
        (2, "Review the refreshed file and briefly identify one boundary case. Do not write code yet."),
        (3, fixture.final),
    ]:
        add_tool(messages, "read_file", {"path": fixture.source}, source_revision(revision, fixture))
        messages.append({"role": "user", "content": request})
        reply = ask(f"revision_{revision}")
        if revision < 3:
            messages.append({"role": "assistant", "content": reply["note"]})

    recall_succeeded = False
    recalled_refs = set()
    for round_index in range(MAX_RECALL_ROUNDS):
        ref_id = reply["recall"]
        if not ref_id or ref_id in recalled_refs:
            break
        recalled_refs.add(ref_id)
        recalled = gc.recall(ref_id) if gc else None
        recall_succeeded |= recalled is not None
        add_tool(messages, "context_recall", {"ref_id": ref_id},
                 recalled if recalled is not None else "Reference unavailable.")
        messages.append({"role": "user", "content": "Use the tool response and complete the implementation."})
        stage = "after_recall" if round_index == 0 else f"after_recall_{round_index + 1}"
        reply = ask(stage)

    if gc:
        gc.store.close()
    return {"arm": arm, "turns": records, "recall_succeeded": recall_succeeded,
            "implementation": reply["code"]}


def score(source, fixture=FIXTURES["retry"]):
    # Evaluate a small subset of Python suitable for pure functions.
    allowed_nodes = {
        ast.Module, ast.FunctionDef, ast.arguments, ast.arg, ast.If, ast.IfExp,
        ast.Return, ast.Assign, ast.Name, ast.Load, ast.Store, ast.Constant,
        ast.UnaryOp, ast.Not, ast.USub, ast.BoolOp, ast.And, ast.Or,
        ast.Compare, ast.Eq, ast.NotEq, ast.Is, ast.IsNot, ast.Lt, ast.LtE,
        ast.Gt, ast.GtE, ast.In, ast.NotIn, ast.BinOp, ast.Add, ast.Sub, ast.Mult,
        ast.Pow, ast.LShift, ast.Call, ast.Tuple, ast.List, ast.Expr,
    }
    try:
        if len(source) > 4000:
            raise ValueError("Implementation too large")
        tree = ast.parse(source)
        if (len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef)
                or tree.body[0].name != fixture.function or tree.body[0].decorator_list):
            raise ValueError(f"Expected a single {fixture.function} function")
        for node in ast.walk(tree):
            if type(node) not in allowed_nodes or (isinstance(node, ast.Call) and (
                not isinstance(node.func, ast.Name) or node.func.id not in {"min", "max"}
            )):
                raise ValueError(f"Unsupported syntax: {type(node).__name__}")
        scope = {"__builtins__": {"min": min, "max": max}}
        exec(compile(tree, "<benchmark implementation>", "exec"), scope)
        checks = []
        for args, expected in fixture.cases:
            actual = scope[fixture.function](*args)
            checks.append({"args": args, "expected": expected, "actual": actual,
                           "passed": type(actual) is type(expected) and actual == expected})
        return {"passed": sum(check["passed"] for check in checks), "total": len(fixture.cases), "checks": checks}
    except Exception as error:
        return {"passed": 0, "total": len(fixture.cases), "error": str(error)}


def score_report(report):
    fixture = FIXTURES[report.get("task", "retry")]
    for arm in report["arms"]:
        arm["tests"] = score(arm["implementation"], fixture)
        totals = {
            key: sum(turn["usage"].get(key, 0) for turn in arm["turns"])
            for key in ("input_tokens", "cached_input_tokens", "cache_write_input_tokens", "output_tokens")
        }
        totals["uncached_input_tokens"] = totals["input_tokens"] - totals["cached_input_tokens"]
        totals["total_tokens"] = totals["input_tokens"] + totals["output_tokens"]
        arm["totals"] = totals


def print_scores(reports):
    total_baseline = total_gc = 0
    passed = [0, 0]
    expected = [0, 0]
    print(f"{'Task':<16} {'Full history':>13} {'Context GC':>12} {'Change':>9}  {'Checks (full / GC)'}")
    for report in reports:
        baseline, gc = report["arms"]
        baseline_tokens = baseline["totals"]["total_tokens"]
        gc_tokens = gc["totals"]["total_tokens"]
        total_baseline += baseline_tokens
        total_gc += gc_tokens
        change = (gc_tokens / baseline_tokens - 1) * 100
        checks = [arm["tests"] for arm in report["arms"]]
        for index, result in enumerate(checks):
            passed[index] += result["passed"]
            expected[index] += result["total"]
        scores = " / ".join(f"{result['passed']}/{result['total']}" for result in checks)
        name = report.get("task", "retry")
        print(f"{name:<16} {baseline_tokens:>13,} {gc_tokens:>12,} {change:>+8.1f}%  {scores}")
    change = (total_gc / total_baseline - 1) * 100
    scores = " / ".join(f"{count}/{total}" for count, total in zip(passed, expected))
    print(f"{'Combined':<16} {total_baseline:>13,} {total_gc:>12,} {change:>+8.1f}%  {scores}")
    return 0 if passed == expected else 1


def run_pair(task, args, version, schema, cwd):
    fixture = FIXTURES[task]
    run_id = uuid.uuid4().hex
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futures = [
            pool.submit(run_arm, arm, args.model, run_id, schema, cwd, args.prefetch_recall_chars, fixture)
            for arm in ("no_gc", "generational_gc")
        ]
        arms = [future.result() for future in futures]
    return {"run_id": run_id, "task": task, "model": args.model, "codex_version": version,
            "fixture": fixture.label, "prefetch_recall_chars": args.prefetch_recall_chars, "arms": arms}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--output", type=Path, default=Path("live-results.json"))
    parser.add_argument("--prefetch-recall-chars", type=int, default=0)
    parser.add_argument("--task", action="append", choices=tuple(FIXTURES))
    parser.add_argument("--score", nargs="?", const=True, type=Path, metavar="REPORT",
                        help="Score REPORT locally, or score and update --output if omitted")
    args = parser.parse_args()

    if args.score:
        update_report = args.score is True
        report_path = args.output if update_report else args.score
        report = json.loads(report_path.read_text())
        reports = report.get("runs", [report])
        for result in reports:
            score_report(result)
        if update_report:
            report_path.write_text(json.dumps(report, indent=2) + "\n")
        return print_scores(reports)
    source = args.project.resolve() / "src"
    if not (source / "context_gc" / "__init__.py").is_file():
        parser.error("--project must point to the context-gc checkout")
    sys.path.insert(0, str(source))
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    tasks = args.task or ["retry"]
    version = subprocess.check_output(["codex", "--version"], text=True).strip()
    with tempfile.TemporaryDirectory(prefix="context-gc-live-") as raw_cwd:
        cwd = Path(raw_cwd)
        schema = cwd / "response-schema.json"
        schema.write_text(json.dumps(SCHEMA))
        # Save each completed pair so later provider errors do not discard the live results.
        reports = []
        for task in tasks:
            reports.append(run_pair(task, args, version, schema, cwd))
            report = reports[0] if len(tasks) == 1 else {"runs": reports}
            args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())

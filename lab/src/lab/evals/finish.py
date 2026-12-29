"""Turns an ended plan into the run records the site takes: every graded attempt, the score, and an averaged telemetry log.

Everything is worked out again from the event log and the raw files each time, so running it twice changes nothing.
"""

import json
import statistics
from collections.abc import Iterator, Sequence
from itertools import groupby
from pathlib import Path

from lab.schema import SCHEMA_VERSION, EvalResult, TaskAttempt
from lab.store import RunDir
from lab.evals import state
from lab.evals.benches import BENCHES
from lab.evals.position import Position, Step
from lab.evals.records import Event, Graded, Plan, Task
from lab.evals.report import shared_tasks
from lab.telemetry import THROTTLE_BITS

TELEMETRY_KEYS = ("power_w", "vram_mb", "temp_c", "util")
#: Runs take hours, and a task switches the card between idle and full power, so the site gets the mean of each stretch.
TELEMETRY_EVERY_S = 300


class NotFinished(RuntimeError):
    pass


def finish(plan: Plan, events: Sequence[Event], home: Path) -> list[RunDir]:
    """Complete the run record of every model that finished. Publishing stays a separate step."""
    position = Position(plan, events)
    if position.ended is None:
        raise NotFinished(f"plan {plan.name} has not ended")
    needed = BENCHES[plan.bench].MIN_SHARED_TASKS
    if (n := len(shared_tasks(position, range(1, plan.rounds + 1)))) < needed:
        raise NotFinished(f"plan {plan.name} has {n} shared tasks, and it takes {needed} to publish")
    return [_finish_run(plan, position, ref, home) for ref in position.ranked]


def _finish_run(plan: Plan, position: Position, ref: str, home: Path) -> RunDir:
    rd = RunDir(state.run_link(home, ref).resolve())
    bundle = rd.load()
    bundle.schema_version = SCHEMA_VERSION
    bundle.attempts = [
        _attempt(task, n, graded)
        for n in range(1, plan.rounds + 1)
        for task in plan.suite.tasks
        if (graded := position.attempts[Step(n, ref), task.id].graded)
    ]
    by_task: dict[str, list[bool]] = {}
    for a in bundle.attempts:
        by_task.setdefault(a.task, []).append(a.passed)
    bench = BENCHES[plan.bench]
    bundle.eval_results = [EvalResult(
        task=plan.suite.key, metric=bench.METRIC, value=statistics.fmean(map(statistics.fmean, by_task.values())),
        harness=bench.HARNESS, harness_version=bundle.run.raw["versions"][bench.HARNESS], subset_id=f"{plan.suite.key}:{plan.suite.commit[:9]}",
        n_tasks=len(by_task), attempts_per_task=plan.rounds,
    )]
    samples = list(_samples(rd.raw / "telemetry.jsonl"))
    throttled = [bool(int(s["reasons"]) & THROTTLE_BITS) for s in samples]
    bundle.run.throttled = any(throttled)
    bundle.run.raw["throttled_share"] = round(statistics.fmean(throttled), 4)
    bundle.run.raw["sampling"] = bundle.run.raw["props"]["sampling"]
    bundle.run.telemetry = _averaged(samples)
    bundle.run.duration_s = samples[-1]["t"]
    bundle.run.status = "ok"
    rd.save(bundle)
    return rd


def _attempt(task: Task, n: int, g: Graded) -> TaskAttempt:
    return TaskAttempt(
        task=task.id, category=task.category, difficulty=task.difficulty, round=n, passed=g.passed, timed_out=g.timed_out,
        error=None if g.timed_out else g.error_type, work_s=g.work_s, grade_s=g.grade_s, turns=g.turns, summaries=g.summaries, gpu_j=g.gpu_j,
        prompt_tokens=g.usage.prompt_tokens, cached_tokens=g.usage.cached_tokens, completion_tokens=g.usage.completion_tokens,
        reasoning_tokens=g.usage.reasoning_tokens, request_s=g.usage.request_s, cap_hits=g.usage.cap_hits,
    )


def _samples(path: Path) -> Iterator[dict[str, float]]:
    """Every sample, with `t` going on from one round to the next. In the file it starts again with each server session."""
    before = last = 0.0
    with open(path) as f:
        for line in f:
            sample = json.loads(line)
            if sample["t"] < last:
                before += last
            last = sample["t"]
            yield sample | {"t": before + last}


def _averaged(samples: list[dict[str, float]]) -> list[dict[str, float]]:
    stretches = groupby(samples, key=lambda s: int(s["t"] // TELEMETRY_EVERY_S))
    return [{"t": float(n * TELEMETRY_EVERY_S), **{k: round(statistics.fmean(s[k] for s in stretch), 1) for k in TELEMETRY_KEYS}}
            for n, group in stretches if (stretch := list(group))]

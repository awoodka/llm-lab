"""What a plan's log says so far: the ranking, and where the queue stands. Both read the plan and the events only."""

import statistics
from collections import Counter, defaultdict
from collections.abc import Sequence
from datetime import UTC, datetime

from lab.tbench.position import Position, RunTask, Step
from lab.tbench.records import Event, Graded, Plan, TryEnded, TryStarted

#: Fewer shared tasks than this is not the benchmark any more.
MIN_SHARED_TASKS = 38
#: 95% over the three pairs that three models make.
CONFIDENCE = 0.983


def beats(a: Sequence[float], b: Sequence[float]) -> bool:
    """Whether `a` is clearly better than `b`, task by task: resampling the tasks, the interval of the difference stays above 0.

    The chances are worked out exactly, one drawn task at a time, so no random seed decides a close call. The site does
    the same in web/src/scoring.ts.
    """
    if not a:
        return False
    diffs = Counter(round(x - y, 6) for x, y in zip(a, b, strict=True))
    sums = {0.0: 1.0}
    for _ in a:
        drawn: defaultdict[float, float] = defaultdict(float)
        for total, chance in sums.items():
            for diff, n in diffs.items():
                drawn[round(total + diff, 6)] += chance * n / len(a)
        sums = drawn
    return sum(chance for total, chance in sums.items() if total <= 0) < (1 - CONFIDENCE) / 2


def shared_tasks(position: Position) -> list[str]:
    """The tasks that every model still in the ranking has graded in every round."""
    ranked = [ref for ref in position.plan.refs if ref not in position.failed]
    rounds = range(1, position.plan.rounds + 1)
    return [t.id for t in position.plan.suite.tasks
            if ranked and all(position.attempts[Step(n, ref), t.id].graded for ref in ranked for n in rounds)]


def report_text(plan: Plan, events: Sequence[Event]) -> str:
    """The ranking. Only rounds that every ranked model completed count, and only tasks that all of them have graded in those."""
    position = Position(plan, events)
    ranked = [ref for ref in plan.refs if ref not in position.failed]
    n_tasks = len(plan.suite.tasks)
    rounds = [n for n in range(1, plan.rounds + 1) if ranked and all(position.done_in(Step(n, ref)) == n_tasks for ref in ranked)]
    counted: dict[str, dict[str, list[Graded | None]]] = {
        ref: {t.id: [position.attempts[Step(n, ref), t.id].graded for n in rounds] for t in plan.suite.tasks} for ref in ranked}
    shared = [t.id for t in plan.suite.tasks if rounds and all(all(counted[ref][t.id]) for ref in ranked)]
    scores = {ref: [statistics.fmean(g.passed for g in counted[ref][t] if g) for t in shared] for ref in ranked}
    rank = {ref: 1 + sum(beats(scores[other], scores[ref]) for other in ranked if other != ref) for ref in ranked}

    lines = [f"{plan.suite.key}, plan {plan.name}: {len(rounds)} of {plan.rounds} rounds complete, {len(shared)} of {n_tasks} tasks shared", ""]
    rows = [("rank", "model", "solved", "", "timeouts", "min/task")]
    for ref in sorted(ranked, key=lambda r: (rank[r], -sum(scores[r]))) if shared else []:
        tries = [g for t in shared for g in counted[ref][t] if g]
        rows.append((str(rank[ref]), ref, f"{sum(scores[ref]):g} of {len(shared)}", f"{statistics.fmean(scores[ref]):.0%}",
                     f"{sum(g.timed_out for g in tries)} of {len(tries)}", f"{statistics.median(g.work_s for g in tries) / 60:.1f}"))
    if not shared:
        rows += [("", ref, "no complete round yet" if not rounds else "no shared task", "", "", "") for ref in ranked]
    rows += [("-", ref, "did not finish", "", "", "") for ref in position.failed]
    lines += _table(rows)

    if position.ended is None:
        lines += ["", "The queue has not ended, so this can still change."]
    if len(shared) < MIN_SHARED_TASKS:
        lines += ["", f"Not publishable: {len(shared)} shared tasks, and it takes {MIN_SHARED_TASKS}."]
    if dropped := [f"{t.id} ({', '.join(ref for ref in ranked if not all(counted[ref][t.id]))})"
                   for t in plan.suite.tasks if rounds and t.id not in shared]:
        lines += ["", f"Left out for every model, because these could not grade them: {', '.join(dropped)}"]
    return "\n".join(lines)


def status_text(plan: Plan, events: Sequence[Event], pid: int | None) -> str:
    """Where the queue stands. `pid` is the process that runs it, or None."""
    position = Position(plan, events)
    if position.ended:
        state = f"ended ({position.ended.reason}{', ' + position.ended.detail if position.ended.detail else ''})"
    else:
        state = f"running (pid {pid})" if pid else "not running, and not finished"
    lines = [f"plan {plan.name}: {state}"]
    last = next((e for e in reversed(events) if isinstance(e, TryStarted | TryEnded)), None)
    if isinstance(last, TryStarted) and pid:
        lines.append(f"now: {last.ref} round {last.round}, {last.task}, try {last.try_n}, for {_minutes_since(last.at)} min")
    elif last:
        lines.append(f"last try: {last.ref} round {last.round}, {last.task}, {_minutes_since(last.at)} min ago")
    if isinstance(todo := position.next, RunTask) and not (isinstance(last, TryStarted) and pid):
        lines.append(f"next: {todo.step.ref} round {todo.step.round}, {todo.task.id}, try {todo.try_n}")
    rows = [("round", "model", "done", "solved", "excluded", "")]
    for step in position.steps:
        attempts = [position.attempts[step, t.id] for t in plan.suite.tasks]
        strikes = position.health[step.ref].strikes
        rows.append((str(step.round), step.ref, f"{position.done_in(step)} of {len(attempts)}", str(sum(bool(a.graded and a.graded.passed) for a in attempts)),
                     str(sum(a.excluded for a in attempts)), f"{strikes} strike" if strikes else ""))
    rows += [("-", ref, "did not finish", "", "", "") for ref in position.failed]
    return "\n".join([*lines, "", *_table(rows)])


def _minutes_since(at: str) -> int:
    return int((datetime.now(UTC) - datetime.fromisoformat(at)).total_seconds() // 60)


def _table(rows: list[tuple[str, ...]]) -> list[str]:
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    return ["  ".join(cell.ljust(width) for cell, width in zip(row, widths, strict=True)).rstrip() for row in rows]

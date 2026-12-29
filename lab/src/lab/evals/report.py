"""What a plan's log says so far: the ranking, and where the queue stands. Both read the plan and the events only."""

import statistics
from collections import Counter, defaultdict
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta

from lab.evals.benches import BENCHES
from lab.evals.position import Position, RunTask, Step
from lab.evals.records import Event, Graded, Plan, TryEnded, TryStarted

#: 95% over the three pairs that three models make.
CONFIDENCE = 0.983
#: Above these a trial stops the queue. A score mostly made by the limit is not the model's, and a run this long is
#: worth a second look.
TRIAL_MAX_SHARE = 0.5
TRIAL_MAX_HOURS = 48.0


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


def shared_tasks(position: Position, rounds: Sequence[int]) -> list[str]:
    """The tasks that every ranked model has graded in each of `rounds`."""
    steps = [Step(n, ref) for n in rounds for ref in position.ranked]
    return [t.id for t in position.plan.suite.tasks if steps and all(position.attempts[step, t.id].graded for step in steps)]


def _graded_in(position: Position, step: Step) -> list[Graded]:
    return [g for t in position.plan.suite.tasks if (g := position.attempts[step, t.id].graded)]


def hours(position: Position, *, left: bool) -> float | None:
    """How long the queue still takes, or takes altogether, if each model goes on at its average so far. None while a
    model has no graded task to go by. Boots and waits come on top."""
    total = 0.0
    for step in position.steps:
        seconds = [g.work_s + g.grade_s for n in range(1, position.plan.rounds + 1) for g in _graded_in(position, Step(n, step.ref))]
        tasks = len(position.plan.suite.tasks) - (position.done_in(step) if left else 0)
        if tasks and not seconds:
            return None
        total += tasks * statistics.fmean(seconds) if tasks else 0
    return total / 3600


def trial_problems(position: Position) -> list[str]:
    """Why the rest should not run before someone has looked."""
    problems = [f"{ref} did not finish" for ref in position.failed]
    for ref in position.ranked:
        attempts = {t.id: position.attempts[Step(1, ref), t.id] for t in position.trial_tasks}
        problems += [f"{ref} has no result for {task}" for task, a in attempts.items() if a.excluded]
        graded = [a.graded for a in attempts.values() if a.graded]
        for what, n in (("used up the limit", sum(g.timed_out for g in graded)), ("ended in an error", sum(g.error_type is not None for g in graded))):
            if graded and n / len(graded) > TRIAL_MAX_SHARE:
                problems.append(f"{ref}: {n} of {len(graded)} {what}")
    if (total := hours(position, left=False)) is not None and total > TRIAL_MAX_HOURS:
        problems.append(f"the whole run would take {total:.0f} hours, and the limit is {TRIAL_MAX_HOURS:.0f}")
    return problems


def report_text(plan: Plan, events: Sequence[Event]) -> str:
    """The ranking. Only rounds that every ranked model completed count, and only tasks that all of them have graded in those."""
    position = Position(plan, events)
    ranked = position.ranked
    n_tasks = len(plan.suite.tasks)
    rounds = [n for n in range(1, plan.rounds + 1) if ranked and all(position.done_in(Step(n, ref)) == n_tasks for ref in ranked)]
    shared = shared_tasks(position, rounds)

    def graded(ref: str, task: str) -> list[Graded | None]:
        return [position.attempts[Step(n, ref), task].graded for n in rounds]

    scores = {ref: [statistics.fmean(g.passed for g in graded(ref, t) if g) for t in shared] for ref in ranked}
    rank = {ref: 1 + sum(beats(scores[other], scores[ref]) for other in ranked if other != ref) for ref in ranked}

    lines = [f"{plan.suite.key}, plan {plan.name}: {len(rounds)} of {plan.rounds} rounds complete, {len(shared)} of {n_tasks} tasks shared", ""]
    rows = [("rank", "model", "solved", "", "timeouts", "min/task")]
    for ref in sorted(ranked, key=lambda r: (rank[r], -sum(scores[r]))) if shared else []:
        tries = [g for t in shared for g in graded(ref, t) if g]
        rows.append((str(rank[ref]), ref, f"{sum(scores[ref]):g} of {len(shared)}", f"{statistics.fmean(scores[ref]):.0%}",
                     f"{sum(g.timed_out for g in tries)} of {len(tries)}", f"{statistics.median(g.work_s for g in tries) / 60:.1f}"))
    if not shared:
        rows += [("", ref, "no complete round yet" if not rounds else "no shared task", "", "", "") for ref in ranked]
    rows += [("-", ref, "did not finish", "", "", "") for ref in position.failed]
    lines += _table(rows)

    if position.ended is None:
        lines += ["", "The queue has not ended, so this can still change."]
    if len(shared) < (needed := BENCHES[plan.bench].MIN_SHARED_TASKS):
        lines += ["", f"Not publishable: {len(shared)} shared tasks, and it takes {needed}."]
    if dropped := [f"{t.id} ({', '.join(ref for ref in ranked if not all(graded(ref, t.id)))})"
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
    if position.ended is None and (left := hours(position, left=True)) is not None:
        lines.append(f"left: about {left:.1f} h, so until {datetime.now().astimezone() + timedelta(hours=left):%a %H:%M}")
    if plan.trial:
        lines.append(f"trial: {'passed' if position.trial_passed else f'the first {plan.trial} tasks of each model come first'}")
    rows = [("round", "model", "done", "solved", "at the limit", "errors", "retries", "excluded", "min/task", "")]
    for step in position.steps:
        attempts = [position.attempts[step, t.id] for t in plan.suite.tasks]
        graded = _graded_in(position, step)
        strikes = position.health[step.ref].strikes
        rows.append((str(step.round), step.ref, f"{position.done_in(step)} of {len(attempts)}", str(sum(g.passed for g in graded)),
                     str(sum(g.timed_out for g in graded)), str(sum(g.error_type is not None for g in graded)),
                     str(sum(a.setup_failures for a in attempts)), str(sum(a.excluded for a in attempts)), f"{statistics.fmean(g.work_s for g in graded) / 60:.1f}" if graded else "",
                     f"{strikes} strike" if strikes else ""))
    rows += [("-", ref, "did not finish", *[""] * 7) for ref in position.failed]
    return "\n".join([*lines, "", *_table(rows)])


def _minutes_since(at: str) -> int:
    return int((datetime.now(UTC) - datetime.fromisoformat(at)).total_seconds() // 60)


def _table(rows: list[tuple[str, ...]]) -> list[str]:
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    return ["  ".join(cell.ljust(width) for cell, width in zip(row, widths, strict=True)).rstrip() for row in rows]

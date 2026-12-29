"""The counting rules: when an attempt is over, what a strike does, and that every history ends."""

import random

import pytest

from lab.evals.position import Finished, Position, RunTask, Step, TrialOver
from lab.evals.records import (
    BootFailed,
    Event,
    Graded,
    Plan,
    QueueEnded,
    Reopened,
    SetupFailed,
    Suite,
    TaskSpec,
    TrialPassed,
    TryEnded,
    TryStarted,
    Usage,
)

AT = "2026-12-25T00:00:00Z"
PASS = Graded(passed=True, work_s=60, grade_s=5, usage=Usage())


def plan(refs: str = "abc", tasks: int = 4, rounds: int = 2) -> Plan:
    specs = tuple(TaskSpec(id=f"t{n}", category="x", difficulty="easy", agent_timeout_s=900, verifier_timeout_s=900, image="i", digest="d")
                  for n in range(1, tasks + 1))
    return Plan(name="p", refs=tuple(refs), rounds=rounds, suite=Suite(key="s", commit="c", dropped={}, tasks=specs))


class Log:
    """A queue that does what it is told: each call answers `next` with one outcome."""

    def __init__(self, plan: Plan):
        self.plan = plan
        self.events: list[Event] = []

    @property
    def next(self):
        return Position(self.plan, self.events).next

    def boot_fails(self) -> None:
        self.events.append(BootFailed(at=AT, ref=self.next.step.ref, error_type="ServerExited"))

    def try_ends(self, outcome: Graded | str | None) -> tuple[str, int, str, int]:
        """`outcome` is a cause for a setup failure, or None for a try that a crash left without an end."""
        (n, ref), task, try_n = self.next
        which = dict(at=AT, ref=ref, round=n, task=task.id, try_n=try_n)
        self.events.append(TryStarted(**which))
        if outcome is not None:
            result = SetupFailed(cause=outcome) if isinstance(outcome, str) else outcome
            self.events.append(TryEnded(**which, trial="x", outcome=result))
        return ref, n, task.id, try_n


def steps_run(log: Log) -> list[tuple[str, int]]:
    """Runs the rest without trouble and returns the (model, round) of each step in the order they came."""
    seen = []
    while isinstance(log.next, RunTask):
        ref, n, _, _ = log.try_ends(PASS)
        if (ref, n) not in seen[-1:]:
            seen.append((ref, n))
    return seen


def test_every_model_runs_round_one_before_round_two_with_tasks_in_suite_order():
    log = Log(plan("ab", tasks=2))
    assert [log.try_ends(PASS) for _ in range(8)] == [(ref, n, t, 1) for n in (1, 2) for ref in "ab" for t in ("t1", "t2")]
    assert log.next == Finished()


@pytest.mark.parametrize("cause", ["environment", "grading", "stuck", "model_server"])
def test_three_setup_failures_exclude_an_attempt_and_the_queue_moves_on(cause):
    log = Log(plan("a", tasks=3))
    ran = [log.try_ends(outcome)[2:] for outcome in (cause, PASS, PASS, cause, cause)]
    assert ran == [("t1", 1), ("t2", 1), ("t3", 1), ("t1", 2), ("t1", 3)], "a task that failed waits for the others"
    assert log.next.step == Step(2, "a")
    assert Position(log.plan, log.events).attempts[Step(1, "a"), "t1"].excluded
    assert not Position(log.plan, log.events).attempts[Step(2, "a"), "t1"].done, "round 2 tries it afresh"


def test_interrupted_tries_do_not_count_toward_the_three_but_five_of_any_kind_is_the_end():
    log = Log(plan("a", tasks=1))
    for outcome in (None, "environment", "interrupted", "environment"):
        log.try_ends(outcome)
    assert log.next.step == Step(1, "a"), "two failures and two interruptions"
    log.try_ends(None)
    assert log.next.step == Step(2, "a")


def test_an_interrupted_task_is_the_next_one_again():
    log = Log(plan("a", tasks=3))
    assert [log.try_ends(outcome)[2:] for outcome in (PASS, None, PASS, PASS)] == [("t1", 1), ("t2", 1), ("t2", 2), ("t3", 1)]


def test_a_failed_try_then_a_grade_settles_the_attempt():
    log = Log(plan("a", tasks=1))
    log.try_ends("stuck")
    log.try_ends(PASS)
    attempt = Position(log.plan, log.events).attempts[Step(1, "a"), "t1"]
    assert attempt.graded == PASS and not attempt.excluded and log.next.step == Step(2, "a")


def test_two_boot_failures_in_a_row_send_a_model_to_the_back_and_two_more_drop_it():
    log = Log(plan("abc", tasks=1))
    log.boot_fails()
    assert log.next.step == Step(1, "a"), "once can be bad luck"
    log.boot_fails()
    assert log.next.step == Step(1, "b")
    for _ in range(4):
        log.try_ends(PASS)
    assert log.next.step == Step(1, "a"), "after both rounds of the others"
    log.boot_fails()
    log.boot_fails()
    assert log.next == Finished()
    assert Position(log.plan, log.events).failed == ["a"]


def test_a_boot_that_worked_in_between_breaks_the_row():
    log = Log(plan("ab"))
    for _ in range(4):
        log.boot_fails()
        log.try_ends(PASS)
    assert Position(log.plan, log.events).health["a"].strikes == 0


def test_three_different_tasks_in_a_row_that_crash_the_server_are_a_strike():
    log = Log(plan("ab"))
    ran = [log.try_ends("model_server")[2] for _ in range(3)]
    assert ran == ["t1", "t2", "t3"]
    assert log.next.step == Step(1, "b")
    assert not any(a.excluded for a in Position(log.plan, log.events).attempts.values()), "no task is lost for it"
    assert steps_run(log) == [("b", 1), ("b", 2), ("a", 1), ("a", 2)]


@pytest.mark.parametrize("between", [PASS, "environment"])
def test_a_task_that_ended_otherwise_breaks_the_row_of_crashes(between):
    log = Log(plan("ab", tasks=5))
    for outcome in ("model_server", "model_server", between, "model_server", "model_server"):
        log.try_ends(outcome)
    assert log.next.step == Step(1, "a"), "two tasks crashed it before t3 and two after, so no strike"


@pytest.mark.parametrize("n", [3, 4])
def test_a_few_tasks_that_always_crash_the_server_cost_those_tasks_and_not_the_model(n):
    log = Log(plan("ab", tasks=10))
    crashing = {f"t{2 * i}" for i in range(1, n + 1)}  # with a pass between them, until only they are left
    while isinstance(todo := log.next, RunTask):
        log.try_ends("model_server" if todo.step.ref == "a" and todo.task.id in crashing else PASS)
    position = Position(log.plan, log.events)
    assert position.failed == [] and position.health["a"].strikes == 0
    assert {(step, task) for (step, task), a in position.attempts.items() if a.excluded} == {(Step(r, "a"), t) for r in (1, 2) for t in crashing}


def test_models_with_a_strike_go_to_the_back_in_the_order_they_got_it():
    log = Log(plan("abc"))
    for _ in range(4):
        log.boot_fails()
    assert steps_run(log) == [("c", 1), ("c", 2), ("a", 1), ("a", 2), ("b", 1), ("b", 2)]


def test_an_ended_queue_runs_nothing_until_it_is_reopened():
    log = Log(plan())
    log.try_ends(PASS)
    log.events.append(end := QueueEnded(at=AT, reason="gave_up"))
    assert log.next == end
    log.events.append(Reopened(at=AT))
    assert log.next.task.id == "t2"


@pytest.mark.parametrize("seed", range(100))
def test_any_history_ends_and_never_repeats_or_interleaves(seed):
    rng = random.Random(seed)
    log = Log(plan("abc"[: rng.randint(1, 3)], tasks=rng.randint(1, 6), rounds=rng.randint(1, 3)))
    trouble = rng.random()  # from a quiet run to one where nearly everything goes wrong
    n_attempts = len(log.plan.refs) * log.plan.rounds * len(log.plan.suite.tasks)
    graded, step, strikes, position = set(), None, 0, Position(log.plan)
    for _ in range(5 * n_attempts + 2 * 2 * len(log.plan.refs) + 5 * n_attempts):
        before = Position(log.plan, log.events)
        assert position.next == before.next, "applying events one by one or all at once is the same"
        if not isinstance(before.next, RunTask):
            break
        if before.next.step != step:
            assert step is None or before.done_in(step) == len(log.plan.suite.tasks) or before.health[step.ref].strikes > strikes, \
                "a step is left only when it is over or its model got a strike"
            step, strikes = before.next.step, before.health[before.next.step.ref].strikes
        n = len(log.events)
        if rng.random() < trouble / 3:
            log.boot_fails()
        else:
            outcome = PASS if rng.random() > trouble else rng.choice(["model_server", "environment", "grading", "stuck", "interrupted", None])
            key = log.try_ends(outcome)[:3]
            assert key not in graded, "a graded attempt never runs again"
            if outcome is PASS:
                graded.add(key)
        for event in log.events[n:]:
            position.apply(event)
    assert log.next == Finished(), "every history ends"
    assert all(a.done for (s, _), a in Position(log.plan, log.events).attempts.items() if s.ref not in Position(log.plan, log.events).failed)


def test_a_trial_comes_first_for_every_model_and_only_in_round_one():
    log = Log(plan("ab", tasks=3).model_copy(update={"trial": 1}))
    assert [log.try_ends(PASS)[:3] for _ in range(2)] == [("a", 1, "t1"), ("b", 1, "t1")]
    assert log.next == TrialOver() and isinstance(log.next, TrialOver)
    log.events.append(TrialPassed(at=AT))
    assert steps_run(log) == [("a", 1), ("b", 1), ("a", 2), ("b", 2)] and isinstance(log.next, Finished)


@pytest.mark.parametrize(("reason", "accepted"), [("trial_failed", True), ("gave_up", False)])
def test_reopening_accepts_a_failed_trial_but_not_one_that_never_ended(reason, accepted):
    log = Log(plan("a", tasks=2).model_copy(update={"trial": 1}))
    log.try_ends(PASS)
    log.events += [QueueEnded(at=AT, reason=reason), Reopened(at=AT)]
    assert isinstance(log.next, RunTask if accepted else TrialOver)


def test_reopening_after_a_trial_that_was_cut_short_goes_on_with_the_trial():
    log = Log(plan("ab", tasks=2).model_copy(update={"trial": 1}))
    log.try_ends(PASS)
    log.events += [QueueEnded(at=AT, reason="trial_failed", detail="preflight failed: b"), Reopened(at=AT)]
    assert log.try_ends(PASS)[:3] == ("b", 1, "t1") and isinstance(log.next, TrialOver)

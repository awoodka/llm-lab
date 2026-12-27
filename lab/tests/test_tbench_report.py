"""The ranking a finished, half-finished or troubled queue reports."""

import pytest
from test_tbench_position import AT, PASS, Log, plan

from lab.tbench.records import Graded, QueueEnded, Usage
from lab.tbench.report import beats, report_text

FAIL = Graded(passed=False, timed_out=True, work_s=900, grade_s=5, usage=Usage())


def play(log: Log, solves, *, until=lambda ref, n: True) -> Log:
    """Every try ends as `solves(ref, task number, round)` says: solved or not, or the cause of a setup failure."""
    while (todo := log.next) and hasattr(todo, "step") and until(todo.step.ref, todo.step.round):
        outcome = solves(todo.step.ref, int(todo.task.id[1:]), todo.step.round)
        log.try_ends(outcome if isinstance(outcome, str) else PASS if outcome else FAIL)
    return log


def row(report: str, ref: str) -> list[str]:
    """A model's line, split into its cells."""
    (line,) = [ln for ln in report.splitlines() if f"  {ref}  " in ln]
    return [cell for cell in line.split("  ") if cell]


def test_a_clear_gap_ranks_and_a_small_one_ties():
    log = play(Log(plan(tasks=41)), lambda ref, t, n: t <= {"a": 20, "b": 36, "c": 34}[ref])
    log.events.append(QueueEnded(at=AT, reason="complete"))
    report = report_text(log.plan, log.events)
    assert "2 of 2 rounds complete, 41 of 41 tasks shared" in report and "ot publishable" not in report
    assert [cell.strip() for cell in row(report, "b")] == ["1", "b", "36 of 41", "88%", "10 of 82", "1.0"]
    assert row(report, "c")[0] == "1", "two tasks apart is a tie"
    assert row(report, "a")[0] == "3", "both of the others clearly beat it"
    assert report == report_text(log.plan, log.events), "the same log always ranks the same"


def test_attempts_are_averaged_within_a_task():
    log = play(Log(plan("a", tasks=40)), lambda ref, t, n: n == 1)
    assert "20 of 40" in report_text(log.plan, log.events)


def test_only_complete_rounds_and_tasks_every_model_was_graded_on_count():
    log = play(Log(plan("ab", tasks=40)), lambda ref, t, n: "grading" if (ref, t) == ("b", 1) else True, until=lambda ref, n: n == 1)
    play(log, lambda ref, t, n: False, until=lambda ref, n: ref == "a")
    report = report_text(log.plan, log.events)
    assert "1 of 2 rounds complete, 39 of 40 tasks shared" in report
    assert "39 of 39" in row(report, "a"), "a's failed round 2 has no partner yet"
    assert "Left out for every model, because these could not grade them: t1 (b)" in report
    assert "has not ended" in report


def test_a_failed_model_is_left_out_and_does_not_cost_the_others_tasks():
    log = Log(plan("ab", tasks=40, rounds=1))
    for _ in range(3):
        log.try_ends("grading")
    for _ in range(2):
        log.boot_fails()
    play(log, lambda ref, t, n: True, until=lambda ref, n: ref == "b")
    for _ in range(2):
        log.boot_fails()
    report = report_text(log.plan, log.events)
    assert "did not finish" in " ".join(row(report, "a")) and row(report, "b")[0] == "1"
    assert "40 of 40 tasks shared" in report


def test_fewer_than_38_shared_tasks_is_marked_not_publishable():
    log = play(Log(plan("a", tasks=37)), lambda ref, t, n: True)
    assert "Not publishable: 37 shared tasks, and it takes 38." in report_text(log.plan, log.events)


def test_an_empty_log_reports_without_a_ranking():
    assert "no complete round yet" in report_text(plan(), [])


# The site ranks by the same rule and checks it on the same leads, in web/test/scoring.test.ts.
@pytest.mark.parametrize(("better", "worse", "same", "clear"), [
    (7, 0, 34, True), (5, 0, 36, True), (4, 0, 37, False), (14, 3, 24, True), (10, 5, 26, False), (0, 0, 41, False)])
def test_a_lead_is_clear_only_when_resampling_the_tasks_rarely_undoes_it(better, worse, same, clear):
    a = [1.0] * better + [0.0] * worse + [1.0] * same
    b = [0.0] * better + [1.0] * worse + [1.0] * same
    assert beats(a, b) is clear and beats(b, a) is False

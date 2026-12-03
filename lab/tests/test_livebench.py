"""LiveBench v1's own graders through the bridge, on real 2024-11-25 questions.

Needs what scripts/setup-livebench.sh builds (the grader venv and the exported questions); skipped without it.
"""

import pytest

from lab import paths
from lab.evals.drivers.livebench import LiveBench

pytestmark = pytest.mark.skipif(
    not (paths.LIVEBENCH_QUESTIONS.is_file() and (paths.LIVEBENCH / "venv" / "bin" / "python").is_file()),
    reason="LiveBench is not set up (scripts/setup-livebench.sh)",
)

#: How v1 expects each task's final answer, as the questions themselves ask for it.
FORMATS = {
    "cta": "\\boxed{{{}}}", "spatial": "\\boxed{{{}}}", "AMPS_Hard": "\\boxed{{{}}}",
    "tablejoin": "<solution>{}</solution>", "tablereformat": "<solution>{}</solution>",
    "connections": "<solution>{}</solution>", "plot_unscrambling": "<solution>{}</solution>", "typos": "<solution>{}</solution>",
    "math_comp": "<solution>{}</solution>", "olympiad": "<solution>{}</solution>",
    "web_of_lies_v2": "<solution>{}</solution>", "zebra_puzzle": "<solution>{}</solution>",
}
#: Ground truths sympy can't confirm against themselves. v1 hands those to a gpt-5-mini tiebreaker, which needs
#: an OpenAI key the lab doesn't give it, so they score 0 with an eval_error.
SYMPY_CANNOT_CONFIRM = {"\\text{$\\$$Aborted}"}


@pytest.fixture(scope="module")
def livebench():
    return LiveBench()


@pytest.fixture(scope="module")
def tasks(livebench):
    return livebench.subset().tasks


def first_of_each_task(tasks):
    seen = {}
    for t in tasks:
        q = t.meta["question"]
        if q["category"] != "instruction_following" and t.answer not in SYMPY_CANNOT_CONFIRM:
            seen.setdefault(q.get("subtask") or q["task"], t)
    return list(seen.values())


def test_the_release_without_coding_is_what_is_pinned(tasks):
    from lab.evals.drivers.base import load_pin

    assert [t.id for t in tasks] == load_pin("livebench")["task_ids"]
    assert {t.meta["category"] for t in tasks} == {"data_analysis", "instruction_following", "language", "math", "reasoning"}


def test_the_ground_truth_scores_one_and_a_wrong_answer_zero_on_every_task(livebench, tasks):
    picked = first_of_each_task(tasks)
    assert len(picked) == 26, "every non-IF task and math subtask of the release"
    for t in picked:
        right = livebench.grade(t, FORMATS[t.meta["task"]].format(t.answer))
        wrong = livebench.grade(t, "<solution>no idea</solution>")
        assert right.score == 1.0, (t.id, t.meta["task"], right.detail)
        assert right.detail["category"] == t.meta["category"]
        assert wrong.score == 0.0 or t.meta["task"] == "plot_unscrambling", (t.id, t.meta["task"], wrong.detail)
        assert wrong.score < 0.1, "plot unscrambling gives edit-distance credit, never much for nonsense"


def test_instruction_following_gives_partial_credit(livebench, tasks):
    t = next(t for t in tasks if t.meta["category"] == "instruction_following")
    nonsense = livebench.grade(t, "no")
    assert 0.0 <= nonsense.score < 1.0 and nonsense.detail == {"category": "instruction_following", "task": t.meta["task"]}


def test_an_answer_that_trips_the_grader_scores_zero_and_says_why(livebench, tasks):
    t = next(t for t in tasks if t.answer in SYMPY_CANNOT_CONFIRM)
    out = livebench.grade(t, f"\\boxed{{{t.answer}}}")
    assert out.score == 0.0 and "OPENAI_API_KEY" in out.detail["eval_error"]


def test_lite_sample_is_pinned_and_a_subset_of_the_full_pin():
    from lab.evals.drivers.base import load_pin
    from lab.evals.registry import BY_KEY

    pin = load_pin("livebench-lite")
    full = set(load_pin("livebench")["task_ids"])
    assert len(pin["task_ids"]) == BY_KEY["livebench-lite"].n == 50
    assert set(pin["task_ids"]) <= full

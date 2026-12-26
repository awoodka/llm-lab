"""What a finished queue hands to the site."""

import json
from itertools import product

import pytest
from test_tbench_position import AT, Log, plan
from test_tbench_report import play

from lab.publish import payload
from lab.schema import canonical_hash
from lab.store import RunDir
from lab.tbench.finish import NotFinished, finish
from lab.tbench.records import QueueEnded
from lab.tbench.report import beats

RAW = {"versions": {"harbor": "0.31.0"}, "props": {"sampling": {"top_k": 20}, "served_model": "x"}, "boots": [{"at": AT}], "effort_marker": "xhigh"}


def sample(t: float, reasons: int = 0, power: float = 300.04) -> str:
    return json.dumps({"t": t, "power_w": power, "vram_mb": 100.0, "temp_c": 60.0, "util": 99.0, "reasons": reasons, "ram_mb": 5.0}) + "\n"


@pytest.fixture
def ended(tmp_path, speed_bundle):
    """`ended(solves)`: a queue of 40 tasks that has ended, with a run directory for each model."""

    def make(solves, refs="ab", end=True):
        log = play(Log(plan(refs, tasks=40)), solves)
        if end:
            log.events.append(QueueEnded(at=AT, reason="complete"))
        for ref in refs:
            rd = RunDir(tmp_path / "dirs" / ref)
            rd.raw.mkdir(parents=True)
            rd.save(speed_bundle(metrics=[], kind="evals", tier="terminal-bench", status="running", published_at=None, raw=RAW))
            (rd.raw / "telemetry.jsonl").write_text(sample(0) + sample(10, power=100) + sample(310, reasons=0x20) + sample(0) + sample(120))
            (tmp_path / "runs").mkdir(exist_ok=True)
            (tmp_path / "runs" / ref).symlink_to(rd.path)
        return log.plan, log.events, tmp_path

    return make


def test_a_finished_model_carries_every_attempt_and_its_score(ended):
    a, b = finish(*ended(lambda ref, t, n: ref == "a" or n == 1))
    run = b.load()
    assert run.run.status == "ok" and run.schema_version == 3
    assert [(x.round, x.task, x.passed) for x in run.attempts] == [(n, f"t{t}", n == 1) for n, t in product((1, 2), range(1, 41))]
    (score,) = run.eval_results
    assert (score.value, score.n_tasks, score.attempts_per_task, score.subset_id) == (0.5, 40, 2, "s:c")
    assert a.load().eval_results[0].value == 1.0


def test_telemetry_runs_on_through_both_rounds_and_says_how_often_the_card_slowed_down(ended):
    run = finish(*ended(lambda ref, t, n: True))[0].load().run
    assert run.telemetry == [
        {"t": 0, "power_w": 200.0, "vram_mb": 100.0, "temp_c": 60.0, "util": 99.0},
        {"t": 300, "power_w": 300.0, "vram_mb": 100.0, "temp_c": 60.0, "util": 99.0},
    ], "five-minute means"
    assert run.duration_s == 430, "round 2 starts where round 1 stopped"
    assert run.throttled and run.raw["throttled_share"] == 0.2


def test_finishing_again_changes_nothing(ended):
    queue = ended(lambda ref, t, n: True)
    before = [rd.bundle_path.read_text() for rd in finish(*queue)]
    assert [rd.bundle_path.read_text() for rd in finish(*queue)] == before


def test_only_the_listed_raw_fields_are_published(ended):
    rd = finish(*ended(lambda ref, t, n: True))[0]
    assert payload(rd)["run"]["raw"] == {"versions": {"harbor": "0.31.0"}, "effort_marker": "xhigh", "sampling": {"top_k": 20}, "throttled_share": 0.2}
    assert "boots" in rd.load().run.raw, "the rest stays in the local record"


def test_an_old_livebench_run_still_publishes_all_it_recorded(speed_bundle, tmp_path):
    raw = {"cap": {"cap_tokens": 32768, "ctx": 65536}, "progress": {"livebench-lite": {"done": 50, "planned": 50}}}
    rd = RunDir(tmp_path)
    rd.save(speed_bundle(kind="evals", tier="quick", raw=raw))
    assert payload(rd)["run"]["raw"] == raw


def test_a_queue_that_has_not_ended_or_graded_too_little_is_refused(ended, tmp_path):
    with pytest.raises(NotFinished, match="not ended"):
        finish(*ended(lambda ref, t, n: True, end=False))
    log = play(Log(plan("a", tasks=40)), lambda ref, t, n: "grading" if t <= 3 else True)
    with pytest.raises(NotFinished, match="37 shared tasks"):
        finish(log.plan, [*log.events, QueueEnded(at=AT, reason="complete")], tmp_path)


def test_a_run_without_attempts_hashes_as_it_did_before_they_existed(speed_bundle):
    run = speed_bundle()
    before = json.loads(run.model_dump_json(exclude={"attempts"}))
    del before["run"]["published_at"]
    assert run.content_sha() == canonical_hash(before)


@pytest.mark.parametrize(("better", "worse", "same", "clear"), [(7, 0, 34, True), (4, 0, 37, False), (14, 3, 24, True), (10, 5, 26, False), (0, 0, 41, False)])
def test_a_lead_is_clear_only_when_resampling_the_tasks_rarely_undoes_it(better, worse, same, clear):
    a = [1.0] * better + [0.0] * worse + [1.0] * same
    b = [0.0] * better + [1.0] * worse + [1.0] * same
    assert beats(a, b) is clear and beats(b, a) is False

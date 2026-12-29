"""The queue with a trial: every model does its first puzzles, and the rest only run if those went well."""

import json

import pytest
from tbench_world import World
from test_tbench_queue import assert_over


@pytest.fixture
def world(tmp_path):
    w = World(tmp_path / "world")
    yield w
    w.close()


def order(world: World) -> list[tuple[str, int]]:
    return [(model, int(task[-3:])) for model, _, task, _, _ in world.tries()]


def preflights(world: World) -> list[str]:
    return (world.home / "preflights").read_text().split()


def test_every_model_does_its_trial_first_and_then_the_rest_follow_without_anyone(world):
    world.plan_chess(["a", "b"], puzzles=3, trial=1)
    done = world.lab("evals", "run")
    assert done.returncode == 0, done.stderr
    assert order(world) == [("a", 1), ("b", 1), ("a", 2), ("a", 3), ("b", 2), ("b", 3)], "trial puzzles count and run once"
    assert preflights(world) == ["a/c", "b/c"], "once per model"
    assert [e["event"] for e in world.events].count("trial_passed") == 1
    assert_over(world)
    assert world.said()[0] == "Chess puzzles 1/2 Qwen3.8 27B, 0 of 3" and all(len(line) <= 80 for line in world.said())
    raw = json.loads(next((world.root / "runs").glob("*a_c*/run.json")).read_text())["run"]
    assert raw["tier"] == "chess-puzzles" and raw["raw"]["cap"] == {"final_tokens": 3000, "prompt_tokens": 1000, "ctx": 4096}


@pytest.mark.parametrize(("trouble", "says"), [
    ("no-move", "b/c: 2 of 2 ended in an error"), ("raise", "b/c has no result for puzzle-001"), ("takes-days", "the whole run would take")])
def test_a_trial_that_went_badly_stops_the_queue_until_someone_accepts_it(world, trouble, says):
    world.plan_chess(["a", "b"], puzzles=3, trial=2)
    world.behave(**{"b__puzzle-001": trouble, "b__puzzle-002": trouble})
    assert world.lab("evals", "run").returncode == 0
    assert_over(world, "trial_failed")
    assert says in world.events[-1]["detail"]
    assert {n for _, n in order(world)} == {1, 2}

    assert world.lab("evals", "run").returncode == 0
    assert {n for _, n in order(world)} == {1, 2}, "a reboot does not go on by itself"
    assert "trial_failed" in world.lab("evals", "status").stdout
    world.behave()
    reopened = world.lab("evals", "reopen")
    assert reopened.returncode == 0 and "sudo systemctl start lab-evals" in reopened.stdout, reopened.stderr
    assert world.lab("evals", "reopen").returncode == 1, "nothing left to reopen"
    assert world.lab("evals", "run").returncode == 0
    assert {("a", 3), ("b", 3)} <= set(order(world))
    assert_over(world)


def test_running_out_of_context_is_a_result_and_no_reason_to_stop(world):
    world.plan_chess(["a"], puzzles=3, trial=2)
    world.behave(**{f"puzzle-{n:03}": "at-the-limit" for n in (1, 2, 3)})
    world.lab("evals", "run")
    assert_over(world)


def test_a_model_that_fails_its_preflight_gives_chat_back(world):
    world.plan_chess(["a", "b"], puzzles=2, trial=1)
    (world.home / "preflight-fails").touch()
    assert world.lab("evals", "run").returncode == 0
    assert_over(world, "trial_failed")
    assert world.events[-1]["detail"] == "preflight failed: a/c: named no move" and world.tries() == []

    (world.home / "preflight-fails").unlink()
    (world.home / "preflights").unlink(missing_ok=True)
    assert world.lab("evals", "reopen").returncode == 0 and world.lab("evals", "run").returncode == 0
    assert preflights(world) == ["a/c", "b/c"], "reopening skips no model's preflight"
    assert order(world) == [("a", 1), ("b", 1), ("a", 2), ("b", 2)], "nor the trial"
    assert_over(world)


def test_a_fault_of_the_machine_ends_the_queue_before_it_uses_up_the_puzzles(world):
    world.plan_chess(["a"], puzzles=9, trial=1)
    world.behave(**{f"puzzle-{n:03}": "raise" for n in range(2, 10)})
    assert world.lab("evals", "run").returncode == 0
    assert_over(world, "gave_up")
    assert world.events[-1]["detail"] == "5 tasks in a row failed, and not because of the model"
    assert order(world) == [("a", n) for n in range(1, 7)]
    status = world.lab("evals", "status").stdout.splitlines()
    assert status[-1].split()[:9] == ["1", "a/c", "1", "of", "9", "1", "0", "0", "5"], "five retries on show"

    world.behave()
    assert world.lab("evals", "reopen").returncode == 0 and world.lab("evals", "run").returncode == 0
    assert_over(world)


def test_a_model_that_never_boots_stops_the_trial(world):
    world.plan_chess(["bad", "good"], puzzles=2, trial=1)
    (world.home / "bad-no-boot").touch()
    assert world.lab("evals", "run").returncode == 0
    assert_over(world, "trial_failed")
    assert "bad/c did not finish" in world.events[-1]["detail"]


def test_a_queue_killed_mid_puzzle_goes_on_with_that_puzzle(world):
    world.plan_chess(["a"], puzzles=3, trial=1)
    world.behave(**{"puzzle-002": "hang-once"})
    first = world.start("evals", "run")
    world.until(lambda: len(world.tries()) == 2 and len(world.running()) == 2)
    first.kill()
    first.wait()
    assert world.lab("evals", "run").returncode == 0
    assert [t[-1] for t in world.tries()] == ["pass", "", "pass", "pass"]
    assert_over(world)


@pytest.mark.parametrize(("broken", "what"), [("disk-full", "disk space"), ("oracle-fails", "the grader")])
def test_a_machine_that_is_not_ready_is_waited_for(world, broken, what):
    world.plan_chess(["a"], puzzles=1, trial=1)
    (world.home / broken).touch()
    assert world.lab("evals", "run", give_up_s=0.3).returncode == 0
    assert_over(world, "gave_up")
    assert world.events[-1]["detail"].endswith(f"for {what}") and world.tries() == []


def test_status_says_how_long_is_left_and_the_coding_queue_is_another_one(world):
    world.plan_chess(["a"], puzzles=3, trial=1)
    world.behave(**{"puzzle-003": "hang"})
    queue = world.start("evals", "run")
    world.until(lambda: len(world.tries()) == 3)
    status = world.lab("evals", "status").stdout
    assert "left: about 0.0 h, so until " in status and "trial: passed" in status and "2 of 3" in status
    assert "nothing is planned (`lab tbench plan`)" in world.lab("tbench", "status").stderr
    queue.terminate()
    assert queue.wait(timeout=10) == 143

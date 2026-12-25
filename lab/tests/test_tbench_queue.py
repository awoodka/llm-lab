"""The queue against a stand-in machine (tbench_world.py): what it runs, what it survives, and that chat comes back."""

import fcntl
import os
import re
import signal
import socket
import subprocess
import time
from pathlib import Path

import pytest
from tbench_world import World
from test_harbor_docker import DOCKER_LOCK
from test_harbor_docker import ours as trials_on_this_machine

from lab.tbench import harbor


@pytest.fixture
def world(tmp_path):
    w = World(tmp_path / "world")
    yield w
    w.close()


def assert_over(world: World, reason: str = "complete") -> None:
    assert (world.events[-1]["event"], world.events[-1]["reason"]) == ("queue_ended", reason)
    assert world.chat == "active" and world.lab_mode is None, "chat is back"
    assert world.running() == [], "nothing is left on the GPU"


def test_a_short_queue_runs_round_by_round_and_gives_chat_back(world):
    world.plan(["a", "b"], ["t1", "t2"], rounds=2)
    world.behave(t2="fail")
    done = world.lab("tbench", "run")
    assert done.returncode == 0, done.stderr
    assert world.tries() == [
        (model, n, task, 1, result) for n in (1, 2) for model in ("a", "b") for task, result in (("t1", "pass"), ("t2", "fail"))]
    assert_over(world)
    assert world.said()[0] == "Benchmark 1/4 Qwen3.8 27B, 0 of 2"
    assert world.said()[-1].startswith("Benchmark 4/4 Qwen3.8 27B, 2 of 2, last task ")
    assert all(len(line) <= 80 for line in world.said())
    assert len(list((world.root / "runs").iterdir())) == 2, "one run directory per model for both rounds"


def test_an_ended_queue_stays_ended_after_a_reboot(world):
    world.plan(["a"], ["t1"])
    world.lab("tbench", "run")
    events, calls = world.events, (world.home / "systemctl.log").read_text()
    assert world.lab("tbench", "run").returncode == 0
    assert world.events == events
    assert (world.home / "systemctl.log").read_text().removeprefix(calls) == "is-active --quiet lab-hosted.service\n", "chat is left alone"


def test_a_queue_killed_mid_task_repeats_only_that_task(world):
    world.plan(["a"], ["t1", "t2", "t3"])
    world.behave(t2="hang-once")
    first = world.start("tbench", "run")
    world.until(lambda: len(world.tries()) == 2 and len(world.running()) == 2)
    first.kill()
    first.wait()
    assert len(world.running()) == 2, "the model server and Harbor outlive a queue that is killed"
    assert world.chat == "inactive" and world.lab_mode

    done = world.lab("tbench", "run")
    assert done.returncode == 0, done.stderr
    assert world.tries() == [("a", 1, "t1", 1, "pass"), ("a", 1, "t2", 1, ""), ("a", 1, "t2", 2, "pass"), ("a", 1, "t3", 1, "pass")]
    assert_over(world)
    assert len(list((world.root / "runs").iterdir())) == 1, "the second start goes on in the same run directory"


def hides_its_output(pid: int) -> bool:
    try:
        return not os.readlink(f"/proc/{pid}/fd/1")
    except PermissionError:
        return True


def test_what_a_queue_started_under_another_group_left_is_stopped_too(world):
    world.plan(["a"], ["t1"])
    world.behave(t1="hang-once")
    (world.home / "private-servers").touch()
    first = world.start("tbench", "run")
    world.until(lambda: len(world.running()) == 2 and all(map(hides_its_output, world.running())))
    first.kill()
    first.wait()
    assert len(world.running()) == 2
    assert world.lab("tbench", "run", give_up_s=2).returncode == 0
    assert [t[-1] for t in world.tries()] == ["", "pass"]
    assert_over(world)


def test_a_line_torn_by_a_power_cut_costs_that_line_only(world):
    world.plan(["a"], ["t1", "t2"])
    world.behave(t2="hang-once")
    first = world.start("tbench", "run")
    world.until(lambda: len(world.tries()) == 2)
    first.kill()
    first.wait()
    with open(world.log, "a") as f:
        f.write('{"event":"try_ended","at":"2026-12-')
    assert "running" not in world.lab("tbench", "status").stdout.splitlines()[0].replace("not running", "")
    assert world.lab("tbench", "run").returncode == 0
    assert [t[-1] for t in world.tries()] == ["pass", "", "pass"]
    assert_over(world)


@pytest.mark.parametrize("slow_boot", [False, True])
def test_sigterm_stops_everything_and_the_next_start_goes_on(world, slow_boot):
    world.plan(["a"], ["t1", "t2"])
    if slow_boot:
        (world.home / "a-slow").write_text("30")
    else:
        world.behave(t1="hang-once")
    queue = world.start("tbench", "run")
    world.until(lambda: len(world.running()) == (1 if slow_boot else 2))
    queue.send_signal(signal.SIGTERM)
    assert queue.wait(timeout=10) == 143
    assert world.running() == [] and world.chat == "inactive" and world.lab_mode
    assert [t[-1] for t in world.tries()] == ([] if slow_boot else [""])
    assert "boot_failed" not in {e["event"] for e in world.events}, "being stopped is not the model's fault"

    (world.home / "a-slow").unlink(missing_ok=True)
    assert world.lab("tbench", "run").returncode == 0
    assert [t[-1] for t in world.tries()][-2:] == ["pass", "pass"]
    assert_over(world)


def test_a_model_that_never_boots_does_not_hold_up_the_others(world):
    world.plan(["bad", "good"], ["t1", "t2"], rounds=2)
    (world.home / "bad-no-boot").touch()
    assert world.lab("tbench", "run").returncode == 0
    assert [e["ref"] for e in world.events if e["event"] == "boot_failed"] == ["bad/c"] * 4
    assert {t[0] for t in world.tries()} == {"good"} and len(world.tries()) == 4
    assert_over(world)
    assert world.events[-1]["detail"] == "did not finish: bad/c"
    report = world.lab("tbench", "report").stdout
    assert "bad/c   did not finish" in report and "1     good/c" in report


def test_a_failed_boot_is_followed_by_a_pause(world):
    world.plan(["a"], ["t1"])
    (world.home / "a-no-boot").touch()
    queue = world.start("tbench", "run", retry_s=60)
    world.until(lambda: world.events)
    time.sleep(1.5)  # without the pause, all four boots fail in this time
    assert [e["event"] for e in world.events] == ["boot_failed"]
    (world.home / "a-no-boot").unlink()
    queue.terminate()
    assert queue.wait(timeout=10) == 143
    assert world.lab("tbench", "run").returncode == 0
    assert [t[-1] for t in world.tries()] == ["pass"]


def test_a_model_that_crashes_on_every_task_gets_a_second_chance_then_fails(world):
    world.plan(["bad", "good"], ["t1", "t2", "t3", "t4", "t5", "t6"])
    world.behave(**{f"bad__t{n}": "crash" for n in range(1, 7)})
    assert world.lab("tbench", "run").returncode == 0
    order = [t[0] for t in world.tries()]
    assert order == ["bad"] * 3 + ["good"] * 6 + ["bad"] * 3, "to the back of the queue, then out"
    assert {t[-1] for t in world.tries() if t[0] == "good"} == {"pass"}
    assert_over(world)


@pytest.mark.parametrize(("trouble", "results", "boots"), [
    ("crash", ["model_server", "pass", "model_server", "model_server"], 3), ("leaves-server-hung", ["pass", "pass"], 2), ("pass", ["pass", "pass"], 1)])
def test_a_server_that_died_or_hangs_is_replaced_before_the_next_task(world, trouble, results, boots):
    world.plan(["a"], ["t1", "t2"])
    world.behave(t1=trouble)
    assert world.lab("tbench", "run").returncode == 0
    assert [t[-1] for t in world.tries()] == results
    assert len(world.run_raw()["boots"]) == boots
    assert_over(world)


def test_the_run_keeps_what_can_only_be_learned_while_the_server_runs(world):
    world.plan(["a"], ["t1"])
    world.lab("tbench", "run")
    raw = world.run_raw()
    assert raw["effort_marker"] == "Reasoning effort is set to xhigh."
    assert raw["props"]["served_model"] == "a/c" and raw["props"]["n_ctx"] == 4096
    assert raw["cap"] == {"cap_tokens": 32768, "ctx": 4096}
    assert raw["versions"] == {"harbor": "0.31.0", "docker": "29.1.3"}
    assert raw["suite"] == {"key": "suite", "commit": "c0", "images": {"t1": "img/t1@sha256:0"}}


def test_systemd_hears_from_a_queue_that_moves(world):
    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as notify:
        notify.bind(str(world.home / "notify"))
        world.plan(["a"], ["t1", "t2"])
        queue = world.start("tbench", "run", NOTIFY_SOCKET=str(world.home / "notify"))
        assert queue.wait(timeout=20) == 0
        notify.setblocking(False)
        beats = 0
        with pytest.raises(BlockingIOError):
            while notify.recv(64) == b"WATCHDOG=1":
                beats += 1
    assert beats >= len(world.events) == 5


def test_a_try_that_breaks_the_lab_is_dropped_like_any_other(world):
    world.plan(["a"], ["t1", "t2"])
    world.behave(t1="raise")
    done = world.lab("tbench", "run")
    assert done.returncode == 0 and "harbor.py has a bug" in done.stderr
    assert [t[2:] for t in world.tries()] == [("t1", 1, "environment"), ("t2", 1, "pass"), ("t1", 2, "environment"), ("t1", 3, "environment")]
    assert_over(world)


def test_the_queue_waits_for_the_internet_with_the_server_up(world):
    world.plan(["a"], ["t1", "t2"])
    (world.home / "offline").touch()
    queue = world.start("tbench", "run")
    world.until(lambda: len(world.said()) > 4)
    assert re.fullmatch(r"Benchmark 1/1 Qwen3.8 27B, waiting for the internet since \d\d:\d\d", world.said()[-1])
    assert world.events == [] and len(world.running()) == 1
    (world.home / "offline").unlink()
    assert queue.wait(timeout=20) == 0
    assert [t[-1] for t in world.tries()] == ["pass", "pass"], "an outage is nobody's failure"
    assert_over(world)


def test_a_machine_that_breaks_mid_step_is_waited_for_instead_of_using_up_every_task(world):
    world.plan(["a"], ["t1", "t2", "t3"])
    world.behave(t1="breaks-the-machine")
    queue = world.start("tbench", "run")
    world.until(lambda: "waiting for the grader" in " ".join(world.said()))
    assert len(world.running()) == 1, "the server stays up"
    (world.home / "oracle-fails").unlink()
    assert queue.wait(timeout=20) == 0
    assert [t[2:] for t in world.tries()] == [("t1", 1, "environment"), ("t2", 1, "pass"), ("t3", 1, "pass"), ("t1", 2, "pass")]
    assert_over(world)


@pytest.mark.parametrize("broken", ["offline", "unsafe", "oracle-fails"])
def test_a_wait_that_never_ends_gives_chat_back_and_can_be_reopened(world, broken):
    world.plan(["a"], ["t1"])
    (world.home / broken).touch()
    assert world.lab("tbench", "run", give_up_s=0.3).returncode == 0
    assert_over(world, "gave_up")
    assert world.tries() == []

    (world.home / broken).unlink()
    assert world.lab("tbench", "run").returncode == 0
    assert world.tries() == [], "a reboot does not take the GPU again"
    assert world.lab("tbench", "run", "--reopen").returncode == 0
    assert [t[-1] for t in world.tries()] == ["pass"]
    assert_over(world)


def test_a_queue_that_only_ever_dies_gives_up(world):
    world.plan(["a"], ["t1"])
    (world.home / "a-slow").write_text("30")
    for n in range(10):
        queue = world.start("tbench", "run")
        world.until(lambda: len(list((world.home / "servers").iterdir())) > n)
        queue.kill()
        queue.wait()
    assert world.lab("tbench", "run").returncode == 0
    assert_over(world, "gave_up")


def hold_gpu_lock(world: World) -> subprocess.Popen:
    holder = subprocess.Popen(["flock", str(world.root / "state/gpu.lock"), "sleep", "60"])
    world.until(lambda: subprocess.run(["flock", "-n", str(world.root / "state/gpu.lock"), "true"]).returncode == 1)
    return holder


def test_chat_comes_back_even_if_the_queue_died_at_the_very_end(world):
    world.plan(["a"], ["t1"])
    world.lab("tbench", "run")
    (world.home / "chat").write_text("inactive")
    (world.root / "state/mode.json").write_text('{"mode": "lab", "reason": "Benchmark 1/1 Qwen3.8 27B, 1 of 1", "since": null}')
    holder = hold_gpu_lock(world)
    queue = world.start("tbench", "run")
    with pytest.raises(subprocess.TimeoutExpired):
        queue.wait(timeout=1.5)
    assert world.chat == "inactive", "another job holds the GPU, so it waits"
    subprocess.run(["pkill", "-P", str(holder.pid)])
    assert queue.wait(timeout=20) == 0
    assert_over(world)


def test_an_ended_queue_leaves_someone_elses_lab_mode_alone(world):
    world.plan(["a"], ["t1"])
    world.lab("tbench", "run")
    (world.home / "chat").write_text("inactive")
    (world.root / "state/mode.json").write_text('{"mode": "lab", "reason": "training", "since": null}')
    assert world.lab("tbench", "run").returncode == 0
    assert world.lab_mode == "training" and world.chat == "inactive"


def test_the_gpu_is_waited_for_while_another_job_has_it(world):
    world.plan(["a"], ["t1"])
    holder = hold_gpu_lock(world)
    queue = world.start("tbench", "run")
    world.until(lambda: "waiting for the GPU" in " ".join(world.said()))
    subprocess.run(["pkill", "-P", str(holder.pid)])
    assert queue.wait(timeout=20) == 0
    assert_over(world)


def test_someone_elses_server_on_the_port_is_waited_for_and_not_held_against_the_model(world):
    world.plan(["a"], ["t1"])
    with socket.create_server(("127.0.0.1", int((world.home / "port").read_text()))):
        queue = world.start("tbench", "run")
        world.until(lambda: "waiting for the server's port" in " ".join(world.said()))
    assert queue.wait(timeout=20) == 0
    assert "boot_failed" not in {e["event"] for e in world.events}
    assert_over(world)


def test_one_queue_at_a_time_and_status_works_beside_it(world):
    world.plan(["a"], ["t1", "t2"])
    world.behave(t2="hang")
    queue = world.start("tbench", "run")
    world.until(lambda: len(world.tries()) == 2)
    assert world.lab("tbench", "run").returncode == 75
    assert world.lab("tbench", "plan", "other", "a/c", "--suite", "suite").returncode == 1, "the current plan is in use"
    status = world.lab("tbench", "status").stdout
    assert f"plan main: running (pid {queue.pid})" in status
    assert "now: a/c round 1, t2, try 1" in status and "1 of 2" in status
    queue.send_signal(signal.SIGTERM)
    assert queue.wait(timeout=10) == 143
    status = world.lab("tbench", "status").stdout
    assert "plan main: not running, and not finished" in status and "next: a/c round 1, t2, try 2" in status


def test_a_plan_never_changes(world):
    refs = world.plan(["a"], ["t1", "t2"])
    assert world.lab("tbench", "plan", "main", *refs, "--suite", "suite", "--rounds", "1").returncode == 0
    changed = world.lab("tbench", "plan", "main", *refs, "--suite", "suite", "--rounds", "1", "--tasks", "t1")
    assert changed.returncode == 1 and "never changes" in changed.stderr
    assert world.lab("tbench", "plan", "short", *refs, "--suite", "suite", "--tasks", "t2").returncode == 0
    assert "plan short: not running" in world.lab("tbench", "status").stdout, "the last plan written is the current one"


def test_nothing_planned_is_not_a_failure(world):
    assert world.lab("tbench", "run").returncode == 0
    assert world.chat == "active" and not (world.home / "systemctl.log").exists()


@pytest.mark.docker
def test_a_stopped_or_killed_queue_leaves_no_real_harbor_and_no_container(tmp_path):
    """With the real harbor.py and one real task. The model says "ok" to everything, so the task goes on until its time is up."""
    with open(DOCKER_LOCK, "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if found := trials_on_this_machine():
            pytest.fail(f"{found} may belong to a running benchmark, and this test would remove them")
        _stop_and_kill_with_real_containers(tmp_path)


def _stop_and_kill_with_real_containers(tmp_path):
    task = "regex-log"
    suite = Path(__file__).resolve().parents[1] / "subsets/terminal-bench-2.1.json"

    def ours() -> list[str]:
        """Containers and Harbor processes of this task's tries."""
        containers = subprocess.run(["docker", "ps", "-a", "--format", "{{.Names}}"], capture_output=True, text=True, check=True).stdout.split()
        harbors = subprocess.run(["pgrep", "-af", f"harbor trial start.*{tmp_path}"], capture_output=True, text=True).stdout.splitlines()
        return [c for c in containers if c.startswith(f"tb21-r1-{task}-")] + harbors

    world = World(tmp_path / "world", real_harbor=True)
    try:
        ref = world.model("a")
        (world.root / "subsets/terminal-bench-2.1.json").write_text(suite.read_text())
        assert world.lab("tbench", "plan", "main", ref, "--tasks", task).returncode == 0
        for stop, left in ((signal.SIGTERM, 0), (signal.SIGKILL, 2), (signal.SIGTERM, 0)):
            queue = world.start("tbench", "run")
            started = len(world.tries())
            # On a start after a kill this also waits until the dead queue's container is gone and the new one is up.
            world.until(lambda: len(world.tries()) > started and len(ours()) == 2 and f"-t{started + 1}" in ours()[0], timeout_s=300)
            queue.send_signal(stop)
            assert queue.wait(timeout=90) == (143 if stop == signal.SIGTERM else -9)
            assert len(ours()) == left, ours()
        assert [t[-1] for t in world.tries()] == ["", "", ""]
    finally:
        world.close()
        subprocess.run(["pkill", "-KILL", "-f", f"harbor trial start.*{tmp_path}"])
        harbor.remove_leftovers()

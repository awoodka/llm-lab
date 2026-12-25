"""Whose result a try is, with stand-ins for Harbor and Docker. tests/test_harbor_docker.py runs the real ones."""

import json
import sys
from datetime import UTC, datetime, timedelta

import httpx
import pytest

from lab.evals.cap import Cap
from lab.evals.proxy import AllowanceProxy
from lab.tbench import harbor
from lab.tbench.records import Graded, SetupFailed, TaskSpec
from test_proxy import FakeServer
from test_proxy import dialect as dialect  # noqa: PLC0414 - a fixture

SPEC = TaskSpec(id="a-task", category="c", difficulty="easy", agent_timeout_s=900, verifier_timeout_s=900,
                image="an/image:1", digest="sha256:0")  # fmt: skip
STARTED = datetime(2026, 12, 25, 12, 0, tzinfo=UTC)

HARBOR = """#!{python}
import json, os, pathlib, sys, time, urllib.request
time.sleep(0.3)  # Docker's events come first
args = sys.argv[1:]
flag = lambda name: args[args.index(name) + 1]
trial = pathlib.Path(flag("--trials-dir"), flag("--trial-name"))
trial.joinpath("seen.json").write_text(json.dumps({{"args": args, "env": dict(os.environ)}}))
kwargs = dict(a.split("=", 1) for a in args if "=" in a)
for _ in range({requests}):
    body = {{"model": "m", "messages": [{{"role": "user", "content": "hi"}}]}}
    request = urllib.request.Request(kwargs["api_base"] + "/chat/completions", json.dumps(body).encode())
    try:
        urllib.request.urlopen(request).read()
    except OSError:
        pass
result = {result!r}
if result:
    trial.joinpath("result.json").write_text(result)
sys.exit(1)
"""

DOCKER = """#!{python}
import sys, time
if sys.argv[1] == "events":
    sys.stdout.write({events!r})
    sys.stdout.flush()
    time.sleep(0 if {dies} else 60)
elif sys.argv[1] == "run":
    sys.exit({run_fails})
"""


def at(minute: float) -> str:
    return (STARTED + timedelta(minutes=minute)).isoformat().replace("+00:00", "Z")


def finished(error: str | None = None, reward: float | None = None, **changes) -> dict:
    """Harbor's result.json after an agent that worked for 10 minutes and a grader that took 2."""
    return {
        "exception_info": {"exception_type": error, "exception_message": "/home/someone/private"} if error else None,
        "agent_execution": {"started_at": at(1), "finished_at": at(11)},
        "agent_result": {"metadata": {"n_episodes": 12, "summarization_count": 1}},
        "verifier": {"started_at": at(11), "finished_at": at(13)},
        "verifier_result": None if reward is None else {"rewards": {"reward": reward}},
        **changes,
    }


@pytest.fixture
def attempt(tmp_path, monkeypatch, dialect):
    """One try with whatever Harbor wrote and whatever Docker saw."""
    server = FakeServer()
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    monkeypatch.setenv("PATH", str(bin_dir), prepend=":")
    monkeypatch.setattr(harbor, "HARBOR", bin_dir / "harbor")

    def run(result: dict | None, *, requests=0, events="", docker_dies=False, grader_works=True, alive=True, before=None):
        for name, text in {
            "harbor": HARBOR.format(python=sys.executable, requests=requests, result=json.dumps(result) if result else ""),
            "docker": DOCKER.format(python=sys.executable, events=events, dies=docker_dies, run_fails=int(not grader_works)),
        }.items():
            (bin_dir / name).write_text(text)
            (bin_dir / name).chmod(0o755)
        if before:
            before(server)
        counter = iter([10.0, 25.0])
        with AllowanceProxy(server.url, Cap(ctx=65536), dialect=dialect) as proxy:
            return harbor.run_try(SPEC, trial="tb21-r1", run_dir=tmp_path, proxy=proxy, model_name="a/b", ctx=65536,
                                  server_alive=lambda: alive, energy_j=lambda: next(counter))  # fmt: skip

    yield run
    server.close()


def test_a_graded_try_carries_harbors_timings_and_the_proxys_counts(attempt):
    outcome = attempt(finished(reward=1.0), requests=2, events="oom 1\noom 2")
    assert outcome == Graded(passed=True, turns=12, summaries=1, work_s=600, grade_s=120, gpu_j=15, oom_kills=2, usage=outcome.usage)
    assert outcome.usage.requests == 2 and outcome.usage.completion_tokens == 24


@pytest.mark.parametrize(("error", "reward", "passed", "timed_out"), [
    (None, 0.0, False, False),
    ("AgentTimeoutError", 0.0, False, True),
    ("AgentTimeoutError", 1.0, True, True),
    ("ContextLengthExceededError", 0.0, False, False),
    ("RuntimeError", 0.0, False, False),
    ("SomethingHarborAddsLater", 1.0, True, False),
])  # fmt: skip
def test_what_the_agent_ran_into_is_the_models_result(attempt, error, reward, passed, timed_out):
    outcome = attempt(finished(error, reward))
    assert isinstance(outcome, Graded)
    assert (outcome.passed, outcome.timed_out, outcome.error_type) == (passed, timed_out, error)


@pytest.mark.parametrize(("error", "cause"), [
    ("BadGatewayError", "model_server"),
    ("ServiceUnavailableError", "model_server"),
    ("NotFoundError", "model_server"),
    ("OSError", "environment"),
    ("CancelledError", "interrupted"),
])  # fmt: skip
def test_what_the_model_never_had_a_say_in_does_not_count_even_with_a_reward(attempt, error, cause):
    assert attempt(finished(error, 1.0)) == SetupFailed(cause=cause, error_type=error)


def test_a_try_the_agent_never_started_is_the_environments_fault(attempt):
    never = finished("AgentSetupTimeoutError", agent_execution=None, verifier=None)
    assert attempt(never) == SetupFailed(cause="environment", error_type="AgentSetupTimeoutError")

def test_harbor_that_writes_no_result_is_the_environments_fault(attempt):
    assert attempt(None) == SetupFailed(cause="environment")


def test_a_dead_server_outweighs_a_pass(attempt):
    assert attempt(finished(reward=1.0), alive=False) == SetupFailed(cause="model_server")


def test_a_server_that_dropped_a_connection_outweighs_a_pass(attempt):
    assert attempt(finished(reward=1.0), requests=1, before=lambda s: setattr(s, "drops", True)) == SetupFailed(cause="model_server")


def test_a_server_that_runs_but_fails_its_health_check_is_dead(attempt):
    assert attempt(finished(reward=1.0), before=lambda s: setattr(s, "sick", True)) == SetupFailed(cause="model_server")


def test_a_server_that_hangs_is_not_a_slow_model(attempt, monkeypatch):
    impatient = httpx.post
    monkeypatch.setattr(harbor.httpx, "post", lambda *a, timeout, **kw: impatient(*a, timeout=0.5, **kw))
    outcome = attempt(finished("AgentTimeoutError", 0.0), before=lambda s: setattr(s, "endless", True))
    assert outcome == SetupFailed(cause="model_server", error_type="AgentTimeoutError")


@pytest.mark.parametrize(("message", "counts"), [
    ("The model produced output that does not match the expected peg-native format", True),
    ("Compute error.", False),
])  # fmt: skip
def test_a_500_that_ended_the_try_counts_only_if_the_model_caused_it(attempt, message, counts):
    def break_server(server):
        server.fail_with, server.fail_message = 500, message

    outcome = attempt(finished("InternalServerError", 0.0), requests=1, before=break_server)
    if counts:
        assert isinstance(outcome, Graded) and outcome.usage.errors == 1 and outcome.error_type == "InternalServerError"
    else:
        assert outcome == SetupFailed(cause="model_server", error_type="InternalServerError")


def test_an_error_about_its_reply_shows_the_server_still_answers(attempt):
    assert isinstance(attempt(finished(reward=1.0), before=lambda s: setattr(s, "fail_with", 500)), Graded)


@pytest.mark.parametrize("error", ["TestsNeverRan", "VerifierTimeoutError", "RewardFileNotFoundError", "AgentTimeoutError", "RuntimeError"])
def test_a_try_without_a_grade_is_a_fail_if_the_grader_works_elsewhere(attempt, error):
    outcome = attempt(finished(error))
    assert isinstance(outcome, Graded) and not outcome.passed and outcome.error_type == error


@pytest.mark.parametrize("error", ["TestsNeverRan", "AgentTimeoutError"])
def test_a_try_without_a_grade_runs_again_if_the_grader_works_nowhere(attempt, error):
    assert attempt(finished(error), grader_works=False) == SetupFailed(cause="grading", error_type=error)


def kill_at(minute: float) -> str:
    return f"kill {int((STARTED + timedelta(minutes=minute)).timestamp() * 1e9)}"


def test_a_container_killed_before_grading_ended_was_killed_by_someone_else(attempt):
    assert attempt(finished("RuntimeError"), events=kill_at(5)) == SetupFailed(cause="environment", error_type="RuntimeError")


def test_harbors_own_clean_up_is_not_mistaken_for_that(attempt):
    assert isinstance(attempt(finished("RuntimeError"), events=kill_at(13.1)), Graded)


def test_docker_going_away_is_the_environments_fault(attempt):
    assert attempt(finished("RuntimeError"), docker_dies=True) == SetupFailed(cause="environment", error_type="RuntimeError")


def test_harbor_sees_none_of_our_environment(attempt, tmp_path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "secret")
    monkeypatch.setenv("https_proxy", "http://elsewhere")
    attempt(finished(reward=1.0))
    seen = json.loads((tmp_path / "trials/tb21-r1/seen.json").read_text())
    assert not {"HF_TOKEN", "https_proxy"} & seen["env"].keys()
    assert seen["env"]["HARBOR_TELEMETRY"] == "0"


def test_a_trial_name_is_used_once_and_marks_itself_as_ours(attempt, tmp_path):
    attempt(finished(reward=1.0))
    with pytest.raises(FileExistsError):
        attempt(None)
    with pytest.raises(ValueError, match="tb21-"):
        harbor.run_oracle(SPEC, trial="mine", run_dir=tmp_path)

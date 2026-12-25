"""Tries through the real Harbor, in real containers, against a server that plays a script instead of a model.

Slow, and it needs the docker group and the internet: `sg docker -c '.venv/bin/python -m pytest -m docker'`.
"""

import fcntl
import json
import select
import socket
import subprocess
import threading
import time
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from lab import paths
from lab.catalog import VllmParams
from lab.engines.vllm import VllmDialect
from lab.evals.cap import Cap
from lab.evals.proxy import AllowanceProxy
from lab.tbench import harbor
from lab.tbench.records import Graded, SetupFailed, Suite

pytestmark = pytest.mark.docker

SUITE = Suite.model_validate_json((paths.SUBSETS / "terminal-bench-2.1.json").read_text())
REGEX_LOG = next(t for t in SUITE.tasks if t.id == "regex-log")
SOLUTION = (harbor.TASKS / "regex-log/solution/solve.sh").read_text().split("\n\n", 1)[1]
MODEL = "a-model/a-config"
#: Held by whatever tests are using Docker for real. `remove_leftovers()` removes every trial on the machine, so
#: two such runs at once delete each other's containers.
DOCKER_LOCK = "/tmp/lab-tbench-docker-tests.lock"


@dataclass
class Turn:
    keys: str = ""
    done: bool = False
    takes_s: float = 0
    #: Words of analysis, to fill up the context.
    rambles: int = 0
    #: The server stops listening, and drops this request unless it has an `error` to answer first.
    dies: bool = False
    #: An HTTP 500 with this message.
    error: str = ""


class ScriptedModel:
    """Answers with each turn in order, then with the last one for ever. Like vLLM it knows one model name, and
    stops working on a request when the connection closes."""

    def __init__(self, *turns: Turn):
        self.turns = list(turns)
        self.dead = False
        self.dropped_after: list[float] = []
        self.finished = 0
        model = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def _json(self, status, payload):
                body = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):  # noqa: N802
                self._json(200 if self.path == "/health" else 404, {})

            def do_POST(self):  # noqa: N802
                body = json.loads(self.rfile.read(int(self.headers["content-length"])))
                if model.dead:  # a connection kept open from before
                    self.close_connection = True
                    return
                if body["model"] != MODEL:
                    return self._json(404, {"error": {"message": f"The model `{body['model']}` does not exist.", "code": 404}})
                words = sum(len(m["content"].split()) for m in body["messages"])
                if self.path == "/tokenize":
                    return self._json(200, {"count": words})
                if body["max_tokens"] == 1:  # whether it still answers, once the try is over
                    turn = Turn()
                else:
                    turn = model.turns.pop(0) if len(model.turns) > 1 else model.turns[0]
                if turn.dies:
                    model.die()
                    if not turn.error:
                        self.close_connection = True
                        return
                if turn.error:
                    return self._json(500, {"error": {"code": 500, "message": turn.error, "type": "server_error"}})
                started = time.monotonic()
                while (left := turn.takes_s - (time.monotonic() - started)) > 0:
                    if select.select([self.connection], [], [], left)[0] and not self.connection.recv(1, socket.MSG_PEEK):
                        model.dropped_after.append(time.monotonic() - started)
                        self.close_connection = True
                        return
                model.finished += body["max_tokens"] > 1
                commands = [{"keystrokes": turn.keys, "duration": 1}] if turn.keys else []
                reply = {"analysis": "hi " * turn.rambles, "plan": "", "commands": commands, "task_complete": turn.done}
                self._json(200, {
                    "id": "x", "object": "chat.completion", "created": 1, "model": MODEL,
                    "choices": [{"index": 0, "finish_reason": "stop",
                                 "message": {"role": "assistant", "content": json.dumps(reply), "reasoning_content": "hmm"}}],
                    "usage": {"prompt_tokens": words, "completion_tokens": 50, "total_tokens": words + 50,
                              "prompt_tokens_details": {"cached_tokens": 7}, "completion_tokens_details": {"reasoning_tokens": 40}},
                })  # fmt: skip

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.http.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.http.server_address[1]}"
        threading.Thread(target=self.http.serve_forever, daemon=True).start()

    def die(self):
        self.dead = True
        self.http.socket.close()


@pytest.fixture
def attempt(tmp_path):
    """Run one try of regex-log against a scripted model."""

    def run(model: ScriptedModel, *, agent_timeout_s=120.0, room=65536, trial="tb21-test"):
        counter = iter([1000.0, 1250.5])
        dialect = VllmDialect(MODEL, tmp_path, VllmParams(launcher="single-user/start_qwen.sh", launcher_commit="a" * 40))
        with AllowanceProxy(model.url, Cap(ctx=room), dialect=dialect, log_path=tmp_path / "requests.jsonl") as proxy:
            return harbor.run_try(
                REGEX_LOG.model_copy(update={"agent_timeout_s": agent_timeout_s}), trial=trial, run_dir=tmp_path, proxy=proxy,
                model_name=MODEL, ctx=room, server_alive=lambda: not model.dead, energy_j=lambda: next(counter))  # fmt: skip

    yield run
    harbor.remove_leftovers()


def docker(*args: str) -> str:
    return subprocess.run(["docker", *args], check=True, capture_output=True, text=True).stdout.strip()


def ours() -> list[str]:
    listed = docker("container", "ls", "-a", "--format", "{{.Names}}") + "\n" + docker("network", "ls", "--format", "{{.Name}}")
    return [name for name in listed.splitlines() if name.startswith("tb21-")]


@pytest.fixture(scope="module", autouse=True)
def docker_to_ourselves():
    with open(DOCKER_LOCK, "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if found := ours():
            pytest.fail(f"{found} may belong to a running benchmark, and these tests would remove them")
        yield


def test_a_solved_task_passes_with_what_it_cost(attempt, tmp_path):
    outcome = attempt(ScriptedModel(Turn(SOLUTION), Turn(done=True)))
    assert isinstance(outcome, Graded), outcome
    assert outcome.passed and not outcome.timed_out and outcome.error_type is None
    assert outcome.turns == 3, "Terminus asks once more whether the task is really complete"
    assert outcome.summaries == 0 and outcome.oom_kills == 0
    assert 1 < outcome.work_s < 60 and 1 < outcome.grade_s < 300
    assert outcome.gpu_j == 250.5
    assert (outcome.usage.requests, outcome.usage.completion_tokens, outcome.usage.cached_tokens, outcome.usage.reasoning_tokens) == (3, 150, 21, 120)
    assert outcome.usage.errors == outcome.usage.cancelled == 0
    replies = [json.loads(line) for line in (tmp_path / "trials/tb21-test/replies.jsonl").read_text().splitlines()]
    assert [r["reply"]["choices"][0]["message"]["reasoning_content"] for r in replies] == ["hmm"] * 3
    assert ours() == []


def test_a_wrong_answer_is_a_fail_and_running_out_of_memory_is_counted(attempt):
    eat = "echo nonsense > /app/regex.txt; head -c 3G /dev/zero | tail\n"
    outcome = attempt(ScriptedModel(Turn(eat), Turn(takes_s=15), Turn(done=True)))
    assert isinstance(outcome, Graded), outcome
    assert not outcome.passed and outcome.error_type is None
    assert outcome.oom_kills == 1


def test_running_out_of_time_is_graded_and_the_model_stops_working(attempt):
    model = ScriptedModel(Turn(SOLUTION), Turn(takes_s=600))
    outcome = attempt(model, agent_timeout_s=20.0)
    assert isinstance(outcome, Graded), outcome
    assert outcome.passed and outcome.timed_out, "what it had done by then counts"
    assert outcome.work_s == pytest.approx(20, abs=2)
    assert outcome.turns == 2
    assert outcome.usage.cancelled == 1
    assert len(model.dropped_after) == 1 and model.dropped_after[0] < 21, "the model was told to stop when the agent was"
    assert model.finished == 1


@pytest.mark.parametrize("last_words", ["", "EngineCore encountered an issue."])
def test_a_server_that_dies_is_never_the_models_result(attempt, last_words):
    outcome = attempt(ScriptedModel(Turn(SOLUTION), Turn(dies=True, error=last_words)))
    assert isinstance(outcome, SetupFailed), "the task was solved by then, and it still doesn't count"
    assert outcome.cause == "model_server"


def test_a_reply_that_breaks_the_models_own_format_is_retried_then_graded(attempt, tmp_path):
    garbled = Turn(error="The model produced output that does not match the expected peg-native format")
    outcome = attempt(ScriptedModel(garbled, Turn(SOLUTION), garbled, Turn(done=True)))
    assert isinstance(outcome, Graded) and outcome.passed and outcome.usage.errors == 2, "Terminus asks again"

    outcome = attempt(ScriptedModel(Turn("echo hi\n"), garbled), trial="tb21-test-2")
    assert isinstance(outcome, Graded), outcome
    assert not outcome.passed and outcome.error_type == "InternalServerError"
    assert outcome.usage.errors == 9, "what Harbor's two layers of retries add up to"
    last = json.loads((tmp_path / "trials/tb21-test-2/replies.jsonl").read_text().splitlines()[-1])
    assert last["status"] == 500 and "peg-native" in last["reply"]


def test_a_server_that_only_fails_is_not_the_models_result(attempt):
    outcome = attempt(ScriptedModel(Turn(SOLUTION), Turn(error="Compute error.")))
    assert outcome == SetupFailed(cause="model_server", error_type="InternalServerError")


def test_a_full_context_makes_the_agent_summarise_and_go_on(attempt, tmp_path):
    model = ScriptedModel(Turn("echo hi\n"), Turn("echo hi\n", rambles=65000), Turn(), Turn(), Turn(), Turn(SOLUTION), Turn(done=True))
    outcome = attempt(model, room=65600)
    assert isinstance(outcome, Graded), outcome
    assert outcome.passed and outcome.summaries >= 1 and outcome.usage.errors == 0
    log = [json.loads(line) for line in (tmp_path / "requests.jsonl").read_text().splitlines()]
    refused = [i for i, e in enumerate(log) if e.get("no_allowance")]
    assert refused[0] == 2 and len(refused) <= 2, "refused, not retried"
    assert log[-1]["prompt_tokens"] < 5000, "the history was cut"


def test_an_agent_that_wrecks_its_container_has_failed(attempt):
    outcome = attempt(ScriptedModel(Turn("rm -rf /usr/bin /usr/lib\n"), Turn(done=True)))
    assert isinstance(outcome, Graded), outcome
    assert not outcome.passed


def test_a_container_killed_from_outside_is_not_the_models_doing(attempt):
    model = ScriptedModel(Turn("echo hi\n"), Turn(takes_s=15), Turn(done=True))
    killer = threading.Timer(12, lambda: docker("kill", *ours()[:1]))
    killer.start()
    outcome = attempt(model)
    assert outcome == SetupFailed(cause="environment", error_type="RuntimeError")


def test_a_stuck_try_is_stopped_and_leaves_nothing_behind(attempt, monkeypatch):
    before = harbor._deadline_s(REGEX_LOG.model_copy(update={"agent_timeout_s": 600.0}))
    monkeypatch.setattr(harbor, "MARGIN_S", harbor.MARGIN_S - before + 20)
    model = ScriptedModel(Turn(takes_s=600))
    started = time.monotonic()
    assert attempt(model, agent_timeout_s=600.0) == SetupFailed(cause="stuck")
    assert time.monotonic() - started < 60
    assert ours() == []
    assert len(model.dropped_after) == 1


def test_only_our_own_leftovers_are_removed():
    label = "com.docker.compose.project"
    image = REGEX_LOG.image
    names = {"other-1__env": "keep-me", "tb21-dead__env": "tb21-dead-main"}
    try:
        for project, name in names.items():
            docker("network", "create", "--label", f"{label}={project}", f"{name}-net")
            docker("run", "-d", "--network", f"{name}-net", "--name", name, "--label", f"{label}={project}", image, "sleep", "600")
        harbor.remove_leftovers()
        assert ours() == []
        assert docker("container", "ls", "--filter", "name=keep-me", "--format", "{{.Names}}") == "keep-me"
    finally:
        docker("rm", "-f", "keep-me")
        docker("network", "rm", "keep-me-net")


def test_the_official_solution_passes(tmp_path):
    assert harbor.run_oracle(REGEX_LOG, trial="tb21-oracle", run_dir=tmp_path)


def test_the_graders_downloads_are_reachable_and_the_check_is_quick():
    started = time.monotonic()
    assert harbor.downloads_work()
    assert time.monotonic() - started < 15


@pytest.mark.parametrize("broken", ["https://pypi.org/no-such-page", "https://no-such-host.invalid/"])
def test_one_download_that_fails_fails_the_check(monkeypatch, broken):
    monkeypatch.setattr(harbor, "DOWNLOADS", (*harbor.DOWNLOADS, broken))
    assert not harbor.downloads_work()


def test_a_grader_reports_in_a_clean_container():
    assert harbor._grader_reports(REGEX_LOG)

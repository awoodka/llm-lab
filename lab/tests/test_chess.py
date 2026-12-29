"""One chess puzzle through Epoch's own code, against a stand-in model server that behaves in every way a model might."""

import json
import threading
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from lab.catalog import VllmParams
from lab.engines.vllm import VllmDialect
from lab.evals import chess
from lab.evals.proxy import FINAL_TOKENS, AgentProxy
from lab.evals.records import Graded, SetupFailed

pytestmark = pytest.mark.skipif(not chess._bin("inspect").exists(), reason="Epoch's puzzles are not installed")
PUZZLE = chess.suite().tasks[0]
RIGHT, WRONG = "d4d3", "d4d5"
LIMIT = 6000
REF = "qwen3.8-27b-w4a16-autoround-fast/64k-dflash2"


def move(answer: str, tokens: int = 50) -> dict:
    call = {"id": "c1", "type": "function", "function": {"name": "submit_answer", "arguments": json.dumps({"answer": answer})}}
    return {"message": {"role": "assistant", "content": None, "reasoning_content": "Rook.", "tool_calls": [call]}, "finish_reason": "tool_calls", "tokens": tokens}


def think(tokens: int) -> dict:
    return {"message": {"role": "assistant", "content": "", "reasoning_content": "hm " * tokens}, "finish_reason": "length", "tokens": tokens}


def talk() -> dict:
    return {"message": {"role": "assistant", "content": "I would play the rook."}, "finish_reason": "stop", "tokens": 500}


class Model:
    """Answers each request with `plays(request, how many came before)`: a reply, an HTTP status, or "drop" or "hang"."""

    def __init__(self, plays):
        self.asked: list[dict] = []
        model = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def reply(self, data, status=200):
                body = json.dumps(data).encode()
                self.send_response(status)
                self.send_header("content-length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                self.reply({})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["content-length"])))
                words = sum(len(str(m.get(k) or "").split()) for m in body["messages"] for k in ("content", "reasoning_content"))
                if self.path == "/tokenize":
                    return self.reply({"count": words})
                if body["max_tokens"] == 1:
                    return self.reply({})
                model.asked.append(body)
                play = plays(body, len(model.asked) - 1)
                if play == "hang":
                    time.sleep(30)
                if play in ("drop", "hang"):
                    return self.connection.close()
                if isinstance(play, tuple):
                    return self.reply({"error": {"message": play[1]}}, play[0])
                self.reply({"id": "x", "object": "chat.completion", "created": 1, "model": "m", "choices": [
                    {"index": 0, "message": play["message"], "finish_reason": play["finish_reason"]}],
                    "usage": {"prompt_tokens": words, "completion_tokens": play["tokens"], "total_tokens": words + play["tokens"]}})

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.http.server_port}"


@contextmanager
def serving(plays):
    model = Model(plays)
    threading.Thread(target=model.http.serve_forever, daemon=True).start()
    try:
        yield model
    finally:
        model.http.shutdown()
        model.http.server_close()


def run(tmp_path, plays, *, alive=True, tokens=LIMIT):
    (tmp_path / "logs").mkdir(exist_ok=True)
    with serving(plays) as model:
        dialect = VllmDialect(REF, tmp_path, VllmParams(launcher="s.sh", launcher_commit="abc", ctx=65536, gpu_util=0.9))
        out = chess.run_try(PUZZLE, trial="t", run_dir=tmp_path, upstream=model.url, dialect=dialect, model_name=REF, ctx=65536,
                            server_alive=lambda: alive, energy_j=lambda: 0.0, tokens=tokens)
    return out, model


@pytest.mark.parametrize(("answer", "passed"), [(RIGHT, True), (WRONG, False), ("Rdd3", True), ("Rd3", False), ("resign", False)])
def test_a_move_is_graded_by_epochs_rules(tmp_path, answer, passed):
    out, model = run(tmp_path, lambda body, n: move(answer))
    assert isinstance(out, Graded) and out.passed is passed and not out.timed_out and out.error_type is None
    assert out.turns == 1 and out.usage.completion_tokens == 50 and out.grade_s > 0
    (asked,) = model.asked
    assert asked["model"] == REF and asked["max_tokens"] == LIMIT and "chat_template_kwargs" not in asked


def test_a_model_at_its_limit_keeps_its_thoughts_and_must_name_a_move(tmp_path):
    out, model = run(tmp_path, lambda body, n: move(RIGHT) if n else think(body["max_tokens"]))
    assert isinstance(out, Graded) and out.passed and out.timed_out and out.error_type is None
    first, final = model.asked
    assert first["max_tokens"] == LIMIT and final["max_tokens"] == FINAL_TOKENS
    assert final["tool_choice"]["function"]["name"] == "submit_answer" and final["chat_template_kwargs"] == {"enable_thinking": False}
    assert any("hm hm" in (m.get("reasoning_content") or "") for m in final["messages"])


def test_a_model_may_fill_its_own_context_and_still_has_room_for_its_move(tmp_path):
    out, model = run(tmp_path, lambda body, n: move(RIGHT) if n else think(body["max_tokens"]), tokens=None)
    first, final = model.asked
    assert first["max_tokens"] == 65536 - 4000 and out.timed_out and out.passed
    assert final["max_tokens"] == FINAL_TOKENS, "the thoughts and the prompt left enough"


def test_the_limit_counts_every_reply_of_a_puzzle(tmp_path):
    out, model = run(tmp_path, lambda body, n: talk() if n < 2 else move(RIGHT))
    assert isinstance(out, Graded) and out.passed and not out.timed_out and out.turns == 3
    assert [a["max_tokens"] for a in model.asked] == [LIMIT, LIMIT - 500, LIMIT - 1000]


def test_no_move_at_all_is_wrong_and_says_so(tmp_path):
    out, _ = run(tmp_path, lambda body, n: talk())
    assert isinstance(out, Graded) and not out.passed and out.error_type == "NoMove"


def test_a_reply_the_server_cannot_read_is_the_models_own_failure(tmp_path):
    out, model = run(tmp_path, lambda body, n: (500, "The model produced output that does not match the expected format"))
    assert isinstance(out, Graded) and not out.passed and out.error_type == "MalformedReply"
    assert len(model.asked) == 1, "a second answer would be a second try"


def test_a_server_error_is_not_the_models_failure_and_is_not_asked_again(tmp_path):
    out, model = run(tmp_path, lambda body, n: (500, "out of memory"))
    assert out == SetupFailed(cause="environment", error_type="InspectError") and len(model.asked) == 1


def test_a_puzzle_whose_tokens_were_miscounted_has_no_result(tmp_path, monkeypatch):
    """The proxy says that nothing is left while Inspect still counts some, so nobody asks the model for its move."""
    monkeypatch.setattr(AgentProxy, "allowance", lambda self, body, prompt_tokens: 0 if self.entries else 500)
    out, _ = run(tmp_path, lambda body, n: talk())
    assert out == SetupFailed(cause="environment", error_type="TokensMiscounted")


def test_a_puzzle_needs_no_internet(tmp_path, monkeypatch):
    for name in ("http_proxy", "https_proxy"):
        monkeypatch.setenv(name, "http://127.0.0.1:9")
    monkeypatch.setattr(chess, "KEPT_ENV", (*chess.KEPT_ENV, "http_proxy", "https_proxy", "no_proxy"))
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    assert chess._grader_works()
    out, _ = run(tmp_path, lambda body, n: move(RIGHT))
    assert isinstance(out, Graded) and out.passed


@pytest.mark.parametrize("alive", [True, False])
def test_a_server_that_drops_the_answer_is_not_the_models_failure(tmp_path, alive):
    out, _ = run(tmp_path, lambda body, n: "drop", alive=alive)
    assert out == SetupFailed(cause="model_server", error_type="ServerLost")


def test_a_puzzle_that_never_ends_is_stopped(tmp_path, monkeypatch):
    monkeypatch.setattr(chess, "DEADLINE_S", 6.0)
    started = time.monotonic()
    out, _ = run(tmp_path, lambda body, n: "hang")
    assert out == SetupFailed(cause="stuck") and time.monotonic() - started < 15


def test_the_grader_check_passes_on_the_pinned_puzzles():
    assert chess._pinned() and chess._grader_works()


class Session:
    ref = REF

    def __init__(self, path, url):
        self.url, self.dialect = url, VllmDialect(REF, path, VllmParams(launcher="s.sh", launcher_commit="abc", ctx=65536, gpu_util=0.9))
        self.rd = type("Rd", (), {"path": path})
        self.cfg = type("Cfg", (), {"params": self.dialect.params})
        self.telemetry = type("T", (), {"energy_j": staticmethod(lambda: 0.0)})

    def alive(self) -> bool:
        return True


@pytest.mark.parametrize(("plays", "problem"), [
    (lambda body, n: move(WRONG) if n % 2 else think(body["max_tokens"]), None),
    (lambda body, n: talk(), "named no move"),
    (lambda body, n: move(WRONG) if n % 2 else {**think(body["max_tokens"]), "message": {"role": "assistant", "content": ""}}, "lost its thoughts"),
])
def test_the_preflight_cuts_a_model_off_and_wants_a_move(tmp_path, monkeypatch, plays, problem):
    monkeypatch.setattr(chess, "PREFLIGHT_TRIES", 1)
    (tmp_path / "logs").mkdir()
    with serving(plays) as model:
        if problem is None:
            chess.preflight(Session(tmp_path, model.url))
        else:
            with pytest.raises(chess.PreflightFailed, match=problem):
                chess.preflight(Session(tmp_path, model.url))

"""The capping proxy against a stand-in vLLM server.

The fake speaks the three endpoints the proxy uses and records what it was sent, so the tests can assert
what reached the model: the config's own sampling, and an answer sized by the cap.
"""

import json
import select
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import pytest

from lab.catalog import VllmParams
from lab.engines.vllm import VllmDialect
from lab.evals.cap import CAP_TOKENS, Cap
from lab.evals.drivers.base import Outcome, Task
from lab.evals.proxy import AllowanceProxy
from lab.evals.registry import Benchmark
from lab.evals.runner import EvalSession

QWEN = Cap(ctx=65536)


class FakeServer:
    """A model server stand-in: one token per word, and an answer that stops on the size it was given.

    Like vLLM it renders and counts in one route, has no `/apply-template` or `/props`, answers `/health`
    with an empty body, and reports cached tokens only for a `cache_salt` it has already seen, so a proxy
    that reuses a salt across tasks is caught here. `misreport` skews the count it reports.
    """

    def __init__(self):
        self.seen: list[dict] = []
        self.fail_with: int | None = None
        self.fail_message = "upstream said no"
        self.misreport = 0
        #: Work on every completion until the caller hangs up, and note when it did.
        self.endless = False
        self.hung_up_at: list[float] = []
        #: Drop the connection instead of answering, as a server that dies does.
        self.drops = False
        self.reports_reasoning = True
        #: Still running, with a dead engine behind it.
        self.sick = False
        self.salts_seen: set[str] = set()
        proxy_self = self

        def render(body) -> str:
            text = " ".join(m["content"] for m in body["messages"])
            if body.get("tools"):
                text += " " + " ".join(["tooldef"] * 10)
            return text

        def tokens(text: str) -> list[int]:
            return list(range(10, 10 + len(text.split())))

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
                if self.path == "/health":
                    self.send_response(503 if proxy_self.sick else 200)
                    self.send_header("content-length", "0")
                    self.end_headers()
                    return
                if self.path != "/v1/models":
                    return self._json(404, {"object": "error", "message": "Not Found"})
                return self._json(200, {"data": [{"id": "m", "max_model_len": 65536, "root": "/home/alex/w"}]})

            def do_POST(self):  # noqa: N802
                body = json.loads(self.rfile.read(int(self.headers["content-length"])) or b"{}")
                if self.path == "/apply-template":
                    return self._json(404, {"object": "error", "message": "Not Found"})
                if self.path == "/tokenize":
                    # One call: the template is applied here, so tools and kwargs are already counted.
                    n = len(tokens(render(body)))
                    return self._json(200, {"count": n, "max_model_len": 65536, "tokens": list(range(n))})
                proxy_self.seen.append(body)
                prompt = len(tokens(render(body))) + proxy_self.misreport
                if proxy_self.fail_with:
                    return self._json(proxy_self.fail_with, {"error": proxy_self.fail_message})
                if proxy_self.drops:
                    self.close_connection = True
                    return
                if proxy_self.endless:
                    select.select([self.connection], [], [], 20)
                    if self.connection.recv(1, socket.MSG_PEEK) == b"":
                        proxy_self.hung_up_at.append(time.monotonic())
                    self.close_connection = True
                    return
                asked = body["max_tokens"]
                # Long allowances finish; short ones run out, which is what a length stop means.
                completion, finish = (12, "stop") if asked > 100 else (asked, "length")
                if body.get("stream"):
                    return self._stream(prompt, completion, finish)
                # Thinking arrives apart from the answer, with its tokens counted in usage.
                message = {"role": "assistant", "reasoning": "maybe \\boxed{70}", "content": "\\boxed{12}"}
                salt = body.get("cache_salt")
                cached = 3 if salt in proxy_self.salts_seen else 0
                proxy_self.salts_seen.add(salt)
                answer = {
                    "id": "chatcmpl-1", "model": "fake",
                    "choices": [{"index": 0, "message": message, "finish_reason": finish}],
                    "usage": {"prompt_tokens": prompt, "completion_tokens": completion, "prompt_tokens_details": {"cached_tokens": cached},
                              "completion_tokens_details": {"reasoning_tokens": 7}},
                }
                if not proxy_self.reports_reasoning:
                    del answer["usage"]["completion_tokens_details"]
                return self._json(200, answer)

            def _stream(self, prompt, completion, finish):
                self.send_response(200)
                self.send_header("content-type", "text/event-stream")
                self.send_header("connection", "close")
                self.end_headers()
                self.close_connection = True
                usage = {"prompt_tokens": prompt, "completion_tokens": completion, "completion_tokens_details": {"reasoning_tokens": 7}}
                for piece in ({"choices": [{"delta": {"content": "ok"}}]},
                              {"choices": [{"delta": {}, "finish_reason": finish}]},
                              {"choices": [], "usage": usage}):
                    self.wfile.write(f"data: {json.dumps(piece)}\n\n".encode())
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.http.daemon_threads = True
        threading.Thread(target=self.http.serve_forever, args=(0.01,), daemon=True).start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.http.server_address[1]}"

    def close(self) -> None:
        self.http.shutdown()
        self.http.server_close()


@pytest.fixture
def upstream():
    server = FakeServer()
    yield server
    server.close()


@pytest.fixture
def dialect(tmp_path):
    return VllmDialect(served_model="m", weights_dir=tmp_path, params=VllmParams(launcher="single-user/start_qwen.sh", launcher_commit="a" * 40))


@pytest.fixture
def proxy(upstream, dialect, tmp_path):
    p = AllowanceProxy(upstream.url, QWEN, dialect=dialect, log_path=tmp_path / "requests.jsonl")
    with p:
        yield p


def chat(proxy: AllowanceProxy, words: int, **extra) -> httpx.Response:
    body = {"model": "m", "messages": [{"role": "user", "content": " ".join(["word"] * words)}], **extra}
    headers = {k: v for k, v in [("x-lab-task", extra.pop("task", None))] if v}
    return httpx.post(f"{proxy.base_url}/chat/completions", json=body, headers=headers, timeout=30)


def test_the_answer_is_sized_by_the_cap_and_sampling_is_left_alone(proxy, upstream):
    r = chat(proxy, words=8000, temperature=0.0, top_p=0.1, seed=7, max_tokens=99999)
    assert r.status_code == 200
    sent = upstream.seen[-1]
    assert sent["max_tokens"] == CAP_TOKENS
    assert not {"temperature", "top_p", "seed"} & sent.keys(), "the config's launch flags decide sampling"
    assert sent["messages"][0]["role"] == "user"


def test_a_prompt_that_fills_the_context_is_answered_as_unfinished_without_asking_the_model(proxy, upstream):
    r = chat(proxy, words=65536)  # no context left
    assert r.status_code == 200
    assert r.json()["choices"][0]["finish_reason"] == "length"
    assert r.json()["choices"][0]["message"]["content"] == ""
    assert upstream.seen == [], "nothing was sent to the model"
    assert proxy.stats.totals().length_stops == 1


def test_per_task_numbers_and_the_request_log_are_what_the_run_publishes(proxy, upstream, tmp_path):
    chat(proxy, words=100, task="demo:1")
    chat(proxy, words=100, task="demo:2")
    with proxy.task("demo:3"):
        chat(proxy, words=100)  # an agent that sets no header still lands on the right task

    assert set(proxy.stats.tasks) == {"demo:1", "demo:2", "demo:3"}
    one = proxy.stats.for_task("demo:1")
    assert one.requests == 1 and one.completion_tokens == 12 and one.prompt_tokens == 100
    assert one.allowance_tokens > 0 and one.seconds > 0
    assert proxy.stats.totals().requests == 3

    lines = [json.loads(x) for x in (tmp_path / "requests.jsonl").read_text().splitlines()]
    assert [x["task"] for x in lines] == ["demo:1", "demo:2", "demo:3"]
    assert lines[0]["prompt_tokens"] == 100
    assert lines[0]["finish_reason"] == "stop"
    assert lines[0]["cached_tokens"] == 0, "a first request of a task has nothing cached to inherit"
    assert lines[0]["predicted_per_second"] is None, "vLLM reports no per-request timings"


def test_an_answer_that_hits_the_cap_is_counted_as_a_length_stop(upstream, dialect, tmp_path):
    with AllowanceProxy(upstream.url, Cap(ctx=65536, tokens=6), dialect=dialect, log_path=tmp_path / "r.jsonl") as proxy:
        r = chat(proxy, words=100, task="demo:1")
        assert r.json()["choices"][0]["finish_reason"] == "length"
        assert upstream.seen[-1]["max_tokens"] == 6
        assert proxy.stats.for_task("demo:1").length_stops == 1


def test_a_long_prompt_gets_the_context_it_leaves_when_that_is_less_than_the_cap(proxy, upstream):
    chat(proxy, words=40000)
    assert upstream.seen[-1]["max_tokens"] == 65536 - 40000


def test_tools_count_toward_the_prompt(proxy, upstream):
    plain = chat(proxy, words=40000)
    with_tools = chat(proxy, words=40000, tools=[{"type": "function", "function": {"name": "f"}}])
    assert plain.status_code == with_tools.status_code == 200
    assert upstream.seen[-1]["max_tokens"] < upstream.seen[0]["max_tokens"], "the tool definitions took room"
    assert upstream.seen[-1]["tools"], "tools still reach the model"


def test_streaming_relays_the_chunks_and_still_records_usage(proxy, upstream):
    with httpx.stream(
        "POST", f"{proxy.base_url}/chat/completions",
        json={"model": "m", "messages": [{"role": "user", "content": "hi"}], "stream": True},
        headers={"x-lab-task": "other:7"}, timeout=30,
    ) as r:
        body = "".join(r.iter_text())
    assert "data: [DONE]" in body
    assert r.headers["x-lab-allowance"], "sized before the first byte, so a streaming harness can record it too"
    assert proxy.count_mismatches == 0
    stats = proxy.stats.for_task("other:7")
    assert stats.requests == 1 and stats.completion_tokens == 12 and stats.length_stops == 0
    assert stats.reasoning_tokens == 7 and stats.reasoning_reported, "vLLM's count survives streaming"


def test_an_upstream_failure_is_reported_and_recorded(proxy, upstream):
    upstream.fail_with = 503
    r = chat(proxy, words=100, task="other:9")
    assert r.status_code == 503
    assert proxy.stats.for_task("other:9").errors == 1


def test_health_and_models_pass_through(proxy, upstream):
    """Relayed verbatim, including an engine's own 404s: the proxy speaks for the server, not over it."""
    assert httpx.get(f"http://127.0.0.1:{proxy.port}/health", timeout=10).status_code == 200
    assert httpx.post(f"{proxy.base_url}/embeddings", json={}, timeout=10).status_code == 404


def test_a_count_the_server_disagrees_with_is_logged_not_trusted(proxy, upstream, tmp_path):
    upstream.misreport = 1
    chat(proxy, words=100, task="demo:2")
    assert proxy.count_mismatches == 1
    line = json.loads((tmp_path / "requests.jsonl").read_text().splitlines()[-1])
    assert line["count_mismatch"] is True
    assert (line["prompt_tokens"], line["server_prompt_tokens"]) == (100, 101)


class EchoDriver:
    key = "demo"

    def grade(self, task: Task, answer: str) -> Outcome:
        return Outcome(score=float(answer == task.answer), extracted=answer)


class GenerousDriver:
    key = "demo"

    def grade(self, task: Task, answer: str) -> Outcome:
        return Outcome(score=1.0)


DEMO = Benchmark("demo", "Demo", "quick", 1, "accuracy")


def test_the_runner_keeps_the_reply_it_graded_and_the_allowance_it_was_given(proxy, upstream, monkeypatch):
    monkeypatch.setattr("lab.evals.runner.get_driver", lambda key: EchoDriver())
    session = EvalSession(proxy, checkpoint=None, model_name="m", deadline=None, request_timeout=30)
    task = Task(id="demo/1", messages=[{"role": "user", "content": " ".join(["word"] * 100)}], answer="maybe \\boxed{70}")
    record, reply = session.answer(DEMO, task, 1)

    assert reply == {"reasoning": "maybe \\boxed{70}", "content": "\\boxed{12}"}, "the transcript holds both"
    assert record.reasoning_tokens == 7, "the server's count"
    assert (record.extracted, record.score) == ("\\boxed{12}", 0.0), "only the answer is graded, never the thinking"
    assert record.prompt_tokens == 100
    assert record.allowance == upstream.seen[-1]["max_tokens"], "the size that was enforced, not a recomputation"


def test_an_answer_cut_off_by_the_cap_scores_zero_whatever_the_grader_says(upstream, dialect, monkeypatch, tmp_path):
    monkeypatch.setattr("lab.evals.runner.get_driver", lambda key: GenerousDriver())
    task = Task(id="demo/1", messages=[{"role": "user", "content": "word"}], answer="")
    with AllowanceProxy(upstream.url, Cap(ctx=65536, tokens=6), dialect=dialect, log_path=tmp_path / "r.jsonl") as proxy:
        record, _ = EvalSession(proxy, checkpoint=None, model_name="m", deadline=None, request_timeout=30).answer(DEMO, task, 1)
    assert (record.finish_reason, record.score, record.allowance) == ("length", 0.0, 6)


def test_the_turns_of_one_task_share_a_cache_scope_and_other_tasks_do_not(proxy, upstream):
    for turn in range(3):
        chat(proxy, words=8000 + turn * 100, task="demo:multi_0#1")
    chat(proxy, words=8000, task="demo:multi_1#1")
    assert [b["max_tokens"] for b in upstream.seen] == [CAP_TOKENS] * 4, "every request gets the same cap"
    salts = [b["cache_salt"] for b in upstream.seen]
    assert len(set(salts[:3])) == 1 and salts[3] != salts[0], "one salt for a task's turns, a different one for the next task"


def test_a_harness_can_never_choose_how_the_model_samples(proxy, upstream):
    """Whatever the harness asks for, the config's launch flags decide."""
    chat(proxy, words=100, temperature=0.001, top_p=0.5, seed=7, response_format={"type": "json_object"},
         repetition_penalty=1.2, ignore_eos=True, min_tokens=500,
         tools=[{"type": "function", "function": {"name": "f"}}], tool_choice="auto",
         chat_template_kwargs={"enable_thinking": False})
    sent = upstream.seen[-1]
    # Constrained decoding would put one row's numbers on a different footing from every other row's.
    for field in ("temperature", "top_p", "seed", "response_format", "min_tokens", "repetition_penalty", "ignore_eos"):
        assert field not in sent, f"{field} reached the model"
    assert sent["tools"] and sent["tool_choice"] == "auto", "what the task is allowed to do still gets through"
    assert sent["chat_template_kwargs"] == {"enable_thinking": False}
    assert sent["max_tokens"] > 0, "the proxy sets the size itself"


def test_a_retry_after_an_infrastructure_failure_starts_cold(proxy, upstream):
    """reset_task starts the attempt over, so it must not inherit the cache it already warmed."""
    chat(proxy, words=100, task="other:1")
    before = proxy.scope("other:1")
    proxy.reset_task("other:1")
    assert proxy.scope("other:1") != before
    chat(proxy, words=100, task="other:1")
    assert upstream.seen[-1]["cache_salt"] != upstream.seen[0]["cache_salt"]
    assert proxy.stats.for_task("other:1").requests == 1, "the retry starts the task's accounting over"


def _log(path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


@pytest.mark.parametrize("stream", [False, True])
def test_a_harness_that_hangs_up_stops_the_model(proxy, upstream, tmp_path, stream):
    upstream.endless = True
    with pytest.raises(httpx.ReadTimeout):
        httpx.post(f"{proxy.base_url}/chat/completions", timeout=1, headers={"x-lab-task": "demo:1"},
                   json={"model": "m", "messages": [{"role": "user", "content": "hi"}], "stream": stream})
    gave_up = time.monotonic()
    while not (upstream.hung_up_at and (tmp_path / "requests.jsonl").read_text()) and time.monotonic() < gave_up + 5:
        time.sleep(0.05)
    assert upstream.hung_up_at and upstream.hung_up_at[0] - gave_up < 1, "the model's server saw the connection close"
    (line,) = _log(tmp_path / "requests.jsonl")
    assert line["cancelled"] and line["seconds"] == pytest.approx(1, abs=0.5) and "error" not in line

    upstream.endless = False
    assert chat(proxy, words=5).status_code == 200


def test_an_agent_with_no_room_left_gets_the_error_that_makes_it_shorten_its_history(proxy, upstream, tmp_path):
    with proxy.agent_try("tb21-a", tmp_path / "replies.jsonl") as agent:
        r = chat(proxy, words=65536)
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "context_length_exceeded"
    assert "maximum context length is 65536 tokens" in r.json()["error"]["message"], "litellm reads the words, not the code"
    assert upstream.seen == [], "nothing was sent to the model"
    assert (agent.usage.requests, agent.usage.errors, agent.usage.cap_hits) == (1, 0, 0)
    assert chat(proxy, words=65536).status_code == 200, "a benchmark question still gets its unfinished answer"


def test_an_agents_try_adds_up_and_keeps_every_reply(proxy, upstream, tmp_path):
    chat(proxy, words=1, task="demo:1")
    with proxy.agent_try("tb21-a", tmp_path / "a.jsonl") as a:
        chat(proxy, words=100)
        chat(proxy, words=200)
        upstream.fail_with = 500
        chat(proxy, words=300)
    upstream.fail_with = None
    with proxy.agent_try("tb21-b", tmp_path / "b.jsonl") as b:
        chat(proxy, words=5)

    u = a.usage
    assert (u.requests, u.prompt_tokens, u.completion_tokens, u.cached_tokens, u.reasoning_tokens) == (3, 300, 24, 3, 14)
    assert (u.errors, u.cancelled, u.cap_hits) == (1, 0, 0) and u.request_s > 0
    assert not a.server_lost, "a server that answers 500 is still there"
    assert b.usage.requests == 1 and b.usage.cached_tokens == 0, "a new try starts cold"

    replies = [line["reply"] for line in _log(tmp_path / "a.jsonl")]
    assert [r["choices"][0]["message"]["content"] for r in replies[:2]] == ["\\boxed{12}"] * 2
    assert "upstream said no" in replies[2]
    assert "reply" not in _log(tmp_path / "requests.jsonl")[1], "the shared log holds sizes, never text"


def test_a_dropped_connection_means_the_server_was_lost(proxy, upstream, tmp_path):
    upstream.drops = True
    with proxy.agent_try("tb21-a", tmp_path / "replies.jsonl") as agent:
        assert chat(proxy, words=5).status_code == 502
    assert agent.server_lost and agent.usage.errors == 1


def test_a_missing_count_is_unknown_rather_than_zero(proxy, upstream, tmp_path):
    with proxy.agent_try("tb21-a", tmp_path / "replies.jsonl") as agent:
        chat(proxy, words=5)
        upstream.reports_reasoning = False  # and this dialect has no way to count it either
        chat(proxy, words=5)
    assert agent.usage.reasoning_tokens is None and agent.usage.cached_tokens == 3


def test_thinking_is_counted_by_the_dialect_only_when_the_server_does_not_report_it(proxy, upstream, tmp_path, monkeypatch):
    asked = []
    monkeypatch.setattr(proxy.dialect, "count_reasoning", lambda client, upstream, text: asked.append(text) or 5, raising=False)
    with proxy.agent_try("tb21-a", tmp_path / "replies.jsonl") as agent:
        chat(proxy, words=5)
        assert asked == []
        upstream.reports_reasoning = False
        chat(proxy, words=5)
    assert asked == ["maybe \\boxed{70}"] and agent.usage.reasoning_tokens == 7 + 5


def test_an_agent_cannot_change_how_hard_the_model_thinks(proxy, upstream, tmp_path):
    with proxy.agent_try("tb21-a", tmp_path / "replies.jsonl"):
        chat(proxy, words=5, chat_template_kwargs={"reasoning_effort": "low"})
    assert "chat_template_kwargs" not in upstream.seen[-1]

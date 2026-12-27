"""One try's proxy against a stand-in vLLM server, which records what it was sent, so the tests can assert what reached
the model."""

import json
import select
import socket
import threading
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import pytest

from lab.catalog import VllmParams
from lab.engines.vllm import VllmDialect
from lab.tbench.proxy import CAP_TOKENS, AgentProxy

CTX = 65536


class FakeServer:
    """A model server stand-in: one token per word, and an answer that stops on the size it was given.

    Like vLLM it renders and counts in one route, answers `/health` with an empty body, and reports cached tokens only
    for a `cache_salt` it has already seen, so a proxy that reuses a salt across tries is caught here.
    """

    def __init__(self):
        self.seen: list[dict] = []
        self.fail_with: int | None = None
        self.fail_message = "upstream said no"
        #: Work on every completion until the caller hangs up, and note when it did.
        self.endless = False
        self.hung_up_at: list[float] = []
        #: Drop the connection instead of answering, as a server that dies does.
        self.drops = False
        self.reports_reasoning = True
        #: Still running, with a dead engine behind it.
        self.sick = False
        self.salts_seen: set[str] = set()
        fake = self

        def words(body) -> int:
            return sum(len(m["content"].split()) for m in body["messages"])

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
                assert self.path == "/health"
                self.send_response(503 if fake.sick else 200)
                self.send_header("content-length", "0")
                self.end_headers()

            def do_POST(self):  # noqa: N802
                body = json.loads(self.rfile.read(int(self.headers["content-length"])) or b"{}")
                if self.path == "/tokenize":
                    return self._json(200, {"count": words(body), "max_model_len": 65536})
                fake.seen.append(body)
                if fake.fail_with:
                    return self._json(fake.fail_with, {"error": fake.fail_message})
                if fake.drops:
                    self.close_connection = True
                    return
                if fake.endless:
                    select.select([self.connection], [], [], 20)
                    if self.connection.recv(1, socket.MSG_PEEK) == b"":
                        fake.hung_up_at.append(time.monotonic())
                    self.close_connection = True
                    return
                asked = body["max_tokens"]
                # Long allowances finish; short ones run out, which is what a length stop means.
                completion, finish = (12, "stop") if asked > 100 else (asked, "length")
                # Thinking arrives apart from the answer, with its tokens counted in usage.
                message = {"role": "assistant", "reasoning_content": "maybe \\boxed{70}", "content": "\\boxed{12}"}
                salt = body.get("cache_salt")
                cached = 3 if salt in fake.salts_seen else 0
                fake.salts_seen.add(salt)
                answer = {
                    "id": "chatcmpl-1", "model": "fake",
                    "choices": [{"index": 0, "message": message, "finish_reason": finish}],
                    "usage": {"prompt_tokens": words(body), "completion_tokens": completion, "prompt_tokens_details": {"cached_tokens": cached},
                              "completion_tokens_details": {"reasoning_tokens": 7}},
                }
                if not fake.reports_reasoning:
                    del answer["usage"]["completion_tokens_details"]
                return self._json(200, answer)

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
def a_try(upstream, dialect, tmp_path):
    """`with a_try(name) as proxy`: the proxy of one try. All of them share requests.jsonl, and each has its own replies."""

    @contextmanager
    def make(name: str):
        with AgentProxy(upstream.url, dialect, CTX, trial=name, log=tmp_path / "requests.jsonl", replies=tmp_path / f"{name}.jsonl") as p:
            yield p

    return make


@pytest.fixture
def proxy(a_try):
    with a_try("tb21-a") as p:
        yield p


def chat(proxy: AgentProxy, words: int, **extra) -> httpx.Response:
    body = {"model": "m", "messages": [{"role": "user", "content": " ".join(["word"] * words)}], **extra}
    return httpx.post(f"{proxy.base_url}/chat/completions", json=body, timeout=30)


def lines(path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_the_agent_decides_what_is_asked_and_never_how_the_model_answers(proxy, upstream):
    r = chat(proxy, words=8000, tools=[{"type": "function", "function": {"name": "f"}}], temperature=0.001, top_p=0.5, seed=7,
             response_format={"type": "json_object"}, repetition_penalty=1.2, ignore_eos=True, min_tokens=500, max_tokens=99999,
             chat_template_kwargs={"reasoning_effort": "low"})
    assert r.status_code == 200
    (sent,) = upstream.seen
    assert sent.keys() == {"model", "messages", "tools", "max_tokens", "cache_salt"}
    assert sent["max_tokens"] == CAP_TOKENS


def test_a_long_prompt_gets_the_context_it_leaves_when_that_is_less_than_the_cap(proxy, upstream):
    chat(proxy, words=40000)
    assert upstream.seen[-1]["max_tokens"] == CTX - 40000
    assert proxy.usage.cap_hits == 0
    chat(proxy, words=CTX - 6)
    assert upstream.seen[-1]["max_tokens"] == 6
    assert proxy.usage.cap_hits == 1, "an answer that ran out of room"


def test_an_agent_with_no_room_left_gets_the_error_that_makes_it_shorten_its_history(proxy, upstream):
    r = chat(proxy, words=CTX)
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "context_length_exceeded"
    assert "maximum context length is 65536 tokens" in r.json()["error"]["message"], "litellm reads the words, not the code"
    assert upstream.seen == [], "nothing was sent to the model"
    assert (proxy.usage.requests, proxy.usage.errors, proxy.usage.cap_hits) == (1, 0, 0)


def test_a_try_adds_up_and_keeps_every_reply(a_try, upstream, tmp_path):
    with a_try("tb21-a") as a:
        chat(a, words=100)
        chat(a, words=200)
        upstream.fail_with = 500
        assert chat(a, words=300).status_code == 500
    upstream.fail_with = None
    with a_try("tb21-b") as b:
        chat(b, words=5)

    u = a.usage
    assert (u.requests, u.prompt_tokens, u.completion_tokens, u.cached_tokens, u.reasoning_tokens) == (3, 300, 24, 3, 14)
    assert (u.errors, u.cancelled, u.cap_hits) == (1, 0, 0) and u.request_s > 0
    assert not a.server_lost, "a server that answers 500 is still there"
    assert b.usage.requests == 1 and b.usage.cached_tokens == 0, "a new try starts cold"

    replies = [line["reply"] for line in lines(tmp_path / "tb21-a.jsonl")]
    assert [r["choices"][0]["message"]["content"] for r in replies[:2]] == ["\\boxed{12}"] * 2
    assert "upstream said no" in replies[2]
    log = lines(tmp_path / "requests.jsonl")
    assert [line["task"] for line in log] == ["tb21-a"] * 3 + ["tb21-b"]
    assert (log[0]["prompt_tokens"], log[0]["server_prompt_tokens"], log[0]["finish_reason"]) == (100, 100, "stop")
    assert not any("reply" in line for line in log), "the shared log holds sizes, never text"


def test_a_dropped_connection_means_the_server_was_lost(proxy, upstream):
    upstream.drops = True
    assert chat(proxy, words=5).status_code == 502
    assert proxy.server_lost and proxy.usage.errors == 1


def test_an_agent_that_hangs_up_stops_the_model(proxy, upstream):
    upstream.endless = True
    with pytest.raises(httpx.ReadTimeout):
        httpx.post(f"{proxy.base_url}/chat/completions", timeout=1, json={"model": "m", "messages": [{"role": "user", "content": "hi"}]})
    gave_up = time.monotonic()
    while not (upstream.hung_up_at and proxy.entries) and time.monotonic() < gave_up + 5:
        time.sleep(0.05)
    assert upstream.hung_up_at and upstream.hung_up_at[0] - gave_up < 1, "the model's server saw the connection close"
    (entry,) = proxy.entries
    assert entry["cancelled"] and entry["seconds"] == pytest.approx(1, abs=0.5) and "error" not in entry
    assert (proxy.usage.requests, proxy.usage.cancelled, proxy.usage.errors) == (1, 1, 0) and not proxy.server_lost

    upstream.endless = False
    assert chat(proxy, words=5).status_code == 200


def test_a_missing_count_is_unknown_rather_than_zero(proxy, upstream):
    chat(proxy, words=5)
    upstream.reports_reasoning = False  # and this dialect has no way to count it either
    chat(proxy, words=5)
    assert proxy.usage.reasoning_tokens is None and proxy.usage.cached_tokens == 3


def test_thinking_is_counted_by_the_dialect_only_when_the_server_does_not_report_it(proxy, upstream, monkeypatch):
    asked = []
    monkeypatch.setattr(proxy.dialect, "count_reasoning", lambda client, upstream, text: asked.append(text) or 5, raising=False)
    chat(proxy, words=5)
    assert asked == []
    upstream.reports_reasoning = False
    chat(proxy, words=5)
    assert asked == ["maybe \\boxed{70}"] and proxy.usage.reasoning_tokens == 7 + 5

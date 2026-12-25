"""One place where the answer cap is enforced: an OpenAI-compatible proxy in front of the
config's own server.

Harnesses talk to the proxy, never to the model's server, so every benchmark is sized the same way and
every request lands in one log. Three rules the proxy keeps:

- **It never changes how the model samples.** Sampling fields are stripped from each request, so what
  runs is what the config was launched with (`/props` records it in the run).
- **It keeps one task's prompt cache to itself.** Engines whose cache is shared across requests are
  given a per-task scope, so one task's time isn't shortened by another's cache (and a retry starts cold).
- **It sizes every answer.** `max_tokens` becomes the allowance for that prompt: the fixed cap, or the
  context left if that is less (lab.evals.cap). Thinking counts toward it, and a request that ends on
  `length` is an unfinished answer, which the benchmark scores as wrong.

Prompt tokens are counted the way the server itself counts them, which is the one thing that differs
per engine: the config's `ServerDialect` does the counting, and which sampling fields to strip comes
from it too. Every answer is checked against the server's own `usage.prompt_tokens`, and a
disagreement is logged and counted rather than trusted — that check is what keeps a dialect honest.

Each answer carries `x-lab-prompt-tokens` and `x-lab-allowance` headers, so a harness records the size
that was actually enforced.

A harness that hangs up stops the model: the upstream connection is closed with it, so an answer nobody
waits for doesn't keep the GPU busy into the next task.
"""

import asyncio
import json
import socket
import threading
import time
from collections.abc import Coroutine, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx

from lab.engines.base import ServerDialect
from lab.evals.cap import Cap
from lab.tbench.records import Usage

#: Dropped because the proxy sets the answer's size itself.
LENGTH_FIELDS = frozenset({"max_tokens", "max_completion_tokens", "n_predict", "min_tokens"})
#: No read timeout: one answer at the full cap may take an hour on a slow config.
UPSTREAM_TIMEOUT = httpx.Timeout(connect=10.0, read=None, write=60.0, pool=60.0)
#: llama-server's HTTP 500 for a finished reply it can't take apart. The server is fine, the model wrote it wrong.
MALFORMED_REPLY = "The model produced output that does not match the expected"


@dataclass
class TaskStats:
    """What one task cost, for the per-benchmark operating numbers the run publishes."""

    requests: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    allowance_tokens: int = 0
    length_stops: int = 0
    errors: int = 0
    seconds: float = 0.0
    #: Thinking tokens, summed over the requests whose usage reported them (reasoning_requests of them).
    reasoning_tokens: int = 0
    reasoning_requests: int = 0

    def add(self, *, prompt: int, completion: int, allowance: int, finish: str | None, seconds: float, error: bool,
            reasoning: int | None = None) -> None:
        self.requests += 1
        self.prompt_tokens += prompt
        self.completion_tokens += completion
        self.allowance_tokens += allowance
        self.length_stops += finish == "length"
        self.errors += error
        self.seconds += seconds
        if reasoning is not None:
            self.reasoning_tokens += reasoning
            self.reasoning_requests += 1

    @property
    def reasoning_reported(self) -> bool:
        """Every request of the task came back with the server's thinking-token count."""
        return self.requests > 0 and self.reasoning_requests == self.requests


@dataclass
class ProxyStats:
    tasks: dict[str, TaskStats] = field(default_factory=dict)

    def for_task(self, task: str) -> TaskStats:
        return self.tasks.setdefault(task, TaskStats())

    def totals(self) -> TaskStats:
        total = TaskStats()
        for t in self.tasks.values():
            for k, v in asdict(t).items():
                setattr(total, k, getattr(total, k) + v)
        return total


@dataclass
class AgentTry:
    """What one agent did through the proxy: the log entry of each request, in the order they ended."""

    replies: Path
    entries: list[dict[str, Any]] = field(default_factory=list)

    @property
    def server_lost(self) -> bool:
        """The model's server refused or dropped a connection at least once."""
        return any(e.get("server_lost") for e in self.entries)

    @property
    def ended_malformed(self) -> bool:
        """The last request failed because the model's reply broke the model's own output format."""
        return bool(self.entries) and self.entries[-1].get("malformed_reply", False)

    @property
    def usage(self) -> Usage:
        """Tokens and seconds cover the requests the model answered. An abandoned one has no counts to add."""
        answered = [e for e in self.entries if "server_prompt_tokens" in e]

        def total(key: str) -> int | None:
            counts = [e[key] for e in answered]
            return None if None in counts else sum(counts)

        return Usage(
            requests=len(self.entries),
            prompt_tokens=sum(e["prompt_tokens"] for e in answered),
            completion_tokens=sum(e["completion_tokens"] for e in answered),
            cached_tokens=total("cached_tokens"),
            reasoning_tokens=total("reasoning_tokens"),
            request_s=round(sum(e["seconds"] for e in answered), 3),
            cap_hits=sum(e["finish_reason"] == "length" for e in answered),
            errors=sum("error" in e for e in self.entries),
            cancelled=sum("cancelled" in e for e in self.entries),
        )


class ClientGone(Exception):
    """The harness hung up before its answer was ready."""


class AllowanceProxy:
    """Serves `/v1/chat/completions` in front of `upstream`, sizing every answer.

    Start it inside the session that owns the GPU; `base_url` is what harnesses are pointed at.
    """

    def __init__(self, upstream: str, cap: Cap, *, dialect: ServerDialect,
                 log_path: Path | None = None, host: str = "127.0.0.1", port: int = 0):
        self.upstream = upstream.rstrip("/")
        self.cap = cap
        self.dialect = dialect
        #: Bumped when a task is retried, so its second attempt shares no cache with its first.
        self._epochs: dict[str, int] = {}
        self.stats = ProxyStats()
        self.current_task = "unknown"
        self._agent_tries: dict[str, AgentTry] = {}
        #: Answers whose server-reported prompt size differed from the proxy's count.
        self.count_mismatches = 0
        self._lock = threading.Lock()
        self._log = open(log_path, "a", buffering=1) if log_path else None  # noqa: SIM115 - closed in stop()
        self._client = httpx.Client(timeout=UPSTREAM_TIMEOUT)
        self._server = ThreadingHTTPServer((host, port), _make_handler(self))
        self._server.daemon_threads = True
        self._thread = threading.Thread(target=self._server.serve_forever, name="allowance-proxy", daemon=True)

    # -- lifecycle -------------------------------------------------------------
    def start(self) -> "AllowanceProxy":
        self._thread.start()
        return self

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._client.close()
        if self._log:
            self._log.close()

    def __enter__(self) -> "AllowanceProxy":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()

    @property
    def port(self) -> int:
        return self._server.server_address[1]

    @property
    def base_url(self) -> str:
        """OpenAI-compatible base URL, for harnesses that expect one."""
        host, port = self._server.server_address[0], self.port
        return f"http://{host}:{port}/v1"

    @contextmanager
    def task(self, task_id: str) -> Iterator[TaskStats]:
        """Attribute everything sent while this is open to `task_id`, for agents that can't set a header."""
        previous = self.current_task
        self.current_task = task_id
        try:
            yield self.stats.for_task(task_id)
        finally:
            self.current_task = previous

    @contextmanager
    def agent_try(self, name: str, replies: Path) -> Iterator[AgentTry]:
        """`task`, for one try of an agent. Every reply is kept in full in `replies`, which is private: it can
        hold benchmark solutions. A prompt that leaves no room gets the error agents shorten their history on,
        where a benchmark question gets an unfinished answer. `chat_template_kwargs` is dropped, because it can
        change how hard the model thinks."""
        self._agent_tries[name] = AgentTry(replies)
        try:
            with self.task(name):
                yield self._agent_tries[name]
        finally:
            del self._agent_tries[name]

    def serves_agent(self, task: str) -> bool:
        return task in self._agent_tries

    # -- request handling ------------------------------------------------------
    def prompt_tokens(self, body: dict[str, Any]) -> int:
        """Count the prompt the way this engine's server will build it."""
        return self.dialect.count_prompt(self._client, self.upstream, body)

    def reset_task(self, task: str) -> None:
        """Forget a task's requests, so a retry after an infrastructure failure starts cold."""
        with self._lock:
            self.stats.tasks.pop(task, None)
            self._epochs[task] = self._epochs.get(task, 0) + 1

    def scope(self, task: str) -> str:
        """The cache scope of this task's current attempt."""
        return f"{task}#{self._epochs.get(task, 0)}"

    def sized_body(self, body: dict[str, Any], allowance: int, scope: str) -> dict[str, Any]:
        dropped = self.dialect.sampling_fields | LENGTH_FIELDS | self.dialect.cache_scope(scope).keys()
        out = {k: v for k, v in body.items() if k not in dropped}
        out["max_tokens"] = allowance
        out.update(self.dialect.cache_scope(scope))
        if out.get("stream"):
            out["stream_options"] = {**(out.get("stream_options") or {}), "include_usage": True}
        return out

    def record(self, task: str, entry: dict[str, Any], reply: Any = None) -> None:
        with self._lock:
            reported = entry.get("server_prompt_tokens")
            if reported is not None and reported != entry.get("prompt_tokens"):
                entry["count_mismatch"] = True
                self.count_mismatches += 1
            self.stats.for_task(task).add(
                prompt=entry.get("prompt_tokens") or 0,
                completion=entry.get("completion_tokens") or 0,
                allowance=entry.get("allowance") or 0,
                finish=entry.get("finish_reason"),
                seconds=entry.get("seconds") or 0.0,
                error=bool(entry.get("error")),
                reasoning=entry.get("reasoning_tokens"),
            )
            if self._log:
                self._log.write(json.dumps(entry) + "\n")
            if (agent := self._agent_tries.get(task)) is not None:
                agent.entries.append(entry)
                with open(agent.replies, "a") as f:
                    f.write(json.dumps({**entry, "reply": reply}) + "\n")


def _no_allowance_response(model: str, prompt_tokens: int) -> dict[str, Any]:
    """The prompt alone fills the context: an empty answer that stopped on length, i.e. unfinished."""
    return {
        "id": "lab-no-allowance",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": ""}, "finish_reason": "length"}],
        "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": 0, "total_tokens": prompt_tokens},
    }


def _no_room_error(ctx: int, prompt_tokens: int) -> dict[str, Any]:
    """OpenAI's own wording and code. litellm reads the message to raise its context-window error."""
    return {"error": {
        "message": f"This model's maximum context length is {ctx} tokens. However, your messages resulted in "
                   f"{prompt_tokens} tokens. Please reduce the length of the messages.",
        "type": "invalid_request_error", "param": "messages", "code": "context_length_exceeded",
    }}


async def _unless_hung_up[T](client: socket.socket, work: Coroutine[Any, Any, T]) -> T:
    """`work`'s result, or ClientGone once `client` hangs up. Cancelling the work closes its upstream
    connection, and that is what makes the model's server stop generating."""
    loop = asyncio.get_running_loop()
    task = loop.create_task(work)
    gone = False

    def readable() -> None:
        nonlocal gone
        loop.remove_reader(client)
        try:
            gone = client.recv(1, socket.MSG_PEEK) == b""
        except ConnectionError:
            gone = True
        if gone:
            task.cancel()

    loop.add_reader(client, readable)
    try:
        return await task
    except asyncio.CancelledError:
        if gone:
            raise ClientGone from None
        raise
    finally:
        loop.remove_reader(client)


def _usage_from_stream(chunks: list[dict[str, Any]]) -> tuple[dict[str, Any], str | None]:
    usage: dict[str, Any] = {}
    finish: str | None = None
    for c in chunks:
        if c.get("usage"):
            usage = c["usage"]
        for choice in c.get("choices") or []:
            finish = choice.get("finish_reason") or finish
    return usage, finish


def _make_handler(proxy: AllowanceProxy) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "lab-allowance-proxy"

        def log_message(self, *args) -> None:  # the JSONL log is the record; stderr stays quiet
            pass

        # -- plumbing ----------------------------------------------------------
        def _send(self, status: int, payload: Any, content_type: str = "application/json", headers: dict[str, str] | None = None) -> None:
            body = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("content-type", content_type)
            self.send_header("content-length", str(len(body)))
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _error(self, status: int, message: str) -> None:
            self._send(status, {"error": {"message": message, "type": "lab_proxy"}})

        def _body(self) -> dict[str, Any]:
            length = int(self.headers.get("content-length") or 0)
            return json.loads(self.rfile.read(length) or b"{}")

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?")[0]
            if path not in ("/health", "/props", "/v1/models", "/models"):
                self._error(404, f"no route for GET {path}")
                return
            try:
                r = proxy._client.get(f"{proxy.upstream}{path}", timeout=30)
            except httpx.HTTPError as e:
                self._error(502, f"upstream unreachable: {e}")
                return
            self._send(r.status_code, r.content, r.headers.get("content-type", "application/json"))

        def do_POST(self) -> None:  # noqa: N802
            path = self.path.split("?")[0]
            if path not in ("/v1/chat/completions", "/chat/completions"):
                self._error(404, f"no route for POST {path}; the proxy serves chat completions only")
                return
            task = self.headers.get("x-lab-task") or proxy.current_task
            started = time.monotonic()
            try:
                body = self._body()
            except json.JSONDecodeError as e:
                self._error(400, f"invalid JSON: {e}")
                return
            if proxy.serves_agent(task):
                body.pop("chat_template_kwargs", None)
            entry: dict[str, Any] = {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "task": task}

            def upstream_failed(what: str, e: httpx.HTTPError) -> None:
                entry.update(error=f"{what}: {e}", server_lost=isinstance(e, httpx.TransportError),
                             seconds=round(time.monotonic() - started, 3))
                proxy.record(task, entry)
                self._error(502, f"{what}: {e}")

            try:
                prompt_tokens = proxy.prompt_tokens(body)
            except httpx.HTTPError as e:
                upstream_failed("token count failed", e)
                return

            allowance = proxy.cap.for_prompt(prompt_tokens)
            sized_headers = {"x-lab-prompt-tokens": str(prompt_tokens), "x-lab-allowance": str(allowance)}
            entry.update(prompt_tokens=prompt_tokens, allowance=allowance)
            if allowance <= 0:
                entry.update(completion_tokens=0, finish_reason="length", seconds=time.monotonic() - started, no_allowance=True)
                proxy.record(task, entry)
                if proxy.serves_agent(task):
                    self._send(400, _no_room_error(proxy.cap.ctx, prompt_tokens), headers=sized_headers)
                else:
                    self._send(200, _no_allowance_response(body.get("model", "lab"), prompt_tokens), headers=sized_headers)
                return

            scope = proxy.scope(task)
            sized_headers["x-lab-cache-scope"] = scope
            sized = proxy.sized_body(body, allowance, scope)
            answer = self._stream if sized.get("stream") else self._complete
            try:
                asyncio.run(_unless_hung_up(self.connection, answer(sized, entry, task, started, sized_headers)))
            except ClientGone:
                entry.update(cancelled=True, seconds=round(time.monotonic() - started, 3))
                proxy.record(task, entry)
                self.close_connection = True
            except httpx.HTTPError as e:
                upstream_failed("upstream failed", e)

        # -- the two shapes of an answer ---------------------------------------
        async def _complete(self, sized: dict[str, Any], entry: dict[str, Any], task: str, started: float, headers: dict[str, str]) -> None:
            async with httpx.AsyncClient(timeout=UPSTREAM_TIMEOUT) as client:
                r = await client.post(f"{proxy.upstream}/v1/chat/completions", json=sized)
            entry["seconds"] = round(time.monotonic() - started, 3)
            if r.status_code >= 400:
                entry.update(error=f"upstream {r.status_code}", status=r.status_code)
                if MALFORMED_REPLY in r.text:
                    entry["malformed_reply"] = True
                proxy.record(task, entry, r.text)
                self._send(r.status_code, r.content, r.headers.get("content-type", "application/json"))
                return
            data = r.json()
            usage = data.get("usage") or {}
            timings = data.get("timings") or {}
            choice = (data.get("choices") or [{}])[0]
            reasoning = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
            if reasoning is None:
                message = choice.get("message") or {}
                text = message.get("reasoning_content") or message.get("reasoning") or ""
                reasoning = proxy.dialect.count_reasoning(proxy._client, proxy.upstream, text)
            entry.update(
                server_prompt_tokens=usage.get("prompt_tokens"),
                completion_tokens=usage.get("completion_tokens", 0),
                reasoning_tokens=reasoning,
                finish_reason=choice.get("finish_reason"),
                cached_tokens=(usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
                predicted_per_second=timings.get("predicted_per_second"),
                prompt_per_second=timings.get("prompt_per_second"),
            )
            proxy.record(task, entry, data)
            self._send(200, data, headers=headers)

        async def _stream(self, sized: dict[str, Any], entry: dict[str, Any], task: str, started: float, headers: dict[str, str]) -> None:
            """Relay the SSE bytes untouched, reading usage out of the final chunks as they pass."""
            chunks: list[dict[str, Any]] = []
            async with (httpx.AsyncClient(timeout=UPSTREAM_TIMEOUT) as client,
                        client.stream("POST", f"{proxy.upstream}/v1/chat/completions", json=sized) as r):
                if r.status_code >= 400:
                    await r.aread()
                    entry.update(error=f"upstream {r.status_code}", status=r.status_code, seconds=round(time.monotonic() - started, 3))
                    proxy.record(task, entry, r.text)
                    self._send(r.status_code, r.content, r.headers.get("content-type", "application/json"))
                    return
                self.send_response(200)
                self.send_header("content-type", "text/event-stream")
                self.send_header("cache-control", "no-cache")
                self.send_header("connection", "close")
                for k, v in headers.items():
                    self.send_header(k, v)
                self.end_headers()
                self.close_connection = True
                async for line in r.aiter_lines():
                    payload = f"{line}\n\n".encode() if line else b"\n"
                    try:
                        self.wfile.write(payload)
                        self.wfile.flush()
                    except ConnectionError as e:
                        raise ClientGone from e
                    if line.startswith("data: ") and not line.endswith("[DONE]"):
                        try:
                            chunks.append(json.loads(line[6:]))
                        except json.JSONDecodeError:
                            pass
            usage, finish = _usage_from_stream(chunks)
            entry.update(
                cached_tokens=(usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
                server_prompt_tokens=usage.get("prompt_tokens"),
                completion_tokens=usage.get("completion_tokens", 0),
                reasoning_tokens=(usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                finish_reason=finish,
                seconds=round(time.monotonic() - started, 3),
                stream=True,
            )
            proxy.record(task, entry, chunks)

    return Handler

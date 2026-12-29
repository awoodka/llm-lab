"""What stands between Harbor's agent and the model's server during one try: an OpenAI-compatible proxy.

The agent talks to it and never to the server, so every model is asked the same way and every request lands in one log.

- **The agent never decides how the model samples or how hard it thinks.** Those fields are dropped from each request,
  so what runs is what the config was launched with.
- **Every answer gets the same cap**, thinking included, or the context that is left if that is less. A benchmark can
  instead give a whole try `total_tokens`. Then the one request that forces a tool call is the final answer: it gets
  `FINAL_TOKENS` of its own, and `final_template`, which should ask for the least thinking the model can do.
- **A try shares no prompt cache with another**, so its time isn't shortened by work that was done before it.
- **A request that the agent gives up on stops the model.** The connection to the server is closed with it, so an answer
  nobody waits for doesn't keep the GPU busy into the next task.

Prompt tokens are counted the way the server itself counts them, which the config's `ServerDialect` knows how to do. The
log holds the server's own count (`server_prompt_tokens`) beside it, and a difference means the dialect is wrong.
"""

import asyncio
import json
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx

from lab.engines.base import ServerDialect
from lab.evals.records import Usage

#: How many tokens one answer may use. Fixed, to keep quality and speed apart: a faster config answers sooner, never longer.
CAP_TOKENS = 32768
#: For the answer a model must give when it has used up its try's total. It took 30 to 510 tokens when it was tried.
FINAL_TOKENS = 3_000
#: Dropped along with the dialect's sampling fields. The proxy sets the answer's size itself, and a template argument
#: can change how hard the model thinks.
DROPPED_FIELDS = frozenset({"max_tokens", "max_completion_tokens", "n_predict", "min_tokens", "chat_template_kwargs"})
#: No read timeout: one answer at the full cap may take an hour on a slow config.
UPSTREAM_TIMEOUT = httpx.Timeout(connect=10.0, read=None, write=60.0, pool=60.0)
#: llama-server's HTTP 500 for a finished reply it can't take apart. The server is fine, the model wrote it wrong.
MALFORMED_REPLY = "The model produced output that does not match the expected"


class AgentGone(Exception):
    """The agent hung up before its answer was ready."""


class AgentProxy(ThreadingHTTPServer):
    """Serves one try for as long as the block lasts, then says what the agent did.

    `log` gets one line of sizes per request. `replies` gets each reply in full as well, and is private: it can hold
    benchmark solutions.
    """

    def __init__(self, upstream: str, dialect: ServerDialect, ctx: int, *, trial: str, log: Path, replies: Path,
                 total_tokens: int | None = None, final_template: dict[str, Any] | None = None):
        super().__init__(("127.0.0.1", 0), _Handler)
        self.base_url = f"http://127.0.0.1:{self.server_port}/v1"
        self.upstream = upstream
        self.dialect = dialect
        self.ctx = ctx
        self.trial = trial
        self.total_tokens = total_tokens
        self.final_template = final_template or {}
        self.client = httpx.Client(timeout=UPSTREAM_TIMEOUT)
        #: The log entry of each request, in the order they ended.
        self.entries: list[dict[str, Any]] = []
        self._log = log
        self._replies = replies
        self._lock = threading.Lock()

    def __enter__(self) -> "AgentProxy":
        threading.Thread(target=self.serve_forever, name="agent-proxy", daemon=True).start()
        return self

    def __exit__(self, *exc) -> None:
        self.shutdown()
        self.server_close()
        self.client.close()

    def record(self, entry: dict[str, Any], reply: Any = None) -> None:
        with self._lock:
            self.entries.append(entry)
            for path, line in ((self._log, entry), (self._replies, {**entry, "reply": reply})):
                with open(path, "a") as f:
                    f.write(json.dumps(line) + "\n")

    def is_final(self, body: dict[str, Any]) -> bool:
        return self.total_tokens is not None and body.get("tool_choice") not in (None, "auto", "none")

    def allowance(self, body: dict[str, Any], prompt_tokens: int) -> int:
        """How many tokens the answer to this request may use."""
        if self.is_final(body):
            cap = FINAL_TOKENS
        elif self.total_tokens is None:
            cap = CAP_TOKENS
        else:
            cap = self.total_tokens - sum(e.get("completion_tokens", 0) for e in self.entries)
        return max(0, min(cap, self.ctx - prompt_tokens))

    # -- what the agent did ----------------------------------------------------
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


class _Handler(BaseHTTPRequestHandler):
    server: AgentProxy
    protocol_version = "HTTP/1.1"

    def log_message(self, *args) -> None:  # the JSONL log is the record; stderr stays quiet
        pass

    def do_POST(self) -> None:  # noqa: N802
        """One chat completion, the only thing Harbor's agent asks for. It never streams."""
        proxy, dialect = self.server, self.server.dialect
        started = time.monotonic()
        asked = json.loads(self.rfile.read(int(self.headers["content-length"])))
        dropped = dialect.sampling_fields | DROPPED_FIELDS
        body = {k: v for k, v in asked.items() if k not in dropped}
        if proxy.is_final(body):
            body["chat_template_kwargs"] = proxy.final_template
        entry: dict[str, Any] = {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "task": proxy.trial}

        def record(reply: Any = None, **outcome: Any) -> None:
            proxy.record(entry | outcome, reply)

        def seconds() -> float:
            return round(time.monotonic() - started, 3)

        try:
            prompt_tokens = dialect.count_prompt(proxy.client, proxy.upstream, body)
            allowance = proxy.allowance(body, prompt_tokens)
            entry.update(prompt_tokens=prompt_tokens, allowance=allowance)
            if not allowance:
                record(no_allowance=True, seconds=seconds())
                # OpenAI's own wording and code. litellm reads the message to raise its context-window error, and on that
                # the agent shortens its history.
                self._refuse(400, f"This model's maximum context length is {proxy.ctx} tokens. However, your messages resulted "
                                  f"in {prompt_tokens} tokens. Please reduce the length of the messages.",
                             type="invalid_request_error", param="messages", code="context_length_exceeded")
                return
            body |= {"max_tokens": allowance, **dialect.cache_scope(proxy.trial)}
            r = asyncio.run(_post(f"{proxy.upstream}/v1/chat/completions", body, self.connection))
        except AgentGone:
            record(cancelled=True, seconds=seconds())
            self.close_connection = True
            return
        except httpx.HTTPError as e:
            error = f"{type(e).__name__}: {e}"
            record(error=error, server_lost=isinstance(e, httpx.TransportError), seconds=seconds())
            self._refuse(502, error, type="lab_proxy")
            return

        entry["seconds"] = seconds()
        if r.is_success:
            reply = r.json()
            record(reply, **self._counts(reply))
        else:
            record(r.text, error=f"upstream {r.status_code}", status=r.status_code, malformed_reply=MALFORMED_REPLY in r.text)
        self._send(r.status_code, r.content, r.headers.get("content-type", "application/json"))

    def _counts(self, reply: dict[str, Any]) -> dict[str, Any]:
        usage, choice = reply["usage"], reply["choices"][0]
        reasoning = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
        if reasoning is None:
            thinking = choice["message"].get("reasoning_content") or ""
            reasoning = self.server.dialect.count_reasoning(self.server.client, self.server.upstream, thinking)
        return {
            "server_prompt_tokens": usage["prompt_tokens"],
            "completion_tokens": usage["completion_tokens"],
            "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
            "reasoning_tokens": reasoning,
            "finish_reason": choice["finish_reason"],
        }

    def _refuse(self, status: int, message: str, **more: str) -> None:
        self._send(status, json.dumps({"error": {"message": message, **more}}).encode())

    def _send(self, status: int, content: bytes, content_type: str = "application/json") -> None:
        self.send_response(status)
        self.send_header("content-type", content_type)
        self.send_header("content-length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)


async def _post(url: str, body: dict[str, Any], agent: socket.socket) -> httpx.Response:
    """The server's answer, or AgentGone once `agent` hangs up. Giving up closes the connection to the server, and that
    is what makes it stop generating."""
    loop = asyncio.get_running_loop()
    async with httpx.AsyncClient(timeout=UPSTREAM_TIMEOUT) as client:
        answer = loop.create_task(client.post(url, json=body))

        def readable() -> None:
            loop.remove_reader(agent)
            try:
                gone = agent.recv(1, socket.MSG_PEEK) == b""
            except ConnectionError:
                gone = True
            if gone:
                answer.cancel()

        loop.add_reader(agent, readable)
        try:
            return await answer
        except asyncio.CancelledError:
            raise AgentGone from None
        finally:
            loop.remove_reader(agent)

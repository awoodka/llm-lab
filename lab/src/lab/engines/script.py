"""A serving project's own start script, run from a pinned commit: HyperQwen's qwen4/serve.sh, glimmer-turbo's run.sh.

The script picks the flags. The lab adds only what it must control: address, served name, weights and context
length, plus the config's own env and arguments. The environment starts empty, because the scripts and the servers
behind them read dozens of variables from it, API keys included.
"""

import shlex
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any

import httpx

from lab import catalog, paths
from lab.catalog import ConfigSpec, ModelSpec, ScriptParams
from lab.engines.base import SHARED_SAMPLING_FIELDS, ServerDialect, Warmup
from lab.engines.vllm import CheckoutMismatch, VllmDialect
from lab.schema import EngineBuild

#: What llama-server's request schema (tools/server/server-schema.cpp) adds to the shared set.
LLAMACPP_SAMPLING_FIELDS = frozenset({
    "top_n_sigma", "repeat_penalty", "repeat_last_n", "dynatemp_range", "dynatemp_exponent",
    "dry_multiplier", "dry_base", "dry_allowed_length", "dry_penalty_last_n", "dry_sequence_breakers",
    "xtc_probability", "xtc_threshold", "mirostat", "mirostat_tau", "mirostat_eta", "adaptive_target", "adaptive_decay",
    "samplers", "backend_sampling", "min_keep", "n_probs", "ignore_eos", "json_schema", "grammar",
    "reasoning_effort", "reasoning_format", "reasoning_control", "reasoning_budget_tokens", "reasoning_budget_message",
    "thinking_budget_tokens",
})  # fmt: skip
#: Sampling as the server reports it.
SAMPLING_KEYS = ("temperature", "top_p", "top_k", "min_p", "repeat_penalty", "presence_penalty", "frequency_penalty", "seed")


class LlamaCppDialect:
    """llama-server with one slot. It reports cached prompt tokens but no thinking tokens."""

    sampling_fields = SHARED_SAMPLING_FIELDS | LLAMACPP_SAMPLING_FIELDS

    def count_prompt(self, client: httpx.Client, upstream: str, body: dict[str, Any]) -> int:
        """The server renders and tokenizes the request the way its chat route does. Fields the proxy strips are left
        out here too: `reasoning_effort` would change the prompt."""
        sent = {k: v for k, v in body.items() if k not in self.sampling_fields}
        r = client.post(f"{upstream}/v1/chat/completions/input_tokens", json=sent)
        r.raise_for_status()
        return int(r.json()["input_tokens"])

    def count_reasoning(self, client: httpx.Client, upstream: str, text: str) -> int | None:
        """Tokenized again as plain text, so close to what was generated rather than exactly it. Losing the count
        must not lose the answer, so a failed call is None."""
        try:
            r = client.post(f"{upstream}/tokenize", json={"content": text, "parse_special": False}, timeout=30)
            return len(r.raise_for_status().json()["tokens"])
        except httpx.HTTPError:
            return None

    def cache_scope(self, scope: str) -> dict[str, Any]:
        """Nothing to scope by: the slot holds the last conversation, and a new task reuses only the opening it shares."""
        return {}

    def warmup(self, client: httpx.Client, upstream: str, model_id: str) -> Warmup:
        started = time.monotonic()
        client.post(f"{upstream}/v1/chat/completions", json={
            "model": model_id, "messages": [{"role": "user", "content": "Say ok."}], "max_tokens": 32,
        }).raise_for_status()
        return Warmup(seconds=round(time.monotonic() - started, 2), replies=1)

    def props(self, client: httpx.Client, upstream: str) -> dict[str, Any]:
        try:
            d = client.get(f"{upstream}/props", timeout=30).raise_for_status().json()
        except httpx.HTTPError as e:
            return {"error": str(e)}
        settings = d["default_generation_settings"]
        return {
            "sampling": {k: settings["params"][k] for k in SAMPLING_KEYS if k in settings["params"]},
            "sampling_source": "llama-server /props",
            "n_ctx": settings["n_ctx"],
            "served_model": d["model_alias"],
            "total_slots": d["total_slots"],
            "build_info": d["build_info"],
            "chat_template_caps": d["chat_template_caps"],
        }

    def eval_launch(self, cfg: ConfigSpec, parallel: int) -> tuple[ConfigSpec, dict[str, Any]]:
        if parallel > 1:
            raise ValueError("this config serves one request at a time")
        return cfg, {}


class Script:
    """The launch, the same for both servers. A subclass says how its server is named, spoken to and versioned."""

    name: str
    name_flag: str
    boot_timeout_s = 1800  # HyperQwen's first boot compiles its kernels, 7 to 11 minutes on its authors' 3090
    server_log_name = "server.log"

    def __init__(self, p: ScriptParams):
        self.p = p
        self.root = Path.home() / p.checkout
        self.stamp = self.root / p.stamp

    def dialect(self, model: ModelSpec, cfg: ConfigSpec) -> ServerDialect:
        raise NotImplementedError

    def request_extras(self) -> dict:
        raise NotImplementedError

    def version(self) -> str | None:
        raise NotImplementedError

    def check_checkout(self) -> None:
        """Refuse to launch anything but the pinned commit, unchanged and installed."""

        def git(*args: str) -> str:
            return subprocess.run(["git", "-C", str(self.root), *args], capture_output=True, text=True).stdout.strip()

        if (head := git("rev-parse", "HEAD")) != self.p.commit:
            raise CheckoutMismatch(f"{self.root} is at {head[:12] or 'no commit'}, but the config pins {self.p.repo} {self.p.commit[:12]}")
        if git("status", "--porcelain", "--untracked-files=no"):
            raise CheckoutMismatch(f"{self.root} has local changes")
        if not self.stamp.is_file():
            raise CheckoutMismatch(f"{self.stamp} is missing: {self.p.repo}'s installer has not finished")

    def _env(self, weights: str, port: int) -> dict[str, str]:
        return {**self.p.env, "PORT": str(port), self.p.weights_env: weights, self.p.ctx_env: str(self.p.ctx)}

    def _command(self, model: ModelSpec, cfg: ConfigSpec, host: str) -> list[str]:
        """The lab's own flags come last: both servers take the last value of a repeated flag."""
        return [self.p.script, *self.p.extra_args, self.name_flag, f"{model.slug}/{cfg.slug}", "--host", host]

    def server_argv(self, model: ModelSpec, cfg: ConfigSpec, *, host: str, port: int) -> list[str]:
        self.check_checkout()
        env = {
            "HOME": str(Path.home()), "LANG": "C.UTF-8", "PATH": f"{paths.CUDA_HOME}/bin:/usr/local/bin:/usr/bin:/bin",
            "CUDA_HOME": str(paths.CUDA_HOME), **self._env(str(catalog.resolve_model_path(model)), port),
        }  # fmt: skip
        return ["env", "-C", str(self.root), "-i", *(f"{k}={v}" for k, v in env.items()), "/bin/bash", *self._command(model, cfg, host)]

    def display_command(self, model: ModelSpec, cfg: ConfigSpec) -> str:
        env = self._env(catalog.resolve_model_path(model).name, 8080)
        return shlex.join([*(f"{k}={v}" for k, v in env.items()), *self._command(model, cfg, "127.0.0.1")])

    def render_files(self, model: ModelSpec, cfg: ConfigSpec) -> dict[str, str]:
        return {}

    def build_info(self) -> EngineBuild:
        return EngineBuild(engine=self.name, version=self.version(), commit_sha=self.p.commit[:9], extra={
            "launcher_repo": self.p.repo, "launcher_commit": self.p.commit, "patch_stamp": self.stamp.read_text().strip(),
        })


class VllmScript(Script):
    name = "vllm"
    name_flag = "--served-model-name"

    def dialect(self, model: ModelSpec, cfg: ConfigSpec) -> VllmDialect:
        return VllmDialect(f"{model.slug}/{cfg.slug}", catalog.resolve_model_path(model), self.p, self.build_info())

    def request_extras(self) -> dict:
        return {"cache_salt": uuid.uuid4().hex}

    def version(self) -> str | None:
        """From the wheel's metadata, beside the package the stamp is in."""
        found = next(self.stamp.parent.parent.glob("vllm-*.dist-info"), None)
        return found.name.removeprefix("vllm-").removesuffix(".dist-info") if found else None


class LlamaCppScript(Script):
    name = "llama.cpp"
    name_flag = "--alias"

    def dialect(self, model: ModelSpec, cfg: ConfigSpec) -> LlamaCppDialect:
        return LlamaCppDialect()

    def request_extras(self) -> dict:
        return {"cache_prompt": False}

    def version(self) -> str | None:
        """The llama.cpp commit the project patched: the stamp is at the top of that clone."""
        out = subprocess.run(["git", "-C", str(self.stamp.parent), "rev-parse", "--short=9", "HEAD"], capture_output=True, text=True)
        return out.stdout.strip() or None


SCRIPT_ENGINES: dict[str, type[Script]] = {e.name: e for e in (VllmScript, LlamaCppScript)}

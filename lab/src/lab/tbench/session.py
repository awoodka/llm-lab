"""One model's server for one step of the queue, with the proxy and the telemetry around it.

The caller holds the GPU. Whatever ends the step, an error, a signal or the last task, nothing of it stays running.
"""

import os
import signal
import socket
import subprocess
import time
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from dataclasses import asdict
from pathlib import Path

import httpx

from lab import catalog
from lab.bench.common import now_iso, start_run
from lab.catalog import ConfigSpec, ModelSpec
from lab.engines.base import Engine, ServerDialect, get_engine
from lab.engines.process import ServerProcess
from lab.evals.cap import Cap
from lab.evals.proxy import AllowanceProxy
from lab.store import RunDir
from lab.tbench import harbor, state
from lab.tbench.effort import check_xhigh
from lab.tbench.interrupt import deferred
from lab.tbench.records import Plan
from lab.telemetry import Telemetry

TIER = "terminal-bench"
EVAL_PORT = 8082
TELEMETRY_INTERVAL_S = 10.0  # not ten a second, the default: a step runs for hours


class BootError(RuntimeError):
    """The model's server did not come up the way the plan needs it."""

    def __init__(self, cause: BaseException | str):
        super().__init__(str(cause))
        self.error_type = "BootError" if isinstance(cause, str) else type(cause).__name__


@contextmanager
def _boot_errors() -> Iterator[None]:
    try:
        yield
    except BootError:
        raise
    except Exception as e:
        raise BootError(e) from e


class Session:
    def __init__(self, model: ModelSpec, cfg: ConfigSpec, engine: Engine, dialect: ServerDialect, rd: RunDir,
                 proxy: AllowanceProxy, telemetry: Telemetry):
        self.model = model
        self.cfg = cfg
        self.engine = engine
        self.dialect = dialect
        self.rd = rd
        self.proxy = proxy
        self.telemetry = telemetry
        self.name = f"{model.slug}/{cfg.slug}"
        self.url = proxy.upstream
        self.server: ServerProcess | None = None

    def boot(self) -> None:
        """Start the server, or replace it, and prove that it thinks at xhigh."""
        self.stop()
        started = time.monotonic()
        with _boot_errors():
            argv = self.engine.server_argv(self.model, self.cfg, host="127.0.0.1", port=EVAL_PORT)
            with deferred():
                self.server = ServerProcess(argv, log_path=self.rd.logs / self.engine.server_log_name)
                _server_file().write_text(f"{self.server.pid} {state.started_at(self.server.pid)}")
            self.telemetry.watch_pid = self.server.pid
            self.server.wait_healthy(f"{self.url}/health", timeout_s=self.engine.boot_timeout_s)
            with httpx.Client(timeout=httpx.Timeout(connect=10.0, read=300.0, write=60.0, pool=60.0)) as probe:
                warm = self.dialect.warmup(probe, self.url, self.name)
                marker = check_xhigh(probe, self.url, self.model)
                props = self.dialect.props(probe, self.url)
            if props.get("error"):
                raise BootError(f"the server did not say how it is set up: {props['error']}")
            bundle = self.rd.load()
            bundle.run.raw.update(props=props, effort_marker=marker)
            # Every boot is kept, so a server that came back set up differently shows in the run.
            bundle.run.raw.setdefault("boots", []).append({
                "at": now_iso(), "seconds": round(time.monotonic() - started, 1), "warmup": asdict(warm),
                "effort_marker": marker, "props": props,
            })
            self.rd.save(bundle)

    def alive(self) -> bool:
        return self.server is not None and self.server.alive()

    def _answers(self) -> bool:
        return self.alive() and harbor.answers(self.url, self.name)

    def make_ready(self) -> None:
        """A server that is up and free: it answers one token within a minute, after a restart if it has to."""
        if not self._answers():
            self.boot()
            if not self._answers():
                raise BootError("the server booted but does not answer")

    def stop(self) -> None:
        if self.server is not None:
            with deferred():
                self.server.stop()
                self.server = None


@contextmanager
def serve(plan: Plan, ref: str, home: Path) -> Iterator[Session]:
    """`ref`'s server, up and thinking at xhigh, for as long as the block lasts."""
    with _boot_errors():
        model, cfg = catalog.load_config(ref)
        engine = get_engine(model.engine, cfg)
        dialect = engine.dialect(model, cfg)
        cap = Cap(ctx=cfg.params.ctx)
        rd = _open_run(plan, model, cfg, engine, cap, home / "runs" / ref.replace("/", "__"))
    with (
        Telemetry(interval_s=TELEMETRY_INTERVAL_S, jsonl_path=rd.raw / "telemetry.jsonl") as telemetry,
        AllowanceProxy(f"http://127.0.0.1:{EVAL_PORT}", cap, dialect=dialect, log_path=rd.logs / "requests.jsonl") as proxy,
    ):
        session = Session(model, cfg, engine, dialect, rd, proxy, telemetry)
        try:
            session.boot()
            yield session
        finally:
            session.stop()


def _open_run(plan: Plan, model: ModelSpec, cfg: ConfigSpec, engine: Engine, cap: Cap, link: Path) -> RunDir:
    """The one run directory a model has in a plan, for all its rounds. `link` points at it from its first step on."""
    if link.exists():
        rd = RunDir(link.resolve())
        if rd.load().config.config_hash != catalog.config_hash(model, cfg):
            raise BootError(f"{model.slug}/{cfg.slug} is not the config that {rd.path.name} began with")
        return rd
    ctx = start_run(model, cfg, "evals", engine, catalog.resolve_model_path(model), "lab tbench run", tier=TIER)
    ctx.bundle.run.raw.update(
        plan=plan.name, rounds=plan.rounds, cap=cap.as_raw(), versions=_versions(),
        suite={"key": plan.suite.key, "commit": plan.suite.commit, "images": {t.id: f"{t.image}@{t.digest}" for t in plan.suite.tasks}},
    )
    ctx.rd.save(ctx.bundle)
    link.unlink(missing_ok=True)
    link.symlink_to(ctx.rd.path.resolve())
    return ctx.rd


def _versions() -> dict[str, str]:
    commands = {"harbor": [str(harbor.HARBOR), "--version"], "docker": ["docker", "version", "--format", "{{.Server.Version}}"]}
    return {k: subprocess.run(v, capture_output=True, text=True, check=True, timeout=60).stdout.strip() for k, v in commands.items()}


def check_port_free() -> None:
    """Another server on the port would pass the health check while ours fails to bind."""
    with socket.socket() as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(("127.0.0.1", EVAL_PORT))


def _server_file() -> Path:
    return state.root() / "server"


def stop_orphans() -> None:
    """Kill what a queue that was killed left behind: its model server, Harbor, and whatever else writes into a plan's
    own files.

    systemd does this for the service. Without it, a queue started by hand would leave a server on the GPU for good.
    """
    # Linux hides where a process writes to from a login with another group, and `sg docker` gives a queue started by
    # hand another group than the service has. So the server has a record, and Harbor is known by its arguments.
    with suppress(OSError, ValueError):
        pid, started = _server_file().read_text().split()
        if state.started_at(int(pid)) == started:
            os.killpg(int(pid), signal.SIGKILL)
    ours = [*state.root().glob("*/runs/*"), *state.root().glob("*/oracle")]
    prefixes = tuple(f"{path.resolve()}/" for path in ours)
    for process in Path("/proc").glob("[0-9]*"):
        with suppress(OSError):  # gone already, or not ours
            _, is_harbor, rest = (process / "cmdline").read_text(errors="replace").partition("\0--trials-dir\0")
            writes_to = os.path.realpath(rest.partition("\0")[0]) if is_harbor else os.readlink(process / "fd/1")
            if writes_to.startswith(prefixes):
                os.kill(int(process.name), signal.SIGKILL)

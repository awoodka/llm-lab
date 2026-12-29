"""A stand-in machine for the queue: `python tbench_world.py <world> <lab arguments>` runs the real `lab` command in it.

Everything the queue touches outside its own files is a double kept in the world's directory: chat and `systemctl`, the
GPU, Docker and Harbor. The model server is a real process speaking HTTP, and so are the locks, the log and the signals.
"""

import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx

#: PR_SET_DUMPABLE off. Hides a process's /proc/<pid>/fd from its own user, as running under another group does.
HIDE = "import ctypes; ctypes.CDLL(None).prctl(4, 0)"
MARKER = "Reasoning effort is set to xhigh."
SYSTEMCTL = """#!/bin/bash
# chat's unit, as far as the lab uses it: like the real one, it can't start while the GPU lock is held
shift
echo "$*" >> {world}/systemctl.log
case $1 in
  is-active) [ "$(cat {world}/chat)" = active ] ;;
  start) flock -n {root}/state/gpu.lock true || exit 1; echo active > {world}/chat ;;
  stop) echo inactive > {world}/chat ;;
esac
"""


class World:
    """The test's side: builds the machine, runs the queue in it, and looks at what is left."""

    def __init__(self, home: Path, *, real_harbor: bool = False):
        self.home = home
        self.more_env = {"REAL_HARBOR": "1", "HOME": str(Path.home())} if real_harbor else {}
        self.root = home / "lab"
        self.queues: list[subprocess.Popen[str]] = []
        #: The command group the world's queue belongs to.
        self.group = "tbench"
        (home / "bin").mkdir(parents=True)
        (home / "servers").mkdir()
        (self.root / "state").mkdir(parents=True)
        (home / "runs").mkdir()
        (self.root / "runs").symlink_to(home / "runs")  # as in the copy that the service runs
        (self.root / "subsets").mkdir()
        self.script("systemctl", SYSTEMCTL.format(world=home, root=self.root))
        if not real_harbor:
            self.script("docker", "#!/bin/bash\necho 29.1.3\n")
        self.script("harbor", "#!/bin/bash\necho 0.31.0\n")
        self.script("containment", f"#!/bin/bash\n[ ! -e {home}/unsafe ]\n")
        (home / "chat").write_text("active\n")
        (self.root / "state/hosted.json").write_text(json.dumps({"ref": "qwen/64k", "port": 8080}))
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            (home / "port").write_text(str(s.getsockname()[1]))

    def script(self, name: str, text: str) -> None:
        path = self.home / "bin" / name
        path.write_text(text)
        path.chmod(0o755)

    def model(self, slug: str) -> str:
        catalog = self.root / "catalog"
        (catalog / "bases").mkdir(parents=True, exist_ok=True)
        (catalog / "bases/qwen3.8-27b.yaml").write_text("slug: qwen3.8-27b\nname: Qwen3.8 27B\n")
        (catalog / "models" / slug / "configs").mkdir(parents=True)
        (self.home / "weights").mkdir(exist_ok=True)
        (catalog / "models" / slug / "model.yaml").write_text(
            f"slug: {slug}\nname: {slug}\nbase: qwen3.8-27b\nquant: Q4\nsource: {{path: {self.home / 'weights'}}}\n")
        (catalog / "models" / slug / "configs/c.yaml").write_text(
            "slug: c\nname: c\nparams: {launcher_commit: abc, ctx: 4096, gpu_util: 0.9}\n")
        return f"{slug}/c"

    def plan(self, models: list[str], tasks: list[str], rounds: int = 1, name: str = "main") -> list[str]:
        refs = [self.model(m) for m in models]
        suite = {"key": "suite", "commit": "c0", "dropped": {}, "tasks": [
            {"id": t, "category": "x", "difficulty": "easy", "agent_timeout_s": 900, "verifier_timeout_s": 900, "image": f"img/{t}",
             "digest": "sha256:0"} for t in tasks]}
        (self.root / "subsets/terminal-bench-2.1.json").write_text(json.dumps(suite))
        done = self.lab("tbench", "plan", name, *refs, "--rounds", str(rounds))
        assert done.returncode == 0, done.stderr
        return refs

    def plan_chess(self, models: list[str], puzzles: int, trial: int) -> list[str]:
        self.group = "evals"
        refs = [self.model(m) for m in models]
        tasks = ",".join(f"puzzle-{n:03}" for n in range(1, puzzles + 1))
        done = self.lab("evals", "plan", "chess-puzzles", "main", *refs, "--trial", str(trial), "--tasks", tasks)
        assert done.returncode == 0, done.stderr
        return refs

    def behave(self, **by_task: str) -> None:
        """What a try does, by task or by model and task: `t1="fail"`, `b__t1="crash"`. The default passes."""
        (self.home / "behaviour.json").write_text(json.dumps({k.replace("__", "/"): v for k, v in by_task.items()}))

    # -- running it ------------------------------------------------------------
    def start(self, *args: str, retry_s: float = 0.05, give_up_s: float = 60, **more_env: str) -> subprocess.Popen[str]:
        env = {
            "PATH": f"{self.home / 'bin'}:/usr/bin:/bin", "HOME": str(self.home), "LAB_ROOT": str(self.root), "LAB_MODELS": str(self.home / "models"),
            "XDG_RUNTIME_DIR": str(self.home), "PYTHONUNBUFFERED": "1", "WAITS": f"{retry_s} {give_up_s}",
        } | self.more_env | more_env
        self.queues.append(subprocess.Popen([sys.executable, __file__, str(self.home), *args], env=env, text=True,
                                            stdout=subprocess.PIPE, stderr=subprocess.PIPE))
        return self.queues[-1]

    def close(self) -> None:
        """Whatever a failed test left running."""
        for queue in self.queues:
            queue.kill()
            queue.wait()
        for pid in self.running():
            os.kill(pid, signal.SIGKILL)

    def lab(self, *args: str, **waits: float) -> subprocess.CompletedProcess[str]:
        p = self.start(*args, **waits)
        out, err = p.communicate(timeout=60)
        return subprocess.CompletedProcess(args, p.returncode, out, err)

    def until(self, what, timeout_s: float = 20) -> None:
        deadline = time.monotonic() + timeout_s
        while not what():
            assert time.monotonic() < deadline, "it never happened"
            time.sleep(0.02)

    # -- what is left ------------------------------------------------------------
    @property
    def chat(self) -> str:
        return (self.home / "chat").read_text().strip()

    @property
    def lab_mode(self) -> str | None:
        path = self.root / "state/mode.json"
        return json.loads(path.read_text())["reason"] if path.exists() else None

    @property
    def log(self) -> Path:
        return self.root / "state" / self.group / "main/events.jsonl"

    @property
    def events(self) -> list[dict]:
        return [json.loads(line) for line in self.log.read_text().splitlines()] if self.log.exists() else []

    def tries(self) -> list[tuple[str, int, str, int, str]]:
        """(model, round, task, try, how it ended), with "" for a try that has no end."""
        ends = {(e["ref"], e["round"], e["task"], e["try_n"]): e["outcome"] for e in self.events if e["event"] == "try_ended"}
        out = []
        for e in self.events:
            if e["event"] == "try_started":
                key = (e["ref"], e["round"], e["task"], e["try_n"])
                o = ends.get(key)
                out.append((e["ref"].split("/")[0], *key[1:], "" if o is None else o.get("cause") or ("pass" if o["passed"] else "fail")))
        return out

    def run_raw(self) -> dict:
        (run,) = (self.root / "runs").glob("*/run.json")
        return json.loads(run.read_text())["run"]["raw"]

    def said(self) -> list[str]:
        path = self.home / "site.log"
        return path.read_text().splitlines() if path.exists() else []

    def running(self) -> list[int]:
        """Model servers and Harbor processes still alive."""
        return [int(p.name) for p in (self.home / "servers").iterdir() if _alive(int(p.name))]


def _alive(pid: int) -> bool:
    try:
        return Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()[0] != "Z"
    except OSError:
        return False


# -- the machine's side --------------------------------------------------------
def serve(world: Path, port: int, model: str) -> None:
    """A model server. Files in the world make it exit at boot, boot slowly, or hang on its next request."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    if (world / "private-servers").exists():
        exec(HIDE)
    (world / "servers" / str(os.getpid())).touch()
    if (world / f"{model}-no-boot").exists():
        sys.exit(1)
    time.sleep(float((world / f"{model}-slow").read_text()) if (world / f"{model}-slow").exists() else 0)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, data):
            body = json.dumps(data).encode()
            self.send_response(200)
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self.reply({"data": [{"id": f"{model}/c", "max_model_len": 4096}]})

        def do_POST(self):
            self.rfile.read(int(self.headers["content-length"]))
            if self.path == "/die":
                os._exit(1)
            if self.path == "/v1/chat/completions" and (world / f"{model}-hangs").exists():
                (world / f"{model}-hangs").unlink()
                time.sleep(60)
            self.reply({"tokens": [1], "prompt": f"{MARKER} Say ok."})

    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()


def main() -> None:
    world, args = Path(sys.argv[1]), sys.argv[2:]
    if args[0] == "serve":
        serve(world, int(args[1]), args[2])
        return

    from lab import paths

    # The doubles stand in for the machine that chat runs on, so nothing starts unless they are all in place.
    assert paths.STATE.is_relative_to(world) and paths.RUNS.is_relative_to(world) and not paths.SETTINGS.exists()
    assert shutil.which("systemctl") == str(world / "bin/systemctl")

    from conftest import HARDWARE

    from lab import cli
    from lab.bench import common
    from lab.engines.process import ServerProcess
    from lab.engines.vllm import VllmDialect
    from lab.gpu import hosted
    from lab.schema import EngineBuild
    from lab.evals import chess, harbor, queue, session
    from lab.evals.records import Graded, SetupFailed, Usage

    class Engine:
        name, boot_timeout_s, server_log_name = "vllm", 10, "server.log"

        def server_argv(self, model, cfg, *, host, port):
            return [sys.executable, __file__, str(world), "serve", str(port), model.slug]

        def dialect(self, model, cfg):
            return VllmDialect(f"{model.slug}/{cfg.slug}", world / "weights", cfg.params)

        def display_command(self, model, cfg):
            return "serve"

        def render_files(self, model, cfg):
            return {}

        def build_info(self):
            return EngineBuild(engine="vllm", version="1")

    class Server(ServerProcess):
        def wait_healthy(self, url, timeout_s, interval_s=0.05):
            return super().wait_healthy(url, timeout_s, interval_s)

    class Telemetry:
        watch_pid = None

        def __init__(self, **kw):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def energy_j(self):
            return 0.0

    def wait_gpu_idle():
        if [p for p in (world / "servers").iterdir() if _alive(int(p.name))]:
            raise hosted.GpuBusy("a server is still on the GPU")

    def run_try(spec, *, trial, run_dir, upstream, dialect, model_name, ctx, server_alive, energy_j):
        (run_dir / "trials" / trial).mkdir(parents=True)
        path = world / "behaviour.json"
        does = json.loads(path.read_text()) if path.exists() else {}
        how = does.get(f"{model_name.split('/')[0]}/{spec.id}") or does.get(spec.id) or "pass"
        if how == "hang" or (how == "hang-once" and trial.endswith("-t1")):
            log = open(run_dir / "trials" / trial / "harbor.log", "w")
            hide = HIDE if (world / "private-servers").exists() else ""
            child = subprocess.Popen([sys.executable, "-c", f"{hide}\nimport time; time.sleep(300)",
                                      "--trials-dir", str(run_dir / "trials")], stdout=log, start_new_session=True)
            (world / "servers" / str(child.pid)).touch()
            try:
                child.wait()
            finally:
                child.kill()
                child.wait()
        if how == "crash":
            try:
                httpx.post(f"{upstream}/die", json={})
            except httpx.HTTPError:
                pass
            return SetupFailed(cause="model_server")
        if how == "leaves-server-hung":
            (world / f"{model_name.split('/')[0]}-hangs").touch()
        if how == "raise":
            raise ValueError("harbor.py has a bug")
        if how == "breaks-the-machine":
            (world / "oracle-fails").touch()
            (world / "behaviour.json").unlink()
            return SetupFailed(cause="environment")
        hours = 3600 * 60 if how == "takes-days" else 60
        return Graded(passed=how not in ("fail", "no-move"), timed_out=how == "at-the-limit", error_type="NoMove" if how == "no-move" else None, work_s=hours, grade_s=1, usage=Usage())

    common.hardware_snapshot = lambda: HARDWARE
    hosted.check_power_limit = lambda: None
    hosted.wait_gpu_idle = wait_gpu_idle
    report = hosted.report_lab_mode
    hosted.report_lab_mode = lambda mode: (open(world / "site.log", "a").write(mode["reason"] + "\n"), report(mode))
    if "REAL_HARBOR" not in os.environ:
        harbor.HARBOR = world / "bin/harbor"
        harbor.run_try = run_try
        harbor.run_oracle = lambda spec, *, trial, run_dir: not (world / "oracle-fails").exists()
        harbor.remove_leftovers = lambda: None
        harbor.downloads_work = lambda: not (world / "offline").exists()
        harbor.CONTAINMENT = world / "bin/containment"
    def preflight(session):
        with open(world / "preflights", "a") as f:
            f.write(session.ref + "\n")
        if (world / "preflight-fails").exists():
            raise chess.PreflightFailed(f"{session.ref}: named no move")

    chess.run_try = run_try
    chess.preflight = preflight
    chess.versions = lambda: {"inspect": "0.3"}
    chess._pinned = lambda: True
    chess._grader_works = lambda: not (world / "oracle-fails").exists()
    harbor.ANSWER_TIMEOUT_S = 0.5
    session.EVAL_PORT = int((world / "port").read_text())
    session.ServerProcess = Server
    session.Telemetry = Telemetry
    session.get_engine = lambda name, cfg=None: Engine()
    queue.MIN_DISK_BYTES = 10**18 if (world / "disk-full").exists() else 0
    queue.HAND_BACK_RETRY_S = 0.1
    queue.RETRY_S, queue.GIVE_UP_S = map(float, os.environ["WAITS"].split())
    cli.app(args)


if __name__ == "__main__":
    signal.signal(signal.SIGINT, signal.default_int_handler)
    main()

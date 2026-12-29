"""One Terminal-Bench try through Harbor, and whether its result belongs to the model.

Harbor grades nearly everything and exits 0 whatever happened, so its exit code is never read. What a try was is
worked out from `result.json`, from what the proxy saw of the model's server, and from what Docker saw of the
container. Every command here needs the `docker` group.
"""

import contextlib
import json
import os
import re
import subprocess
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import httpx

from lab import paths
from lab.engines.base import ServerDialect
from lab.engines.process import ServerProcess
from lab.evals.proxy import CAP_TOKENS, AgentProxy
from lab.evals.records import Graded, Outcome, Plan, SetupFailed, Suite, TaskSpec

if TYPE_CHECKING:
    from lab.evals.benches import Check
    from lab.evals.session import Session

TBENCH = Path.home() / "tbench"
HARBOR = TBENCH / "harbor-venv/bin/harbor"
TASKS = TBENCH / "terminal-bench-2-1/tasks"
EXT = Path(__file__).parent / "ext"
CONTAINMENT = TBENCH / "setup/containment.sh"

REASON = "Benchmark "
HARNESS = "harbor"
METRIC = "tasks solved"
MIN_SHARED_TASKS = 38

#: Every trial's name starts with this, and so does everything `remove_leftovers` may delete.
PREFIX = "tb21-"
PROJECT = "com.docker.compose.project"

VERIFIER_MULTIPLIER = 3  # CheckedVerifier grades up to three times inside one trial
BUILD_S, AGENT_SETUP_S, MARGIN_S = 600, 360, 300
#: How long a healthy server may take over one token before it counts as hung.
ANSWER_TIMEOUT_S = 60.0

#: The child gets these and nothing else of ours: the environment can hold tokens and proxy settings.
KEPT_ENV = ("HOME", "PATH", "LANG", "TMPDIR")

#: Exceptions that say nothing about the model, and what caused them. This is for a try whose agent had started: before
#: that, nothing is the model's. A name that isn't here is the model's own result:
#: - AgentTimeoutError, ContextLengthExceededError and OutputLengthExceededError: the agent used up its time or its
#:   context. Terminus summarises first, so the last two mean that failed too.
#: - RuntimeError: Harbor raises it for any command that fails in the container, so the agent broke its shell, tmux or
#:   the container.
#: - TestsNeverRan and the others raised while grading: there is no reward then, and `_judge` asks why.
NOT_THE_MODELS: dict[str, Literal["model_server", "environment", "interrupted"]] = {
    # litellm, once its retries ran out: requests failed, so the model was never heard. A prompt too long for the
    # context isn't among them, Harbor turns that into ContextLengthExceededError. Nor is a reply the server
    # couldn't take apart, though it ends as InternalServerError: see `_judge`.
    "APIConnectionError": "model_server",
    "APIError": "model_server",
    "APIResponseValidationError": "model_server",
    "AuthenticationError": "model_server",
    "BadGatewayError": "model_server",
    "BadRequestError": "model_server",
    "InternalServerError": "model_server",
    "NotFoundError": "model_server",
    "PermissionDeniedError": "model_server",
    "RateLimitError": "model_server",
    "ServiceUnavailableError": "model_server",
    "Timeout": "model_server",
    "UnprocessableEntityError": "model_server",
    "UnsupportedParamsError": "model_server",
    # This machine, outside the container: no disk, no memory, no docker command.
    "OSError": "environment",
    "FileNotFoundError": "environment",
    "PermissionError": "environment",
    "BlockingIOError": "environment",
    "MemoryError": "environment",
    # Someone signalled Harbor.
    "CancelledError": "interrupted",
}

#: What nearly every grader fetches first, one URL per host it goes through. pypi.org and files.pythonhosted.org are
#: separate services, and GitHub hands release files to a third.
DOWNLOADS = (
    "http://archive.ubuntu.com/ubuntu/dists/noble/InRelease",
    "http://deb.debian.org/debian/dists/bookworm/InRelease",
    "https://astral.sh/uv/0.9.5/install.sh",
    "https://github.com/astral-sh/uv/releases/download/0.9.5/uv-x86_64-unknown-linux-gnu.tar.gz",
    "https://pypi.org/simple/pytest/",
    "https://files.pythonhosted.org/packages/py3/p/pytest/pytest-8.4.1-py3-none-any.whl",
)
CURL_IMAGE = "alexgshaw/configure-git-webserver:20251031"  # one of the suite's own, with curl already in it


def suite() -> Suite:
    return Suite.model_validate_json((paths.SUBSETS / "terminal-bench-2.1.json").read_text())


def trial_name(n: int, task: TaskSpec, try_n: int) -> str:
    return f"{PREFIX}r{n}-{task.id}-t{try_n}"


def public_facts(plan: Plan) -> dict[str, Any]:
    images = {t.id: f"{t.image}@{t.digest}" for t in plan.suite.tasks if isinstance(t, TaskSpec)}
    return {"cap": {"cap_tokens": CAP_TOKENS}, "suite": {"key": plan.suite.key, "commit": plan.suite.commit, "images": images}}


def versions() -> dict[str, str]:
    commands = {HARNESS: [str(HARBOR), "--version"], "docker": ["docker", "version", "--format", "{{.Server.Version}}"]}
    return {k: subprocess.run(v, capture_output=True, text=True, check=True, timeout=60).stdout.strip() for k, v in commands.items()}


def machine_checks(plan: Plan, home: Path, n: int) -> list["Check"]:
    return [("Docker", remove_leftovers), ("the firewall", lambda: subprocess.run([str(CONTAINMENT)], check=True, timeout=300)),
            *grader_checks(plan, home, n)]


def grader_checks(plan: Plan, home: Path, n: int) -> list["Check"]:
    """One official solution, of a different task each time, so one that broke can't hold up the queue on its own."""
    task = plan.suite.tasks[n % len(plan.suite.tasks)]
    trial = f"{PREFIX}oracle-{task.id}-{time.strftime('%Y%m%dT%H%M%S')}"
    return [("the grader", lambda: run_oracle(task, trial=trial, run_dir=home / "oracle"))]


def task_checks() -> list["Check"]:
    return [("Docker", remove_leftovers), ("the internet", downloads_work)]


def preflight(session: "Session") -> None:
    """The first tasks show as much."""


def run_try(spec: TaskSpec, *, trial: str, run_dir: Path, upstream: str, dialect: ServerDialect, model_name: str, ctx: int,
            server_alive: Callable[[], bool], energy_j: Callable[[], float]) -> Outcome:
    """Run one try to its end and say what it was. Nothing a trial does makes this raise."""
    model_info = {"max_input_tokens": ctx, "max_output_tokens": CAP_TOKENS,
                  "input_cost_per_token": 0, "output_cost_per_token": 0}
    # Harbor refuses a hosted_vllm name with a slash in it, and the server answers to nothing else. So Harbor's own
    # name is a placeholder, and the real one goes in with each request.
    call = {"timeout": 1200, "model": f"hosted_vllm/{model_name}"}
    trial_dir = _new_trial_dir(run_dir, trial)
    joules = energy_j()
    with AgentProxy(upstream, dialect, ctx, trial=trial, log=run_dir / "logs/requests.jsonl", replies=trial_dir / "replies.jsonl") as agent:
        ran = _run_harbor(spec, trial_dir, [
            "-a", "terminus-2", "-m", "hosted_vllm/lab",
            "--agent-kwarg", f"api_base={agent.base_url}",
            "--agent-kwarg", f"model_info={json.dumps(model_info)}",
            "--agent-kwarg", f"llm_call_kwargs={json.dumps(call)}",
            "--agent-kwarg", "proactive_summarization_threshold=36000",
            "--agent-kwarg", "record_terminal_session=false",
        ])
    joules = energy_j() - joules
    server_lost = agent.server_lost or not server_alive() or not answers(upstream, model_name)
    return _judge(spec, ran, agent, server_lost=server_lost, gpu_j=round(joules, 1))


def run_oracle(spec: TaskSpec, *, trial: str, run_dir: Path) -> bool:
    """Whether the task's own solution passes here, which takes Docker, the network and the grader all working."""
    return _reward(_run_harbor(spec, _new_trial_dir(run_dir, trial), ["-a", "oracle"]).result) == 1


def answers(upstream: str, model_name: str) -> bool:
    """A process that runs isn't proof: vLLM outlives its dead engine for a while, and a server that hangs looks
    like a slow model. So it must be healthy and say something to a one-token request within a minute. An error
    will do, because llama-server calls a reply cut that short malformed."""
    body = {"model": model_name, "messages": [{"role": "user", "content": "Say ok."}], "max_tokens": 1}
    try:
        if not httpx.get(f"{upstream}/health", timeout=ANSWER_TIMEOUT_S).is_success:
            return False
        httpx.post(f"{upstream}/v1/chat/completions", json=body, timeout=ANSWER_TIMEOUT_S)
        return True
    except httpx.HTTPError:
        return False


# -- running Harbor ----------------------------------------------------------------------------
@dataclass(frozen=True)
class DockerSaw:
    """What happened to a trial's container. Harbor deletes it at the end, so this is recorded as it happens."""

    oom_kills: int
    #: When something first signalled the container from outside. Harbor does too, once grading is over.
    killed_at: float | None
    #: Docker itself went away before the trial ended, taking the container with it.
    docker_died: bool


@dataclass(frozen=True)
class Ran:
    #: Harbor's result.json. None when it never got to write one.
    result: dict[str, Any] | None
    docker: DockerSaw
    stuck: bool


def _new_trial_dir(run_dir: Path, trial: str) -> Path:
    if not trial.startswith(PREFIX):
        raise ValueError(f"trial {trial!r} must start with {PREFIX!r}, or its leftovers would never be removed")
    trial_dir = run_dir / "trials" / trial
    trial_dir.mkdir(parents=True)  # a second trial of the same name would read the first one's result
    return trial_dir


def _deadline_s(spec: TaskSpec) -> float:
    return BUILD_S + AGENT_SETUP_S + spec.agent_timeout_s + VERIFIER_MULTIPLIER * spec.verifier_timeout_s + MARGIN_S


def _run_harbor(spec: TaskSpec, trial_dir: Path, agent: list[str]) -> Ran:
    argv = [
        str(HARBOR), "trial", "start", "-p", str(TASKS / spec.id), *agent,
        "--agent-timeout", str(spec.agent_timeout_s),
        "--extra-docker-compose", str(EXT / "limits.yaml"),
        "--verifier", "lab_verifier:CheckedVerifier",
        "--verifier-timeout-multiplier", str(VERIFIER_MULTIPLIER),
        "--trials-dir", str(trial_dir.parent), "--trial-name", trial_dir.name,
    ]
    env = {k: os.environ[k] for k in KEPT_ENV if k in os.environ} | {
        "HARBOR_TELEMETRY": "0", "PYTHONPATH": str(EXT), "PYTHONDONTWRITEBYTECODE": "1",
        "LITELLM_LOCAL_MODEL_COST_MAP": "True",  # or importing litellm downloads a price list
    }
    with _watch_docker(trial_dir.name) as saw, ServerProcess(argv, log_path=trial_dir / "harbor.log", env=env) as harbor:
        try:
            harbor.proc.wait(_deadline_s(spec))
            stuck = False
        except subprocess.TimeoutExpired:
            stuck = True
        docker = saw()
    if stuck:
        # Harbor dies on SIGTERM without stopping its container.
        with contextlib.suppress(subprocess.SubprocessError):
            remove_leftovers()
    written = trial_dir / "result.json"
    return Ran(json.loads(written.read_text()) if written.exists() and not stuck else None, docker, stuck)


@contextlib.contextmanager
def _watch_docker(trial: str):
    """Follow Docker's events for one trial's containers. Yields a function that says what they were so far."""
    # Harbor calls the session `<trial>__env`, and makes a compose project name of it this way.
    project = re.sub(r"[^a-z0-9_-]", "-", f"{trial}__env".lower())
    with tempfile.TemporaryFile("w+") as out:
        watcher = subprocess.Popen(
            ["docker", "events", "--filter", f"label={PROJECT}={project}", "--filter", "event=oom", "--filter", "event=kill",
             "--format", "{{.Action}} {{.TimeNano}}"], stdout=out, stderr=subprocess.DEVNULL)

        def saw() -> DockerSaw:
            died = watcher.poll() is not None
            out.seek(0)
            events = [line.split() for line in out]
            kills = [int(at) / 1e9 for action, at in events if action == "kill"]
            return DockerSaw(sum(action == "oom" for action, _ in events), min(kills, default=None), died)

        try:
            yield saw
        finally:
            watcher.kill()
            watcher.wait()


# -- whose result it is ------------------------------------------------------------------------
def _judge(spec: TaskSpec, ran: Ran, agent: AgentProxy, *, server_lost: bool, gpu_j: float) -> Outcome:
    result = ran.result or {}
    error = (result.get("exception_info") or {}).get("exception_type")
    if server_lost:
        return SetupFailed(cause="model_server", error_type=error)
    if ran.stuck:
        return SetupFailed(cause="stuck")
    if not result.get("agent_execution"):
        return SetupFailed(cause="environment", error_type=error)
    malformed = error == "InternalServerError" and agent.ended_malformed
    if not malformed and (cause := NOT_THE_MODELS.get(error)):
        return SetupFailed(cause=cause, error_type=error)
    if not result.get("verifier"):
        return SetupFailed(cause="environment", error_type=error)

    reward = _reward(result)
    if reward is None:
        graded_until = _time(result["verifier"]["finished_at"])
        if ran.docker.docker_died or (ran.docker.killed_at or graded_until) < graded_until:
            return SetupFailed(cause="environment", error_type=error)
        if not (downloads_work() and _grader_reports(spec)):
            return SetupFailed(cause="grading", error_type=error)
        # The same grader reports in a container the model never touched, so it was the model that broke this one.

    metadata = (result.get("agent_result") or {}).get("metadata") or {}
    return Graded(
        passed=reward == 1,
        timed_out=error == "AgentTimeoutError",
        error_type=error,
        turns=metadata.get("n_episodes"),
        summaries=metadata.get("summarization_count"),
        work_s=_seconds(result["agent_execution"]),
        grade_s=_seconds(result["verifier"]),
        gpu_j=gpu_j,
        oom_kills=ran.docker.oom_kills,
        usage=agent.usage,
    )


def _reward(result: dict[str, Any] | None) -> float | None:
    graded = (result or {}).get("verifier_result") or {}
    return (graded.get("rewards") or {}).get("reward")


def _time(iso: str) -> float:
    return datetime.fromisoformat(iso).timestamp()


def _seconds(timing: dict[str, str]) -> float:
    return round(_time(timing["finished_at"]) - _time(timing["started_at"]), 1)


# -- the machine around it ---------------------------------------------------------------------
def remove_leftovers() -> None:
    """Remove the containers and networks of trials that never cleaned up. Only compose projects named like ours."""
    for kind, everything, remove in (("container", ["-a"], ["rm", "-f", "-v"]), ("network", [], ["rm"])):
        listed = _docker(kind, "ls", *everything, "--format", f'{{{{.ID}}}} {{{{.Label "{PROJECT}"}}}}').stdout
        ours = [line.split()[0] for line in listed.splitlines() if line.partition(" ")[2].startswith(PREFIX)]
        if ours:
            _docker(kind, *remove, *ours)


def downloads_work() -> bool:
    """Whether a clean container reaches every host the graders download from. Takes a few seconds."""
    fetch = " & ".join(f"curl -fsSL --retry 2 --max-time 20 -r 0-0 -o /dev/null {url} || touch /tmp/failed" for url in DOWNLOADS)
    return _clean_container(CURL_IMAGE, f"{fetch} & wait; ! test -e /tmp/failed", timeout_s=90)


def _grader_reports(spec: TaskSpec) -> bool:
    """Whether the task's own grader gets as far as a report in a clean container. It fails its tests there, of
    course. What counts is that its tools downloaded and pytest ran."""
    return _clean_container(
        spec.image, "cp -r /grader /tests; mkdir -p /logs/verifier; bash /tests/test.sh; test -s /logs/verifier/ctrf.json",
        "--cpus", "1", "--memory", "2g", "--memory-swap", "2g", "-v", f"{TASKS / spec.id / 'tests'}:/grader:ro",
        timeout_s=spec.verifier_timeout_s)


def _clean_container(image: str, script: str, *options: str, timeout_s: float) -> bool:
    try:
        # Labelled as ours, so one that outlives its time limit is a leftover like any other.
        _docker("run", "--rm", "--pull", "never", "--label", f"{PROJECT}={PREFIX}check", *options, image,
                "timeout", str(timeout_s), "bash", "-c", script, timeout_s=timeout_s + 60)
        return True
    except subprocess.SubprocessError:
        return False


def _docker(*args: str, timeout_s: float = 60) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["docker", *args], check=True, capture_output=True, text=True, timeout=timeout_s)

"""Epoch AI's Chess Puzzles through their own task code, one puzzle per process, and whether a result is the model's.

The task is Epoch's at a pinned commit, with one change: a model may think until its own context is full (`limit`), where
their runs allow 1,000,000 tokens and summarise along the way. Then it must name its move at once. How much context a model
gets on this card is part of what is measured. The puzzles are read from the checkout and never copied, since
the repository has no license.
"""

import json
import os
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from lab import catalog
from lab.engines.base import ServerDialect
from lab.engines.process import ServerProcess
from lab.evals import effort
from lab.evals.harbor import KEPT_ENV, answers
from lab.evals.proxy import FINAL_TOKENS, AgentProxy
from lab.evals.records import Graded, Outcome, Plan, SetupFailed, Suite, Task

if TYPE_CHECKING:
    from lab.evals.benches import Check
    from lab.evals.session import Session

CHECKOUT = Path.home() / "evals/chess-puzzles"
COMMIT = "32a4269348e7bca5515753b4ceaaf2363cbc2ef7"
GRADER_CHECK = Path(__file__).parent / "ext/chess_grader_check.py"
PUZZLES = 100

#: What a puzzle's prompt and the notes between a model's replies may take of its context.
PROMPT_TOKENS = 1_000
#: Too many for any puzzle to reach, so Epoch's summarising never starts.
NEVER_SUMMARISE = 1_000_000
#: Filling the largest context, 256k, takes about 20 minutes at the speed of a short one.
DEADLINE_S = 3600.0
#: Enough for the first thoughts and too little to finish them, which is the point of the preflight.
PREFLIGHT_TOKENS = 1_500
PREFLIGHT_TRIES = 3
#: Two short answers. Long hangs here would add up to more than the service's watchdog allows.
PREFLIGHT_DEADLINE_S = 300.0
#: Inspect counts tokens before every request, with a table it downloads. By default that is kept in /tmp, which a reboot
#: empties, and then no puzzle could start without the internet.
TOKEN_TABLES = CHECKOUT / ".venv/tiktoken"

REASON = "Chess puzzles "
HARNESS = "inspect"
METRIC = "puzzles solved"
MIN_SHARED_TASKS = 95


class PreflightFailed(RuntimeError):
    pass


def suite() -> Suite:
    tasks = tuple(Task(id=f"puzzle-{n:03}", category="chess", difficulty="unrated") for n in range(1, PUZZLES + 1))
    return Suite(key="chess-puzzles-2.1.0", commit=COMMIT, dropped={}, tasks=tasks)


def limit(ctx: int) -> int:
    """Everything a model with this context may write for one puzzle, thinking included, so that its move still fits."""
    return ctx - FINAL_TOKENS - PROMPT_TOKENS


def trial_name(n: int, task: Task, try_n: int) -> str:
    return f"chess-r{n}-{task.id}-t{try_n}"


def public_facts(plan: Plan) -> dict[str, Any]:
    return {"cap": {"final_tokens": FINAL_TOKENS, "prompt_tokens": PROMPT_TOKENS}, "suite": {"key": plan.suite.key, "commit": plan.suite.commit}}


def versions() -> dict[str, str]:
    return {HARNESS: _run([str(_bin("inspect")), "--version"], timeout_s=60)}


# -- checks --------------------------------------------------------------------------------------
def machine_checks(plan: Plan, home: Path, n: int) -> list["Check"]:
    return [("the puzzles", _pinned), *grader_checks(plan, home, n)]


def grader_checks(plan: Plan, home: Path, n: int) -> list["Check"]:
    return [("the grader", _grader_works)]


def task_checks() -> list["Check"]:
    return []


def remove_leftovers() -> None:
    """Nothing outlives a puzzle's own process."""


def _pinned() -> bool:
    git = ["git", "-C", str(CHECKOUT)]
    return _run([*git, "rev-parse", "HEAD"]) == COMMIT and not _run([*git, "status", "--porcelain", "--untracked-files=no"])


def _grader_works() -> bool:
    """Epoch's grader passes every known answer and no wrong one, and Inspect can count tokens."""
    return _run([str(_bin("python")), str(GRADER_CHECK)], timeout_s=120) == f"{PUZZLES} {PUZZLES} 0"


def preflight(session: "Session") -> None:
    """The way from a model to a graded move, on a puzzle it has no room to think through: it is cut off, still has its
    thoughts when it is asked again, and then names a move through the tool. Raises PreflightFailed."""
    for n in range(PREFLIGHT_TRIES):
        trial = f"chess-preflight-{time.strftime('%Y%m%dT%H%M%S')}-{n}"
        outcome = run_try(suite().tasks[0], trial=trial, run_dir=session.rd.path, upstream=session.url, dialect=session.dialect,
                          model_name=session.ref, ctx=session.cfg.params.ctx, server_alive=session.alive,
                          energy_j=session.telemetry.energy_j, tokens=PREFLIGHT_TOKENS, deadline_s=PREFLIGHT_DEADLINE_S)
        if (problem := _preflight_problem(outcome, session.rd.path / "trials" / trial)) is None:
            return
        print(f"{session.ref} preflight {n + 1}: {problem}", flush=True)
    raise PreflightFailed(f"{session.ref}: {problem}")


def _preflight_problem(outcome: Outcome, trial_dir: Path) -> str | None:
    if isinstance(outcome, SetupFailed):
        return f"no result ({outcome.cause}, {outcome.error_type})"
    if not outcome.timed_out:
        return None if outcome.error_type is None else "answered without a move"
    if outcome.error_type:
        return "named no move when it was cut off"
    asked = [json.loads(line)["prompt_tokens"] for line in (trial_dir / "replies.jsonl").read_text().splitlines()]
    if asked[-1] - asked[0] < PREFLIGHT_TOKENS * 0.8:
        return "lost its thoughts when it was cut off"
    return None


# -- one puzzle ----------------------------------------------------------------------------------
def run_try(task: Task, *, trial: str, run_dir: Path, upstream: str, dialect: ServerDialect, model_name: str, ctx: int,
            server_alive: Callable[[], bool], energy_j: Callable[[], float], tokens: int | None = None, deadline_s: float | None = None) -> Outcome:
    """Run one puzzle to its end and say what it was. `tokens` is for less than the context has room for."""
    tokens = tokens or limit(ctx)
    trial_dir = run_dir / "trials" / trial
    trial_dir.mkdir(parents=True)  # a second trial of the same name would read the first one's result
    least_thinking = effort.LEAST[catalog.load_config(model_name)[0].base]
    joules = energy_j()
    with AgentProxy(upstream, dialect, ctx, trial=trial, log=run_dir / "logs/requests.jsonl", replies=trial_dir / "replies.jsonl",
                    total_tokens=tokens, final_template=least_thinking) as agent:
        started = time.monotonic()
        stuck = _run_inspect(task, trial_dir, agent.base_url, model_name, tokens, deadline_s or DEADLINE_S)
        seconds = time.monotonic() - started
    joules = energy_j() - joules
    server_lost = agent.server_lost or not server_alive() or not answers(upstream, model_name)
    return _judge(None if stuck else _sample(trial_dir), agent, stuck=stuck, server_lost=server_lost, seconds=seconds, gpu_j=round(joules, 1))


def _run_inspect(task: Task, trial_dir: Path, base_url: str, model_name: str, tokens: int, deadline_s: float) -> bool:
    """Whether it had to be stopped. Its exit code says nothing that its log doesn't."""
    argv = [
        str(_bin("inspect")), "eval", f"{CHECKOUT / 'bench/task/chess_puzzles/__init__.py'}@Chess Puzzles",
        "--model", f"openai-api/lab/{model_name}", "--sample-id", str(int(task.id.rpartition("-")[2])),
        "-T", f"max_output_tokens={tokens}", "-T", f"compaction_threshold_tokens={NEVER_SUMMARISE}",
        # Its client gives up on an answer after ten minutes by default, and then asks for the same one again.
        # Nor does it ask again after an error: a second answer to the same question would be a second try at the puzzle.
        "-M", f"client_timeout={DEADLINE_S:.0f}", "-M", "max_retries=0", "--max-retries", "0",
        "--log-dir", str(trial_dir / "inspect"), "--log-format", "json", "--display", "none",
    ]
    env = {k: os.environ[k] for k in KEPT_ENV if k in os.environ} | {"LAB_API_KEY": "none", "LAB_BASE_URL": base_url,
                                                                    "TIKTOKEN_CACHE_DIR": str(TOKEN_TABLES)}
    with ServerProcess(argv, log_path=trial_dir / "inspect.log", env=env) as inspect:
        try:
            inspect.proc.wait(deadline_s)
            return False
        except subprocess.TimeoutExpired:
            return True


def _sample(trial_dir: Path) -> dict[str, Any] | None:
    """The puzzle's record in Inspect's log. None when there is none."""
    logs = sorted((trial_dir / "inspect").glob("*.json"))
    if not logs:
        return None
    try:
        return (json.loads(logs[-1].read_text()).get("samples") or [None])[0]
    except json.JSONDecodeError:
        return None


def _judge(sample: dict[str, Any] | None, agent: AgentProxy, *, stuck: bool, server_lost: bool, seconds: float, gpu_j: float) -> Outcome:
    error = ((sample or {}).get("error") or {}).get("message")
    if server_lost:
        return SetupFailed(cause="model_server", error_type="ServerLost")
    if stuck:
        return SetupFailed(cause="stuck")
    if any(e.get("no_allowance") for e in agent.entries):  # Inspect thought there were tokens left, so it never asked for a move
        return SetupFailed(cause="environment", error_type="TokensMiscounted")
    malformed = error is not None and agent.ended_malformed
    score = next(iter(((sample or {}).get("scores") or {}).values()), None)
    if not malformed and (error or score is None):
        return SetupFailed(cause="environment", error_type="NoScore" if error is None else "InspectError")
    assert sample is not None
    submitted = any(m["role"] == "tool" and m.get("function") == "submit_answer" for m in sample["messages"])
    return Graded(
        passed=score is not None and score["value"] == "C",
        timed_out=bool(sample["metadata"].get("forced_final_answer")),
        error_type="MalformedReply" if malformed else None if submitted else "NoMove",
        turns=len(agent.entries),
        summaries=0,
        work_s=round(sample["total_time"], 1),
        grade_s=round(seconds - sample["total_time"], 1),  # and starting Inspect, which is most of it
        gpu_j=gpu_j,
        usage=agent.usage,
    )


def _bin(name: str) -> Path:
    return CHECKOUT / ".venv/bin" / name


def _run(argv: list[str], timeout_s: float = 30) -> str:
    env = os.environ | {"TIKTOKEN_CACHE_DIR": str(TOKEN_TABLES)}
    return subprocess.run(argv, capture_output=True, text=True, check=True, timeout=timeout_s, env=env).stdout.strip()

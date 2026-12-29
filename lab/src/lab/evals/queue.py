"""The unattended loop: do what `Position.next` says, record it, repeat, for days and across crashes.

The log is the only memory. A run that starts reads it, a run that dies leaves at most one try without an end. The
machine stays in lab mode from the first step until the queue has ended, and then chat comes back.
"""

import os
import shutil
import socket
import sys
import time
import traceback
from collections.abc import Callable
from contextlib import suppress
from datetime import datetime
from pathlib import Path

import pynvml

from lab import catalog, paths
from lab.bench.common import now_iso
from lab.gpu import hosted
from lab.gpu.hosted import GpuBusy, exclusive_gpu
from lab.gpu.lock import LockBusy
from lab.gpu.power import PowerLimitTooHigh
from lab.evals import interrupt, state
from lab.evals.benches import BENCHES, Bench, Check
from lab.evals.chess import PreflightFailed
from lab.evals.interrupt import deferred
from lab.evals.position import SPOILED_TASKS, Finished, Position, RunTask, Step, TrialOver
from lab.evals.records import BootFailed, Event, Plan, QueueEnded, Reopened, SetupFailed, TrialPassed, TryEnded, TryStarted
from lab.evals.report import trial_problems
from lab.evals.session import BootError, Session, check_port_free, serve, stop_orphans

RETRY_S = 600.0
GIVE_UP_S = 12 * 3600.0
MIN_DISK_BYTES = 50 * 10**9
#: Starts in a row that finish no try. The service's own start limit only sees crashes that come quickly.
FRUITLESS_STARTS = 10
HAND_BACK_RETRY_S = 30.0
REASON_MAX = 80
#: The exit code after a signal. The unit takes it for a clean stop, and starts the queue again unless it was told to stop.
STOPPED = 143


class NotReady(RuntimeError):
    """A check that must pass before the next step does not. `what` goes to the public site."""

    def __init__(self, what: str, detail: object = ""):
        super().__init__(f"{what}: {detail}")
        self.what = what


class GaveUp(RuntimeError):
    pass


class TrialFailed(RuntimeError):
    """The first tasks went badly enough that a person should look before the rest run."""


def _say(msg: str) -> None:
    """Progress, on a pipe that may already be gone: a dropped login must not end a queue that has days left."""
    try:
        print(msg, file=sys.stderr, flush=True)
    except OSError:
        pass


def _check(what: str, check: Callable[[], object]) -> None:
    """A check fails by returning False or by raising, whatever it raises."""
    try:
        passed = check()
    except Exception as e:
        raise NotReady(what, e) from e
    if passed is False:
        raise NotReady(what, "check failed")


def _blames_machine(event: Event) -> bool:
    return isinstance(event, TryEnded) and isinstance(event.outcome, SetupFailed) and event.outcome.cause in ("environment", "grading")


def _beat() -> None:
    """Tell systemd's watchdog that the queue moves. It restarts a service that says nothing for WatchdogSec."""
    if address := os.environ.get("NOTIFY_SOCKET"):
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as s:
            s.sendto(b"WATCHDOG=1", address.replace("@", "\0", 1))


class Queue:
    def __init__(self, home: Path):
        self.home = home
        self.plan = state.load_plan(home)
        self.bench = BENCHES[self.plan.bench]
        self.log = state.EventLog(home)
        self.position = Position(self.plan, self.log.events)
        self.waiting_since: float | None = None
        self.grader_checks = 0
        self.preflown: set[str] = set()

    def record(self, event: Event) -> None:
        self.log.append(event)
        self.position.apply(event)
        self.waiting_since = None
        _beat()

    # -- the loop --------------------------------------------------------------
    def run(self) -> None:
        """Until the plan is done or the queue gives up. The log says which, and only then does chat come back."""
        if self.position.ended:
            if _chat_was_left_off(self.bench):
                give_chat_back()
            return
        try:
            self._count_start()
            self._work()
            failed = self.position.failed
            end = QueueEnded(at=now_iso(), reason="complete", detail=f"did not finish: {', '.join(failed)}" if failed else "")
        except GaveUp as e:
            end = QueueEnded(at=now_iso(), reason="gave_up", detail=str(e))
        except TrialFailed as e:
            end = QueueEnded(at=now_iso(), reason="trial_failed", detail=str(e))
        finally:
            with deferred(), suppress(Exception):
                self.bench.remove_leftovers()
        self.record(end)
        self._starts.unlink(missing_ok=True)
        _say(f"queue ended: {end.reason} {end.detail}")
        give_chat_back()

    def _work(self) -> None:
        while not isinstance(todo := self.position.next, Finished | QueueEnded):
            if isinstance(todo, TrialOver):
                if problems := trial_problems(self.position):
                    raise TrialFailed("; ".join(problems))
                self.record(TrialPassed(at=now_iso()))
                continue
            try:
                self._run_step(todo.step)
            except BootError as e:
                _say(f"{todo.step.ref} did not boot: {e}")
                self.record(BootFailed(at=now_iso(), ref=todo.step.ref, error_type=e.error_type))
                time.sleep(RETRY_S)  # or a GPU that is broken for an hour would cost every model its place in minutes
            except (LockBusy, GpuBusy, PowerLimitTooHigh, pynvml.NVMLError) as e:
                self._wait(todo.step, NotReady("the GPU", e))
            except NotReady as e:
                self._wait(todo.step, e)

    def _run_step(self, step: Step) -> None:
        self._tell_site(step)
        with exclusive_gpu(f"evals {step.ref}", cool=False):
            self._check_machine()
            _beat()
            with serve(self.plan, step.ref, self.home) as session:
                self._preflight(session)
                while isinstance(todo := self.position.next, RunTask) and todo.step == step:
                    self._until_task_can_start(todo, session)
                    self._run_try(todo, session)
                    self._tell_site(step)

    def _run_try(self, todo: RunTask, session: Session) -> None:
        (n, ref), task, try_n = todo
        trial = self.bench.trial_name(n, task, try_n)
        which = dict(ref=ref, round=n, task=task.id, try_n=try_n)
        _say(f"{ref} round {n}: {task.id}, try {try_n}")
        self.record(TryStarted(at=now_iso(), **which))
        try:
            outcome = self.bench.run_try(
                task, trial=trial, run_dir=session.rd.path, upstream=session.url, dialect=session.dialect, model_name=ref,
                ctx=session.cfg.params.ctx, server_alive=session.alive, energy_j=session.telemetry.energy_j)
        except Exception as e:  # noqa: BLE001 - one task that breaks the lab must not end the queue
            traceback.print_exc()
            outcome = SetupFailed(cause="environment", error_type=type(e).__name__)
        self.record(TryEnded(at=now_iso(), trial=trial, outcome=outcome, **which))
        self._starts.unlink(missing_ok=True)

    def _preflight(self, session: Session) -> None:
        """In a plan with a trial, what a model must show before its first task."""
        if not self.plan.trial or session.ref in self.preflown or self.position.has_graded(session.ref):
            return
        _say(f"{session.ref}: preflight")
        try:
            self.bench.preflight(session)
        except PreflightFailed as e:
            if not session.alive():
                raise BootError("the server died in the preflight") from e
            raise TrialFailed(f"preflight failed: {e}") from e
        self.preflown.add(session.ref)
        _beat()

    # -- checks ----------------------------------------------------------------
    def _check_machine(self) -> None:
        """What must hold before a model gets the GPU for hours."""
        if (free := shutil.disk_usage(paths.RUNS).free) < MIN_DISK_BYTES:
            raise NotReady("disk space", f"{free / 1e9:.0f} GB free")
        _check("the server's port", check_port_free)
        self._check_all(self.bench.machine_checks)

    def _check_all(self, checks: Callable[[Plan, Path, int], list[Check]]) -> None:
        self.grader_checks += 1
        for what, check in checks(self.plan, self.home, self.grader_checks - 1):
            _check(what, check)

    def _until_task_can_start(self, todo: RunTask, session: Session) -> None:
        if (n := len(self.position.spoiled)) >= SPOILED_TASKS:
            raise GaveUp(f"{n} tasks in a row failed, and not because of the model")
        if n > 1:
            self._wait(todo.step, NotReady("this machine", f"{n} tasks in a row failed"))
        while True:
            try:
                for what, check in self.bench.task_checks():
                    _check(what, check)
                # Or a machine that broke in the middle of a step would use up every task's tries in minutes.
                if any(map(_blames_machine, self.log.events[-1:])):
                    self._check_all(self.bench.grader_checks)
                break
            except NotReady as e:
                self._wait(todo.step, e)
        session.make_ready()

    def _wait(self, step: Step, why: NotReady) -> None:
        """One pause before a check is tried again. Gives up when nothing has happened for `GIVE_UP_S`."""
        now = time.monotonic()
        self.waiting_since = self.waiting_since or now
        waited = now - self.waiting_since
        _say(f"waiting for {why}")
        if waited >= GIVE_UP_S:
            raise GaveUp(f"waited {GIVE_UP_S / 3600:.0f} h for {why.what}")
        self._tell_site(step, f"waiting for {why.what} since {time.strftime('%H:%M', time.localtime(time.time() - waited))}")
        _beat()
        time.sleep(RETRY_S)

    # -- the rest ---------------------------------------------------------------
    @property
    def _starts(self) -> Path:
        return self.home / "starts"

    def _count_start(self) -> None:
        with open(self._starts, "a") as f:
            f.write(now_iso() + "\n")
        if (n := len(self._starts.read_text().splitlines())) > FRUITLESS_STARTS:
            raise GaveUp(f"{n - 1} starts in a row finished no task")

    def _tell_site(self, step: Step, now: str = "") -> None:
        """Keeps chat off and says why. `lab hosted recover` repeats this text to the site every two minutes."""
        name = catalog.load_base(catalog.load_config(step.ref)[0].base).name
        if not now:
            now = f"{self.position.done_in(step)} of {len(self.plan.suite.tasks)}"
            if last := next((e for e in reversed(self.log.events) if isinstance(e, TryEnded)), None):
                now += f", last task {datetime.fromisoformat(last.at).astimezone():%H:%M}"
        text = f"{self.bench.REASON}{self.position.number(step)}/{len(self.position.steps)} {name}, {now}"
        hosted.enter_lab_mode(text[:REASON_MAX])


# -- chat ----------------------------------------------------------------------
def _chat_was_left_off(bench: Bench) -> bool:
    """Whether a queue that ended died before chat was back: lab mode is still the queue's, or is over with chat not started."""
    if mode := hosted.lab_mode():
        return mode["reason"].startswith(bench.REASON)
    return not hosted.hosted_active()


def give_chat_back() -> None:
    """Tries for as long as it takes. A job may hold the GPU for a while, and nothing else would start chat again."""
    while True:
        try:
            _say(hosted.enter_hosting_mode())
            return
        except RuntimeError as e:
            _say(f"chat is not back yet: {e}")
        _beat()
        time.sleep(HAND_BACK_RETRY_S)


def reopen_queue() -> bool:
    """Let the service go on with a queue that has ended. False when it hasn't."""
    if (home := state.plan_dir()) is None:
        return False
    with state.queue_lock(home.name):
        log = state.EventLog(home)
        if not Position(state.load_plan(home), log.events).ended:
            return False
        log.append(Reopened(at=now_iso()))
        return True


def run_queue(*, reopen: bool = False) -> int:
    """Run the current plan to its end. Returns the exit code."""
    interrupt.install()
    if (home := state.plan_dir()) is None:
        _say(f"nothing is planned (`lab {state.group} plan`)")
        return 0
    try:
        with state.queue_lock(home.name):
            stop_orphans()
            queue = Queue(home)
            if reopen and queue.position.ended:
                queue.record(Reopened(at=now_iso()))
            queue.run()
    except KeyboardInterrupt:
        _say("stopped; the next start goes on from here, and chat stays off until then (or until `lab mode hosting`)")
        return STOPPED
    return 0

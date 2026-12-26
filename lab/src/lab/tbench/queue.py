"""The unattended loop: do what `Position.next` says, record it, repeat, for days and across crashes.

The log is the only memory. A run that starts reads it, a run that dies leaves at most one try without an end. The
machine stays in lab mode from the first step until the queue has ended, and then chat comes back.
"""

import os
import shutil
import socket
import subprocess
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
from lab.tbench import harbor, interrupt, state
from lab.tbench.interrupt import deferred
from lab.tbench.position import Position, RunTask, Step
from lab.tbench.records import BootFailed, Event, QueueEnded, Reopened, SetupFailed, TryEnded, TryStarted
from lab.tbench.session import BootError, Session, check_port_free, serve, stop_orphans

RETRY_S = 600.0
GIVE_UP_S = 12 * 3600.0
MIN_DISK_BYTES = 50 * 10**9
#: Starts in a row that finish no try. The service's own start limit only sees crashes that come quickly.
FRUITLESS_STARTS = 10
HAND_BACK_RETRY_S = 30.0
CONTAINMENT = harbor.TBENCH / "setup/containment.sh"
#: Opens every reason the queue gives for lab mode, which is how a later start knows that lab mode is its own.
REASON = "Benchmark "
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


def _say(msg: str) -> None:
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
    def __init__(self, home: Path, *, retry_s: float = RETRY_S, give_up_s: float = GIVE_UP_S):
        self.home = home
        self.retry_s = retry_s
        self.give_up_s = give_up_s
        self.plan = state.load_plan(home.name)
        self.events = state.EventLog(home)
        self.position = Position(self.plan, self.events.events)
        self.waiting_since: float | None = None
        self.oracles = 0

    def log(self, event: Event) -> None:
        self.events.append(event)
        self.position.apply(event)
        self.waiting_since = None
        _beat()

    # -- the loop --------------------------------------------------------------
    def run(self) -> None:
        """Until the plan is done or the queue gives up. The log says which, and only then does chat come back."""
        if self.position.ended:
            if _chat_was_left_off():
                give_chat_back()
            return
        try:
            self._count_start()
            self._work()
            failed = self.position.failed
            end = QueueEnded(at=now_iso(), reason="complete", detail=f"did not finish: {', '.join(failed)}" if failed else "")
        except GaveUp as e:
            end = QueueEnded(at=now_iso(), reason="gave_up", detail=str(e))
        finally:
            with deferred(), suppress(Exception):
                harbor.remove_leftovers()
        self.log(end)
        self._starts.unlink(missing_ok=True)
        _say(f"queue ended: {end.reason} {end.detail}")
        give_chat_back()

    def _work(self) -> None:
        while isinstance(todo := self.position.next, RunTask):
            try:
                self._run_step(todo.step)
            except BootError as e:
                _say(f"{todo.step.ref} did not boot: {e}")
                self.log(BootFailed(at=now_iso(), ref=todo.step.ref, error_type=e.error_type))
                time.sleep(self.retry_s)  # or a GPU that is broken for an hour would cost every model its place in minutes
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
                while isinstance(todo := self.position.next, RunTask) and todo.step == step:
                    self._until_task_can_start(todo, session)
                    self._run_try(todo, session)
                    self._tell_site(step)

    def _run_try(self, todo: RunTask, session: Session) -> None:
        (n, ref), task, try_n = todo
        trial = f"tb21-r{n}-{task.id}-t{try_n}"
        which = dict(ref=ref, round=n, task=task.id, try_n=try_n)
        _say(f"{ref} round {n}: {task.id}, try {try_n}")
        self.log(TryStarted(at=now_iso(), **which))
        try:
            outcome = harbor.run_try(
                task, trial=trial, run_dir=session.rd.path, upstream=session.url, dialect=session.dialect, model_name=session.name,
                ctx=session.cfg.params.ctx, server_alive=session.alive, energy_j=session.telemetry.energy_j)
        except Exception as e:  # noqa: BLE001 - one task that breaks the lab must not end the queue
            traceback.print_exc()
            outcome = SetupFailed(cause="environment", error_type=type(e).__name__)
        self.log(TryEnded(at=now_iso(), trial=trial, outcome=outcome, **which))
        self._starts.unlink(missing_ok=True)

    # -- checks ----------------------------------------------------------------
    def _check_machine(self) -> None:
        """What must hold before a model gets the GPU for hours."""
        if (free := shutil.disk_usage(paths.RUNS).free) < MIN_DISK_BYTES:
            raise NotReady("disk space", f"{free / 1e9:.0f} GB free")
        _check("the server's port", check_port_free)
        _check("Docker", harbor.remove_leftovers)
        _check("the firewall", lambda: subprocess.run([str(CONTAINMENT)], check=True, timeout=300))
        _check("the grader", self._oracle_passes)

    def _oracle_passes(self) -> bool:
        """One official solution, of a different task each time, so one that broke can't hold up the queue on its own."""
        task = self.plan.suite.tasks[self.oracles % len(self.plan.suite.tasks)]
        self.oracles += 1
        trial = f"tb21-oracle-{task.id}-{time.strftime('%Y%m%dT%H%M%S')}"
        return harbor.run_oracle(task, trial=trial, run_dir=self.home / "oracle")

    def _until_task_can_start(self, todo: RunTask, session: Session) -> None:
        while True:
            try:
                _check("Docker", harbor.remove_leftovers)
                _check("the internet", harbor.downloads_work)
                # Or a machine that broke in the middle of a step would use up every task's tries in minutes.
                if any(map(_blames_machine, self.events.events[-1:])):
                    _check("the grader", self._oracle_passes)
                break
            except NotReady as e:
                self._wait(todo.step, e)
        session.make_ready()

    def _wait(self, step: Step, why: NotReady) -> None:
        """One pause before a check is tried again. Gives up when nothing has happened for `give_up_s`."""
        now = time.monotonic()
        self.waiting_since = self.waiting_since or now
        waited = now - self.waiting_since
        _say(f"waiting for {why}")
        if waited >= self.give_up_s:
            raise GaveUp(f"waited {self.give_up_s / 3600:.0f} h for {why.what}")
        self._tell_site(step, f"waiting for {why.what} since {time.strftime('%H:%M', time.localtime(time.time() - waited))}")
        _beat()
        time.sleep(self.retry_s)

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
            if last := next((e for e in reversed(self.events.events) if isinstance(e, TryEnded)), None):
                now += f", last task {datetime.fromisoformat(last.at).astimezone():%H:%M}"
        text = f"{REASON}{self.position.number(step)}/{len(self.position.steps)} {name}, {now}"
        hosted.enter_lab_mode(text[:REASON_MAX])


# -- chat ----------------------------------------------------------------------
def _chat_was_left_off() -> bool:
    """Whether a queue that ended died before chat was back: lab mode is still the queue's, or is over with chat not started."""
    if mode := hosted.lab_mode():
        return mode["reason"].startswith(REASON)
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


def run_queue(*, reopen: bool = False, **waits: float) -> int:
    """Run the current plan to its end. Returns the exit code."""
    interrupt.install()
    # Without it `systemctl --user` reaches nothing, and chat could be neither stopped nor started.
    os.environ.setdefault("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}")
    if (home := state.plan_dir()) is None:
        _say("nothing is planned (`lab tbench plan`)")
        return 0
    try:
        with state.queue_lock(home.name):
            stop_orphans()
            queue = Queue(home, **waits)
            if reopen and queue.position.ended:
                queue.log(Reopened(at=now_iso()))
            queue.run()
    except KeyboardInterrupt:
        _say("stopped; the next start goes on from here, and chat stays off until then (or until `lab mode hosting`)")
        return STOPPED
    return 0

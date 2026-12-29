"""The queue's files, in state/tbench or state/evals: one directory per plan, `current` pointing at the plan that runs, and a lock.

<plan>/plan.json never changes. <plan>/events.jsonl only grows, one synced line per event. <plan>/runs/ links each
model to its run directory.
"""

import fcntl
import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from lab import paths
from lab.catalog import SLUG_RE
from lab.evals.records import EVENT, Event, Plan


class StateError(RuntimeError):
    pass


class QueueRunning(StateError):
    pass


#: The command group whose plans this process works on. Terminal-Bench has its own, since its installed queue reads
#: whatever plan is current there.
group = "tbench"


def root() -> Path:
    return paths.STATE / group


# -- plans -------------------------------------------------------------------
def _replace(path: Path, text: str) -> None:
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def write_plan(plan: Plan) -> Path:
    """Store a plan and make it the current one. The same plan twice is fine; another under its name is refused."""
    if not SLUG_RE.match(plan.name) or plan.name == "current":
        raise StateError(f"a plan's name must match {SLUG_RE.pattern} and not be 'current', got {plan.name!r}")
    home = root() / plan.name
    with queue_lock():
        if (home / "plan.json").is_file():
            if load_plan(home) != plan:
                raise StateError(f"plan {plan.name!r} already exists and says something else; a plan never changes, so pick another name")
        else:
            (home / "runs").mkdir(parents=True, exist_ok=True)
            _replace(home / "plan.json", plan.model_dump_json(indent=2))
        tmp = root() / "current.tmp"
        tmp.unlink(missing_ok=True)
        tmp.symlink_to(plan.name)
        tmp.replace(root() / "current")
    return home


def plan_dir(name: str | None = None) -> Path | None:
    """The directory of the named plan, or of the current one. None when nothing has been planned."""
    home = root() / (name or "current")
    if (home / "plan.json").is_file():
        return home.resolve()
    if name:
        raise StateError(f"no plan {name!r} in {root()}")
    return None


def load_plan(home: Path) -> Plan:
    return Plan.model_validate_json((home / "plan.json").read_text())


def run_link(home: Path, ref: str) -> Path:
    """The link to a model's one run directory for all its rounds."""
    return home / "runs" / ref.replace("/", "__")


# -- the event log -----------------------------------------------------------
def _whole_lines(path: Path) -> bytes:
    """The file up to its last newline. What follows is a line a power cut tore, or one being written right now."""
    data = path.read_bytes() if path.exists() else b""
    return data[: data.rfind(b"\n") + 1]


def read_events(home: Path) -> list[Event]:
    return [EVENT.validate_json(line) for line in _whole_lines(home / "events.jsonl").split(b"\n")[:-1]]


class EventLog:
    """The one writer. Needs the queue lock. Opening it cuts a torn last line off, so the next event starts a new one."""

    def __init__(self, home: Path):
        path = home / "events.jsonl"
        self.events = read_events(home)
        self._fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
        os.ftruncate(self._fd, len(_whole_lines(path)))

    def append(self, event: Event) -> None:
        line = event.model_dump_json().encode() + b"\n"
        while line:
            line = line[os.write(self._fd, line):]
        os.fsync(self._fd)
        self.events.append(event)


# -- one queue at a time -----------------------------------------------------
def started_at(pid: int) -> str | None:
    """When a process started, in clock ticks since boot, which tells it from a later one with the same id."""
    try:
        return Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()[19]
    except (OSError, IndexError):
        return None


@contextmanager
def queue_lock(plan: str = "-") -> Iterator[None]:
    root().mkdir(parents=True, exist_ok=True)
    fd = os.open(root() / "lock", os.O_RDWR | os.O_CREAT, 0o644)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise QueueRunning(f"a queue is already running (`lab {group} status`)") from None
        os.ftruncate(fd, 0)
        os.pwrite(fd, f"{os.getpid()} {started_at(os.getpid())} {plan}".encode(), 0)
        try:
            yield
        finally:
            os.ftruncate(fd, 0)
    finally:
        os.close(fd)


def running_pid(plan: str) -> int | None:
    """The process that runs this plan, from what it wrote into its lock. Trying the lock could make a starting queue lose it."""
    try:
        pid, started, running = (root() / "lock").read_text().split()
    except (OSError, ValueError):
        return None
    return int(pid) if running == plan and started_at(int(pid)) == started else None

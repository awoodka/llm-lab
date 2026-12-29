"""Where a queue stands and what it does next, from the plan and the event log alone.

Every rule that counts something is here: when an attempt is over, when a model gets a strike, what a strike does to
the order. Nothing here reads a clock, a file or the GPU, so the same log always gives the same answer.
"""

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import NamedTuple

from lab.evals.records import (
    BootFailed,
    Event,
    Graded,
    Plan,
    QueueEnded,
    Reopened,
    SetupFailed,
    Task,
    TrialPassed,
    TryEnded,
    TryStarted,
)

#: Setup failures that exclude an attempt.
SETUP_FAILURES = 3
#: Tries of any kind, interrupted ones too, after which an attempt is excluded.
TRIES = 5
#: In a row, for one strike.
BOOT_FAILURES = 2
CRASHED_TASKS = 3
#: Different tasks in a row that something other than the model spoiled, after which the rest would only be used up too.
SPOILED_TASKS = 5
#: The first sends a model to the back of the queue, the last drops it.
STRIKES = 2


class Step(NamedTuple):
    round: int
    ref: str


class RunTask(NamedTuple):
    step: Step
    task: Task
    try_n: int


class TrialOver(NamedTuple):
    """Every trial task is done. Whether that went well is for the queue to say."""


class Finished(NamedTuple):
    """Every attempt is graded, excluded or dropped. The log does not say so yet."""


@dataclass
class Attempt:
    """One model at one task in one round, over all its tries."""

    tries: int = 0
    setup_failures: int = 0
    graded: Graded | None = None

    @property
    def excluded(self) -> bool:
        return self.graded is None and (self.setup_failures >= SETUP_FAILURES or self.tries >= TRIES)

    @property
    def done(self) -> bool:
        return self.graded is not None or self.excluded


@dataclass
class Health:
    strikes: int = 0
    boot_failures: int = 0
    #: The tasks in a row whose first failure was the model's server dying.
    crashed: list[str] = field(default_factory=list)

    @property
    def failed(self) -> bool:
        return self.strikes >= STRIKES


class Position:
    def __init__(self, plan: Plan, events: Iterable[Event] = ()):
        self.plan = plan
        #: The steps still in the queue, finished ones included, in the order they run.
        self.steps = [Step(n, ref) for n in range(1, plan.rounds + 1) for ref in plan.refs]
        self.attempts = {(step, task.id): Attempt() for step in self.steps for task in plan.suite.tasks}
        self.health = {ref: Health() for ref in plan.refs}
        self.ended: QueueEnded | None = None
        self.trial_passed = plan.trial == 0
        #: The tasks in a row whose first failure was not the model server's.
        self.spoiled: list[str] = []
        for event in events:
            self.apply(event)

    def apply(self, event: Event) -> None:
        match event:
            case Reopened():
                # That accepts the trial as it went. One that ended before every model had its turn goes on instead.
                if self.ended and self.ended.reason == "trial_failed" and not self._trial_left:
                    self.trial_passed = True
                self.ended = None
                self.spoiled.clear()
            case TrialPassed():
                self.trial_passed = True
            case QueueEnded():
                self.ended = event
            case BootFailed(ref=ref):
                self.health[ref].boot_failures += 1
                if self.health[ref].boot_failures == BOOT_FAILURES:
                    self._strike(ref)
            case TryStarted(ref=ref):
                self.health[ref].boot_failures = 0
                self.attempts[Step(event.round, ref), event.task].tries += 1
            case TryEnded(ref=ref, outcome=Graded() as graded):
                self.health[ref].crashed.clear()
                self.spoiled.clear()
                self.attempts[Step(event.round, ref), event.task].graded = graded
            case TryEnded(outcome=SetupFailed(cause="interrupted")):
                pass  # counted when it started, like a try that a crash left without an end
            case TryEnded(ref=ref, outcome=SetupFailed(cause=cause)):
                attempt = self.attempts[Step(event.round, ref), event.task]
                attempt.setup_failures += 1
                crashed = self.health[ref].crashed
                if cause != "model_server":
                    crashed.clear()
                    if attempt.setup_failures == 1:
                        self.spoiled.append(event.task)
                # Tasks to be tried again end up next to each other, so only a task's first failure can tell a model that
                # crashes on everything from a few tasks that crash it.
                elif attempt.setup_failures == 1:
                    crashed.append(event.task)
                    if len(crashed) == CRASHED_TASKS:
                        self._strike(ref)

    def _strike(self, ref: str) -> None:
        self.health[ref] = Health(strikes=self.health[ref].strikes + 1)
        if self.health[ref].failed:
            self.steps = [s for s in self.steps if s.ref != ref]
        else:
            self.steps.sort(key=lambda s: s.ref == ref)

    @property
    def next(self) -> RunTask | TrialOver | Finished | QueueEnded:
        if self.ended:
            return self.ended
        if not self.trial_passed:
            return self._trial_left or TrialOver()
        return self._first_left(self.steps, self.plan.suite.tasks) or Finished()

    @property
    def trial_tasks(self) -> tuple[Task, ...]:
        return self.plan.suite.tasks[: self.plan.trial]

    @property
    def _trial_left(self) -> RunTask | None:
        return self._first_left([s for s in self.steps if s.round == 1], self.trial_tasks)

    def has_graded(self, ref: str) -> bool:
        return any(a.graded for (step, _), a in self.attempts.items() if step.ref == ref)

    def _first_left(self, steps: Iterable[Step], tasks: Iterable[Task]) -> RunTask | None:
        for step in steps:
            if left := [t for t in tasks if not self.attempts[step, t.id].done]:
                # A task whose setup failed waits until the step's other tasks had their turn, so a bad hour can't use up
                # all its tries, and a model that keeps crashing gets its strike before any task is excluded.
                task = min(left, key=lambda t: self.attempts[step, t.id].setup_failures)
                return RunTask(step, task, self.attempts[step, task.id].tries + 1)
        return None

    @property
    def ranked(self) -> list[str]:
        """The models that have not failed."""
        return [ref for ref in self.plan.refs if not self.health[ref].failed]

    @property
    def failed(self) -> list[str]:
        return [ref for ref in self.plan.refs if self.health[ref].failed]

    def done_in(self, step: Step) -> int:
        """How many of a step's tasks are over, one way or the other."""
        return sum(self.attempts[step, task.id].done for task in self.plan.suite.tasks)

    def number(self, step: Step) -> int:
        """Which step this is out of `steps`, counting the ones that are over. A step sent to the back gets a later number."""
        return 1 + sum(self.done_in(s) == len(self.plan.suite.tasks) for s in self.steps if s != step)

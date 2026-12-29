"""What the queue knows, as data.

A `Plan` never changes once written. Everything that happens is appended to an event log, and the queue's
position is worked out from the two (lab.evals.position), so a crash or a reboot loses at most the task that
was running.
"""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Task(Record):
    """One thing a model is graded on. A benchmark that needs to know more has a subclass."""

    id: str
    category: str
    difficulty: str


class TaskSpec(Task):
    """A Terminal-Bench task."""

    agent_timeout_s: float
    verifier_timeout_s: float
    image: str
    digest: str


class Suite(Record):
    """The locked task list, in the order every model runs it."""

    key: str
    commit: str
    dropped: dict[str, str]
    tasks: tuple[TaskSpec | Task, ...]


class Plan(Record):
    name: str
    refs: tuple[str, ...]
    rounds: int
    suite: Suite
    #: A key of lab.evals.benches.BENCHES, and the tier of the runs.
    bench: str = "terminal-bench"
    #: How many tasks every model does before any model goes on. The queue ends there if they went badly.
    trial: int = 0


class Usage(Record):
    """What one try cost the model server, summed from the proxy's log. Harbor's own counts are not used."""

    requests: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    #: None when a request came back without the count.
    cached_tokens: int | None = None
    reasoning_tokens: int | None = None
    request_s: float = 0.0
    cap_hits: int = 0
    errors: int = 0
    cancelled: int = 0


class Graded(Record):
    """The try is the model's result, pass or fail."""

    kind: Literal["graded"] = "graded"
    passed: bool
    #: The model used up what the benchmark allows for one task: its time, or its tokens.
    timed_out: bool = False
    #: Exception class name only. Messages can hold private paths.
    error_type: str | None = None
    turns: int | None = None
    summaries: int | None = None
    work_s: float
    grade_s: float
    gpu_j: float | None = None
    oom_kills: int = 0
    usage: Usage


class SetupFailed(Record):
    """The try says nothing about the model, so the task runs again."""

    kind: Literal["setup_failed"] = "setup_failed"
    cause: Literal["model_server", "environment", "grading", "stuck", "interrupted"]
    error_type: str | None = None


Outcome = Annotated[Graded | SetupFailed, Field(discriminator="kind")]


class TryStarted(Record):
    event: Literal["try_started"] = "try_started"
    at: str
    ref: str
    round: int
    task: str
    try_n: int


class TryEnded(Record):
    event: Literal["try_ended"] = "try_ended"
    at: str
    ref: str
    round: int
    task: str
    try_n: int
    trial: str
    outcome: Outcome


class BootFailed(Record):
    event: Literal["boot_failed"] = "boot_failed"
    at: str
    ref: str
    error_type: str


class TrialPassed(Record):
    event: Literal["trial_passed"] = "trial_passed"
    at: str


class QueueEnded(Record):
    """Nothing more runs until a `Reopened`. A reboot after this must not take the GPU again."""

    event: Literal["queue_ended"] = "queue_ended"
    at: str
    reason: Literal["complete", "gave_up", "trial_failed"]
    detail: str = ""


class Reopened(Record):
    """Someone looked and wants the queue to go on. After a failed trial that accepts the trial as it is."""

    event: Literal["reopened"] = "reopened"
    at: str


Event = Annotated[TryStarted | TryEnded | BootFailed | TrialPassed | QueueEnded | Reopened, Field(discriminator="event")]
EVENT: TypeAdapter[Event] = TypeAdapter(Event)

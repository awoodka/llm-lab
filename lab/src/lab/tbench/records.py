"""What the queue knows, as data.

A `Plan` never changes once written. Everything that happens is appended to an event log, and the queue's
position is worked out from the two (lab.tbench.position), so a crash or a reboot loses at most the task that
was running.
"""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class TaskSpec(Record):
    id: str
    category: str
    difficulty: str
    agent_timeout_s: float
    verifier_timeout_s: float
    image: str
    digest: str


class Suite(Record):
    """subsets/terminal-bench-2.1.json: the locked task list, in the order every model runs it."""

    key: str
    commit: str
    dropped: dict[str, str]
    tasks: tuple[TaskSpec, ...]


class Plan(Record):
    name: str
    refs: tuple[str, ...]
    rounds: int
    suite: Suite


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


class QueueEnded(Record):
    """Nothing more runs until a `Reopened`. A reboot after this must not take the GPU again."""

    event: Literal["queue_ended"] = "queue_ended"
    at: str
    reason: Literal["complete", "gave_up"]
    detail: str = ""


class Reopened(Record):
    event: Literal["reopened"] = "reopened"
    at: str


Event = Annotated[TryStarted | TryEnded | BootFailed | QueueEnded | Reopened, Field(discriminator="event")]
EVENT: TypeAdapter[Event] = TypeAdapter(Event)

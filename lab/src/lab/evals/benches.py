"""The benchmarks a queue can run. Each is a module with the names below, and a plan says which one it is for."""

from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from lab.evals import chess, harbor
from lab.evals.records import Outcome, Plan, Suite, Task

if TYPE_CHECKING:
    from lab.evals.session import Session

#: What is checked, in words the public site can show, and the check. It fails by returning False or by raising.
Check = tuple[str, Callable[[], object]]


class Bench(Protocol):
    #: Opens every reason a queue gives for lab mode, which is how a later start knows that lab mode is its own.
    REASON: str
    HARNESS: str
    METRIC: str
    #: Fewer tasks that every model was graded on than this is not the benchmark any more.
    MIN_SHARED_TASKS: int

    def suite(self) -> Suite: ...
    def trial_name(self, n: int, task: Task, try_n: int) -> str: ...
    def public_facts(self, plan: Plan) -> dict[str, Any]: ...
    def versions(self) -> dict[str, str]: ...
    #: Before a model gets the GPU for hours. `n` counts the grader's checks, for one that varies them.
    def machine_checks(self, plan: Plan, home: Path, n: int) -> list[Check]: ...
    #: Again after a try that the machine spoiled.
    def grader_checks(self, plan: Plan, home: Path, n: int) -> list[Check]: ...
    #: Before every task.
    def task_checks(self) -> list[Check]: ...
    #: With a trial: once per model before its first task. Raises chess.PreflightFailed.
    def preflight(self, session: "Session") -> None: ...
    def run_try(self, task: Any, **where: Any) -> Outcome: ...
    def remove_leftovers(self) -> None: ...


BENCHES: dict[str, Bench] = {"terminal-bench": harbor, "chess-puzzles": chess}

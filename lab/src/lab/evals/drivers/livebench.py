"""LiveBench v1, the 2024-11-25 release, graded by v1's own scorers.

The questions are the ones scripts/setup-livebench.sh exported with v1's loader. Coding is left out: its
grader runs the model's code, and the lab no longer has a sandbox to run it in.

Grading happens in LiveBench's own venv: one long-lived `livebench_bridge.py serve` process per lab
process, fed one {question, answer} line per grade. Scores are v1's, in [0, 1]; table reformatting, plot
unscrambling, the olympiad proofs and instruction following give partial credit.

Where sympy can't decide an AMPS Hard answer, v1 asks gpt-5-mini. The bridge gets no OpenAI key, so v1 records
an eval_error and scores the answer 0: a run counts those in `eval_grader_errors`.
"""

import json
import os
import random
import subprocess
import threading
from pathlib import Path
from typing import Any

from lab import paths
from lab.evals.drivers.base import Outcome, Subset, Task

BRIDGE = Path(__file__).with_name("livebench_bridge.py")
SETUP_HINT = "run scripts/setup-livebench.sh"


class LiveBench:
    key = "livebench"

    def __init__(self, questions: Path = paths.LIVEBENCH_QUESTIONS, home: Path = paths.LIVEBENCH):
        self.questions = questions
        self.python = home / "venv" / "bin" / "python"
        self.nltk_data = home / "nltk_data"
        self._bridge: subprocess.Popen | None = None
        self._lock = threading.Lock()

    def subset(self) -> Subset:
        if not self.questions.is_file():
            raise FileNotFoundError(f"no LiveBench questions at {self.questions}; {SETUP_HINT}")
        if not self.python.is_file():
            raise FileNotFoundError(f"no LiveBench grader venv at {self.python}; {SETUP_HINT}")
        tasks = []
        for line in self.questions.read_text().splitlines():
            q = json.loads(line)
            messages = [{"role": "user", "content": q["turns"][0]}]
            if q.get("system_prompt"):
                messages.insert(0, {"role": "system", "content": q["system_prompt"]})
            tasks.append(Task(id=q["question_id"], messages=messages, answer=str(q.get("ground_truth") or ""),
                              meta={"category": q["category"], "task": q["task"], "question": q}))
        source = json.loads(Path(f"{self.questions}.source.json").read_text())
        return Subset(name=f"livebench-{source['release']}", tasks=tasks, source=source)

    def grade(self, task: Task, answer: str) -> Outcome:
        reply = self._ask({"question": task.meta["question"], "answer": answer})
        return Outcome(score=float(reply["score"]), detail=reply["detail"])

    def _ask(self, request: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            bridge = self._start()
            assert bridge.stdin and bridge.stdout
            bridge.stdin.write(json.dumps(request) + "\n")
            bridge.stdin.flush()
            line = bridge.stdout.readline()
            if not line:
                self._bridge = None
                raise RuntimeError(f"the LiveBench grader exited (status {bridge.wait()}); its error is above")
            return json.loads(line)

    def _start(self) -> subprocess.Popen:
        if self._bridge is None or self._bridge.poll() is not None:
            env = {"PATH": os.environ.get("PATH", ""), "HOME": str(Path.home()), "HF_HOME": str(paths.HF_HOME),
                   "HF_HUB_OFFLINE": "1", "NLTK_DATA": str(self.nltk_data)}
            # -I also keeps the bridge's own directory off sys.path, where this file would shadow v1's package.
            self._bridge = subprocess.Popen(
                [str(self.python), "-I", "-W", "ignore", str(BRIDGE), "serve"],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env,
            )
        return self._bridge


class LiveBenchLite(LiveBench):
    """A fixed sample of the full set: the same number of questions from each category, picked by a seeded
    shuffle. It answers in under an hour what the full set takes a day or more for, at a wider error bar."""

    key = "livebench-lite"
    PER_CATEGORY = 10

    def subset(self) -> Subset:
        full = super().subset()
        by_category: dict[str, list[Task]] = {}
        for t in full.tasks:
            by_category.setdefault(t.meta["category"], []).append(t)
        tasks = []
        for category in sorted(by_category):
            picks = sorted(by_category[category], key=lambda t: t.id)
            random.Random(f"livebench-lite:{category}").shuffle(picks)
            tasks += picks[: self.PER_CATEGORY]
        return Subset(name=f"{full.name}-lite", tasks=tasks, source={**full.source, "per_category": self.PER_CATEGORY})

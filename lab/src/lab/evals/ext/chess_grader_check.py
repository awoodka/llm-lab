"""Run by the puzzles' own Python: how many puzzles there are, how many known answers the grader passes, and how many
wrong ones. Prints the three numbers. Counts a token first, which fetches the table for it when it is missing."""

import asyncio
import csv

from bench.task.chess_puzzles import PUZZLES_FILENAME
from bench.task.chess_puzzles.scorer import chess_move
from inspect_ai.model import ModelOutput
from inspect_ai.model._tokens import count_text_tokens
from inspect_ai.scorer import Target
from inspect_ai.solver import TaskState

WRONG = "a1a1"


async def passed(puzzle: dict[str, str], answer: str) -> bool:
    target = Target(puzzle["target"])
    state = TaskState(model="lab/check", sample_id=1, epoch=1, input=puzzle["input"], messages=[], target=target,
                      output=ModelOutput.from_content("check", answer))
    score = await chess_move()(state, target)
    return score is not None and score.value == "C"


async def main() -> None:
    count_text_tokens("a")
    with open(PUZZLES_FILENAME) as f:
        puzzles = list(csv.DictReader(f))
    right = [await passed(p, p["target"]) for p in puzzles]
    wrong = [await passed(p, WRONG) for p in puzzles]
    print(len(puzzles), sum(right), sum(wrong))


asyncio.run(main())

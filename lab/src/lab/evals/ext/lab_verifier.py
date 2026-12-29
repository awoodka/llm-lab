"""Harbor verifier that tells "the tests failed" from "the tests never ran".

Harbor loads this by import string inside its own environment, so it must not import anything from `lab`.
Every Terminal-Bench grader downloads its tools first and writes a reward of 0 on any failure, so a reward
alone can't be trusted. pytest's report exists only when the tests ran.
"""

import asyncio

from harbor.verifier.verifier import Verifier

RETRY_PAUSES_S = (30, 90)


class TestsNeverRan(RuntimeError):
    pass


class CheckedVerifier(Verifier):
    async def verify(self):
        for pause in (*RETRY_PAUSES_S, None):
            result = await super().verify()
            if (self.trial_paths.verifier_dir / "ctrf.json").exists():
                return result
            if pause is not None:
                await asyncio.sleep(pause)
        raise TestsNeverRan("pytest wrote no report, so the grade is not a result")

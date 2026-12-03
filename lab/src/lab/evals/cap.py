"""The answer cap: how many tokens one answer may use, thinking included. The same for every config.

A fixed number keeps quality and speed apart: a faster config answers sooner, never longer. Set it from the
calibration run in docs/plan.md, which scores every answer at the largest cap the context allows, so a smaller
cap's score can be read off by counting the answers longer than it as cut off.
"""

from dataclasses import dataclass
from typing import Any

CAP_TOKENS = 32768


@dataclass(frozen=True)
class Cap:
    """The cap one session enforces. A long prompt gets less: the answer has to fit in the context left."""

    ctx: int
    tokens: int = CAP_TOKENS

    def for_prompt(self, prompt_tokens: int) -> int:
        return max(0, min(self.tokens, self.ctx - prompt_tokens))

    def as_raw(self) -> dict[str, Any]:
        return {"cap_tokens": self.tokens, "ctx": self.ctx}

    @classmethod
    def from_raw(cls, raw: dict[str, Any]) -> "Cap":
        """The cap a run recorded, so a resumed run goes on exactly as it started."""
        return cls(ctx=int(raw["ctx"]), tokens=int(raw["cap_tokens"]))

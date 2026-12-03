"""The benchmarks `lab eval` can run, by the keys their published results carry."""

from dataclasses import dataclass
from typing import Literal

Tier = Literal["quick", "deep"]


@dataclass(frozen=True)
class Benchmark:
    key: str
    name: str
    tier: Tier
    #: Tasks in the pinned subset: the unit the standard error is over.
    n: int
    metric: str
    #: Samples per task. More than one only where the metric is a mean over attempts.
    attempts: int = 1


BENCHMARKS: list[Benchmark] = [
    # LiveBench v1's 2024-11-25 release without coding (lab.evals.drivers.livebench), one attempt per question.
    # Quick is a fixed 10-per-category sample that fits in an hour; deep is the whole set, a day or more.
    Benchmark("livebench-lite", "LiveBench v1 lite (50 questions)", "quick", 50, "mean score"),
    Benchmark("livebench", "LiveBench v1 (2024-11-25)", "deep", 872, "mean score"),
]

BY_KEY = {b.key: b for b in BENCHMARKS}


def tier_benchmarks(tier: Tier) -> list[Benchmark]:
    return [b for b in BENCHMARKS if b.tier == tier]


def missing_from_tier(tier: str | None, scored: set[str]) -> list[str]:
    """The tier's benchmarks a run hasn't scored. The site scores a tier as one run, so it must have them all."""
    return [b.key for b in BENCHMARKS if b.tier == tier and b.key not in scored]


def resolve(keys: list[str] | None, tier: Tier) -> list[Benchmark]:
    """The benchmarks a session will run: the whole tier, or the named subset of it."""
    if not keys:
        return tier_benchmarks(tier)
    out = []
    for key in keys:
        if key not in BY_KEY:
            raise KeyError(f"unknown benchmark {key!r}; known: {', '.join(BY_KEY)}")
        b = BY_KEY[key]
        if b.tier != tier:
            raise KeyError(f"{key} is a {b.tier}-tier benchmark, not {tier}")
        out.append(b)
    return out

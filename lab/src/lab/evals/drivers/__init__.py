from functools import cache

from lab.evals.drivers.base import Driver


@cache
def get_driver(key: str) -> Driver:
    """One driver per benchmark per process: a driver may hold a grader process open between answers."""
    if key == "livebench":
        from lab.evals.drivers.livebench import LiveBench

        return LiveBench()
    raise NotImplementedError(f"benchmark {key!r} has no driver yet")

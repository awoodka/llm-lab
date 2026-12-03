from lab.evals.drivers.base import Driver


def get_driver(key: str) -> Driver:
    raise NotImplementedError(f"benchmark {key!r} has no driver yet")

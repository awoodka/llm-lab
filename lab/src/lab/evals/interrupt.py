"""SIGTERM, Ctrl-C and a closed terminal, all as one KeyboardInterrupt.

It is raised once, and never inside `deferred()`: a second signal, or one that lands while a server is being stopped,
must not leave half of it running on the GPU.
"""

import signal
from collections.abc import Iterator
from contextlib import contextmanager

_deferring = 0
_pending = False
_raised = False


def install() -> None:
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, _on_signal)


def _on_signal(signum, frame) -> None:
    global _pending
    _pending = True
    if not _deferring:
        _raise_once()


def _raise_once() -> None:
    global _raised
    if _pending and not _raised:
        _raised = True
        raise KeyboardInterrupt


@contextmanager
def deferred() -> Iterator[None]:
    global _deferring
    _deferring += 1
    try:
        yield
    finally:
        _deferring -= 1
        if not _deferring:
            _raise_once()

"""Thread-safe CPU priority gate favoring interactive turns over bulk work."""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager


class CpuPriorityGate:
    """Coordinates CPU-bound interactive and bulk work across threads.

    Interactive work (single-text embeds, reranking) registers itself while
    waiting for and running inference via :meth:`interactive`. Bulk work calls
    :meth:`wait_for_turn` before each small batch, blocking while any
    interactive work is active up to ``max_bulk_wait_seconds`` so bulk jobs
    always make forward progress.
    """

    def __init__(self, *, max_bulk_wait_seconds: float = 2.0) -> None:
        if max_bulk_wait_seconds < 0.0:
            raise ValueError("max_bulk_wait_seconds must be non-negative")
        self._max_bulk_wait_seconds = max_bulk_wait_seconds
        self._cond = threading.Condition()
        self._interactive_active = 0

    @property
    def interactive_count(self) -> int:
        with self._cond:
            return self._interactive_active

    @contextmanager
    def interactive(self) -> Iterator[None]:
        """Register interactive work while waiting for and running inference."""
        with self._cond:
            self._interactive_active += 1
        try:
            yield
        finally:
            with self._cond:
                self._interactive_active -= 1
                if self._interactive_active == 0:
                    self._cond.notify_all()

    def wait_for_turn(self) -> None:
        """Wait while interactive work is active, bounded by max_bulk_wait_seconds."""
        if self._max_bulk_wait_seconds == 0.0:
            return
        deadline = time.monotonic() + self._max_bulk_wait_seconds
        with self._cond:
            while self._interactive_active > 0:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    return
                self._cond.wait(timeout=remaining)

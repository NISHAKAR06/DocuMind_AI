"""Thread-safe FIFO request queue for serializing local LLM inference."""

from collections import deque
from dataclasses import dataclass
import logging
import threading
import time
from typing import Callable, Optional

logger = logging.getLogger(__name__)


class QueueFullError(Exception):
    """Raised when the pending LLM inference queue has reached capacity."""


@dataclass(frozen=True)
class QueueStatus:
    """Snapshot of current LLM inference queue state."""

    active: int
    pending: int
    max_queue_size: int
    total_processed: int


class LLMRequestQueue:
    """Fair FIFO queue ensuring local LLM calls execute one at a time."""

    def __init__(self, max_queue_size: int = 20) -> None:
        if max_queue_size < 1:
            raise ValueError("max_queue_size must be at least 1.")
        self.max_queue_size = max_queue_size
        self._cond = threading.Condition()
        self._waiting: deque[str] = deque()
        self._active_job: Optional[str] = None
        self._total_processed: int = 0

    def status(self) -> QueueStatus:
        """Return current queue metrics."""
        with self._cond:
            return QueueStatus(
                active=1 if self._active_job is not None else 0,
                pending=len(self._waiting),
                max_queue_size=self.max_queue_size,
                total_processed=self._total_processed,
            )

    def acquire_turn(
        self,
        job_id: str,
        on_position: Optional[Callable[[int, int], None]] = None,
    ) -> tuple[int, float]:
        """Wait in strict FIFO order until the local LLM worker slot is available.

        Returns (initial_position, wait_seconds). Position 0 means immediate execution;
        position >= 1 indicates how many requests were ahead in the queue.
        """
        enqueue_time = time.perf_counter()

        with self._cond:
            if len(self._waiting) >= self.max_queue_size:
                logger.warning(
                    "[QUEUE] Rejected job=%s: queue full (%d/%d pending)",
                    job_id,
                    len(self._waiting),
                    self.max_queue_size,
                )
                raise QueueFullError(
                    "Question queue is currently full. Please wait a moment and try again."
                )

            self._waiting.append(job_id)
            initial_position = len(self._waiting) - 1 + (1 if self._active_job else 0)
            last_reported_pos = initial_position

            if initial_position > 0:
                logger.info(
                    "[QUEUE] Enqueued job=%s | queue_pos=%d | active=%s | pending=%d",
                    job_id,
                    initial_position,
                    self._active_job,
                    len(self._waiting),
                )
            else:
                logger.info(
                    "[QUEUE] Enqueued job=%s | queue_pos=0 (immediate)",
                    job_id,
                )

            if on_position is not None:
                on_position(initial_position, len(self._waiting))

            while self._active_job is not None or self._waiting[0] != job_id:
                self._cond.wait(timeout=0.5)
                if job_id not in self._waiting:
                    raise RuntimeError(f"Queue job '{job_id}' was removed unexpectedly.")
                current_pos = self._waiting.index(job_id) + (1 if self._active_job else 0)
                if on_position is not None and current_pos != last_reported_pos:
                    last_reported_pos = current_pos
                    on_position(current_pos, len(self._waiting))

            self._waiting.popleft()
            self._active_job = job_id

        wait_seconds = time.perf_counter() - enqueue_time
        logger.info(
            "[QUEUE] Acquired LLM slot | job=%s | waited=%.2fs | remaining_pending=%d",
            job_id,
            wait_seconds,
            self.status().pending,
        )
        return initial_position, wait_seconds

    def release_turn(self, job_id: str) -> None:
        """Release the LLM worker slot and wake the next queued request."""
        with self._cond:
            if self._active_job == job_id:
                self._active_job = None
                self._total_processed += 1
                pending_count = len(self._waiting)
                self._cond.notify_all()
                logger.info(
                    "[QUEUE] Released LLM slot | job=%s | total_processed=%d | pending=%d",
                    job_id,
                    self._total_processed,
                    pending_count,
                )

    def cancel_waiting(self, job_id: str) -> None:
        """Remove a job from the waiting deque if it aborted before acquiring the slot."""
        with self._cond:
            try:
                self._waiting.remove(job_id)
                self._cond.notify_all()
            except ValueError:
                pass


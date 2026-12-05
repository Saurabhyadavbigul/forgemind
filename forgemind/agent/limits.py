"""Usage limits for the public demo (denial-of-wallet protection).

One shared LLM key with a daily token quota must survive a public link: the demo
answers at most `max_per_day` LLM-backed requests per UTC day. Cache hits, blocked
and rejected questions are free and are not counted. Per-session limits live in the
UI (a session is a Streamlit concept); this counter is process-wide and thread-safe.
"""
from __future__ import annotations

import threading
import time


class DailyLimiter:
    def __init__(self, max_per_day: int, clock=time.time):
        self.max_per_day = max_per_day
        self._clock = clock
        self._day = self._today()
        self._used = 0
        self._lock = threading.Lock()

    def _today(self) -> int:
        return int(self._clock() // 86400)

    def try_acquire(self) -> bool:
        """Count one request; False once today's budget is used up."""
        with self._lock:
            today = self._today()
            if today != self._day:
                self._day, self._used = today, 0
            if self._used >= self.max_per_day:
                return False
            self._used += 1
            return True

    @property
    def remaining(self) -> int:
        with self._lock:
            return self.max_per_day if self._today() != self._day else max(0, self.max_per_day - self._used)

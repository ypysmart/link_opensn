"""
Poisson Process Simulator

A homogeneous Poisson process with rate λ has exponentially distributed
inter-arrival times: T ~ Exp(λ), i.e. E[T] = 1/λ seconds.
"""

import random
import time
import threading
from typing import Callable, Optional


class PoissonProcess:
    """Simulates a homogeneous Poisson process and fires a callback on each event."""

    def __init__(self, rate: float = 0.2, callback: Optional[Callable] = None):
        """
        Args:
            rate:     Average event rate (events/second). λ > 0.
            callback: Callable invoked on each event; receives event time.
        """
        if rate <= 0:
            raise ValueError(f"Rate must be positive, got {rate}")
        self.rate = rate
        self.callback = callback
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def _simulate_loop(self):
        """Main simulation loop: sleep Exp(rate) between events."""
        while not self._stop_event.is_set():
            # Inter-arrival time ~ Exp(rate)
            interval = random.expovariate(self.rate)

            # Sleep in small chunks to remain responsive to stop()
            remaining = interval
            check = min(0.5, remaining)
            while remaining > 0 and not self._stop_event.is_set():
                sleep_now = min(check, remaining)
                time.sleep(sleep_now)
                remaining -= sleep_now

            if self._stop_event.is_set():
                break

            event_time = time.monotonic()
            if self.callback:
                try:
                    self.callback(event_time)
                except Exception:
                    pass

    def start(self):
        """Start the Poisson process in a background thread."""
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._simulate_loop, daemon=True)
        self._thread.start()

    def stop(self):
        """Stop the background simulation thread."""
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=5.0)

    def average_rate(self) -> float:
        """Return the event rate (events/second)."""
        return self.rate

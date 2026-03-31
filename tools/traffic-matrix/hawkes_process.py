"""
Hawkes Process (Self-Exciting Point Process) Simulator

The Hawkes process has intensity:
    λ*(t) = μ + Σ_{t_i < t} α * exp(-β*(t - t_i))

where:
    μ > 0  : baseline (background) intensity
    α > 0  : jump size per event (excitation magnitude)
    β > 0  : decay rate (must satisfy α < β for stability)

Stability condition: α/β < 1
Average stationary rate: μ / (1 - α/β)
"""

import math
import random
import time
import threading
from typing import Callable, List, Optional


class HawkesProcess:
    """Simulates a Hawkes point process and fires a callback on each event."""

    def __init__(
        self,
        mu: float = 0.1,
        alpha: float = 0.4,
        beta: float = 1.0,
        callback: Optional[Callable] = None,
    ):
        """
        Args:
            mu:       Baseline intensity (events/second).
            alpha:    Excitation magnitude per event.
            beta:     Decay rate (must satisfy alpha < beta for stationarity).
            callback: Callable invoked on each event occurrence; receives event time.
        """
        if alpha >= beta:
            raise ValueError(
                f"Stability condition violated: alpha ({alpha}) must be < beta ({beta})"
            )
        self.mu = mu
        self.alpha = alpha
        self.beta = beta
        self.callback = callback
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._history: List[float] = []

    def _intensity(self, t: float) -> float:
        """Compute conditional intensity λ*(t) given event history."""
        excitement = sum(
            self.alpha * math.exp(-self.beta * (t - ti))
            for ti in self._history
            if ti < t
        )
        return self.mu + excitement

    def _simulate_loop(self):
        """Main simulation loop using Ogata's thinning algorithm."""
        t = time.monotonic()
        self._history.clear()

        while not self._stop_event.is_set():
            # Upper bound on intensity over next interval
            lam_upper = self._intensity(t)

            # Draw candidate inter-arrival time
            u1 = random.random()
            if u1 == 0.0:
                u1 = 1e-12
            tau = -math.log(u1) / lam_upper  # Exp(lam_upper)

            candidate_t = t + tau

            # Check stop between waits
            wait_remaining = tau
            check_interval = min(0.5, wait_remaining)
            while wait_remaining > 0 and not self._stop_event.is_set():
                sleep_now = min(check_interval, wait_remaining)
                time.sleep(sleep_now)
                wait_remaining -= sleep_now

            if self._stop_event.is_set():
                break

            # Acceptance step: accept with probability λ*(s) / lam_upper
            lam_s = self._intensity(candidate_t)
            u2 = random.random()
            if u2 <= lam_s / lam_upper:
                # Event accepted
                self._history.append(candidate_t)
                # Trim history to last 200 events for efficiency
                if len(self._history) > 200:
                    self._history = self._history[-200:]
                t = candidate_t
                if self.callback:
                    try:
                        self.callback(candidate_t)
                    except Exception:
                        pass
            else:
                t = candidate_t

    def start(self):
        """Start the Hawkes process in a background thread."""
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._simulate_loop, daemon=True)
        self._thread.start()

    def stop(self):
        """Stop the background simulation thread."""
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=5.0)

    def average_rate(self) -> float:
        """Return the theoretical stationary average rate (events/second)."""
        return self.mu / (1.0 - self.alpha / self.beta)

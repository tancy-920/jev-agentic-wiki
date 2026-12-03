"""Shared product pacing, cancellable queue and explicit fail-closed recovery."""

from collections import deque
from contextlib import contextmanager
from math import ceil
from threading import RLock
from time import monotonic, sleep

from jev_rag.agent.contracts import ProviderError


class NativeRequestSchedule:
    """Local conservative policy, independent of unknown provider quota or verdicts."""

    def __init__(
        self, *, interval=30.0, window=60.0, starts_per_window=2, clock=monotonic, sleeper=sleep
    ):
        if not 0 <= interval <= 300 or not 0 < window <= 3600 or not 1 <= starts_per_window <= 100:
            raise ValueError("bounded local request schedule required")
        self.interval, self.window, self.limit = interval, window, starts_per_window
        self.clock, self.sleeper = clock, sleeper
        self.lock, self.state_lock, self.starts = RLock(), RLock(), deque()
        self.blocked, self.blocked_until = None, 0.0
        self.waiters, self.in_flight, self.task = {}, False, None

    @staticmethod
    def _check(cancel_event, closed_event):
        if cancel_event is not None and cancel_event.is_set():
            raise ProviderError("user_cancelled")
        if closed_event is not None and closed_event.is_set():
            raise ProviderError("product_session_closed")

    def _check_blocked(self):
        with self.state_lock:
            if self.blocked:
                raise ProviderError("product_gateway_stopped_" + self.blocked)

    @contextmanager
    def request(self, *, cancel_event=None, closed_event=None, task=None):
        self._check(cancel_event, closed_event)
        self._check_blocked()
        entered, ticket, acquired = self.clock(), object(), False
        with self.state_lock:
            self.waiters[ticket] = 0.0
        try:
            # Do not hold the metadata lock while waiting for an in-flight request.
            while not self.lock.acquire(timeout=0.1):
                self._check(cancel_event, closed_event)
                self._check_blocked()
            acquired = True
            self._check(cancel_event, closed_event)
            self._check_blocked()
            while self.starts:
                now = self.clock()
                while self.starts and now - self.starts[0] >= self.window:
                    self.starts.popleft()
                delay = max(0.0, self.starts[-1] + self.interval - now) if self.starts else 0.0
                if len(self.starts) >= self.limit:
                    delay = max(delay, self.starts[0] + self.window - now)
                if delay <= 0:
                    break
                with self.state_lock:
                    self.waiters[ticket] = now + delay
                self._check(cancel_event, closed_event)
                self.sleeper(min(delay, 0.1))
            self._check(cancel_event, closed_event)
            self._check_blocked()
            with self.state_lock:
                self.waiters.pop(ticket, None)
                self.in_flight, self.task = True, task
            self.starts.append(self.clock())
            try:
                yield {
                    "version": "native-shared-cancellable-stop-v2",
                    "local_queue_wait_ms": round((self.clock() - entered) * 1000, 3),
                    "max_in_flight": 1,
                    "minimum_start_interval_seconds": self.interval,
                    "starts_per_window": self.limit,
                    "window_seconds": self.window,
                    "provider_limit_known": False,
                    "automatic_retries": 0,
                }
            finally:
                with self.state_lock:
                    self.in_flight, self.task = False, None
        finally:
            with self.state_lock:
                self.waiters.pop(ticket, None)
            if acquired:
                self.lock.release()

    def observe(self, record):
        code = record.get("http_status")
        unavailable = code is None or (
            type(code) is int and (code in {401, 402, 403, 429} or code >= 500)
        )
        if record.get("status") == "failed" and unavailable:
            retry = (record.get("http_failure_details") or {}).get("retry_after_seconds")
            retry = min(retry, 3600) if type(retry) is int and retry >= 0 else 0
            with self.state_lock:
                self.blocked = "transport" if code is None else "http_" + str(code)
                self.blocked_until = self.clock() + retry

    def snapshot(self):
        # Health must never wait for the lock held during HTTP or queue sleeps.
        with self.state_lock:
            now = self.clock()
            waits = [deadline - now for deadline in self.waiters.values() if deadline > now]
            return dict(
                blocked=bool(self.blocked),
                stop_reason=self.blocked,
                retry_after_seconds=max(0, ceil(self.blocked_until - now)) if self.blocked else 0,
                queued_requests=len(self.waiters),
                in_flight=self.in_flight,
                task=self.task,
                queue_wait_seconds=max(0, ceil(min(waits))) if waits else None,
                minimum_start_interval_seconds=self.interval,
                starts_per_window=self.limit,
                window_seconds=self.window,
                provider_limit_known=False,
            )

    def resume(self, *, approved=False):
        if approved is not True:
            raise ProviderError("explicit_provider_resume_required")
        if not self.lock.acquire(blocking=False):
            raise ProviderError("provider_request_still_in_flight")
        try:
            with self.state_lock:
                if self.waiters or self.in_flight:
                    raise ProviderError("provider_request_still_in_flight")
                if self.blocked and self.clock() < self.blocked_until:
                    raise ProviderError("product_gateway_cooldown")
                previous = self.blocked
                self.blocked, self.blocked_until = None, 0.0
                # Preserve starts, the parent LiveGate and every charged request.
                return previous
        finally:
            self.lock.release()


def root_gate(gate):
    while getattr(gate, "parent", None) is not None:
        gate = gate.parent
    return gate


def shared_native_schedule(gate, *, interval=30.0, starts_per_window=2):
    gate = root_gate(gate)
    with gate._consume_lock:
        if not hasattr(gate, "_native_product_schedule"):
            gate._native_product_schedule = NativeRequestSchedule(
                interval=interval, starts_per_window=starts_per_window
            )
        schedule = gate._native_product_schedule
        if (schedule.interval, schedule.limit) != (interval, starts_per_window):
            raise ValueError("native request policy changed within an authorized session")
        return schedule


def gateway_state(gate):
    schedule = getattr(root_gate(gate), "_native_product_schedule", None)
    return schedule.snapshot() if schedule is not None else None

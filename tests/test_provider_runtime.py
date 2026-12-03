"""MOCK cancellation, queue/health, recovery and safe error attribution; no providers."""

import asyncio
import selectors
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from uuid import uuid4

import httpx
import pytest
from fastapi import HTTPException

from frontend.backend import ChatRequest, ChatService, create_app
from frontend.provider_schedule import NativeRequestSchedule
from frontend.view import failure_diagnostic, provider_state_message
from jev_rag.agent.contracts import ProviderError


class SocketFreeLoop(asyncio.SelectorEventLoop):
    """Pure ASGI test harness; never creates sockets or weakens network denial."""

    def __init__(self):
        class NoIOSelector(selectors.SelectSelector):
            def select(self, timeout=None):
                assert not self.get_map()
                return []

        super().__init__(selector=NoIOSelector())

    def _make_self_pipe(self):
        pass

    def _write_to_self(self):
        pass

    def _close_self_pipe(self):
        pass


class OfflineASGIClient:
    def __init__(self, app):
        self.app = app

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def post(self, path, **kwargs):
        async def call():
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=self.app), base_url="http://MOCK-asgi"
            ) as client:
                return await client.post(path, **kwargs)

        with asyncio.Runner(loop_factory=SocketFreeLoop) as runner:
            return runner.run(call())


class Clock:
    def __init__(self):
        self.now = 0.0

    def clock(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


def service(tmp_path):
    def runner(request, gate):
        gate.consume()
        return dict(
            status="answered",
            answer="MOCK checked",
            iterations=1,
            agent={"events": []},
            llm_calls=[],
            jev_calls=[],
        )

    return ChatService(
        tmp_path,
        token="MOCK-token-at-least-24-characters",
        max_calls=20,
        authorization={"id": "MOCK"},
        runner=runner,
        mode="MOCK",
    )


@pytest.mark.parametrize(
    "signal,error", [("cancel", "user_cancelled"), ("close", "product_session_closed")]
)
def test_mock_queue_already_cancelled_or_closed_never_waits_or_starts(signal, error):
    clock = Clock()
    schedule = NativeRequestSchedule(clock=clock.clock, sleeper=clock.sleep)
    with schedule.request():
        pass
    event = Event()
    event.set()
    with pytest.raises(ProviderError, match=error):
        with schedule.request(**{"cancel_event" if signal == "cancel" else "closed_event": event}):
            pytest.fail("cancelled request must never send")
    assert clock.now == 0 and list(schedule.starts) == [0.0]
    assert schedule.snapshot()["queued_requests"] == 0


def test_mock_cancel_during_rate_wait_leaves_request_budget_and_start_history_unchanged():
    clock = Clock()
    event = Event()

    def sleep(seconds):
        clock.sleep(seconds)
        event.set()

    schedule = NativeRequestSchedule(clock=clock.clock, sleeper=sleep)
    with schedule.request():
        pass
    with pytest.raises(ProviderError, match="user_cancelled"):
        with schedule.request(cancel_event=event):
            pytest.fail("must not start")
    assert clock.now <= 0.1 and list(schedule.starts) == [0.0]


def test_mock_cancel_while_another_request_holds_http_lock_returns_before_inflight_finishes():
    schedule = NativeRequestSchedule(interval=0)
    entered, release, cancelled, done = Event(), Event(), Event(), Event()

    def in_flight():
        with schedule.request():
            entered.set()
            assert release.wait(5)

    def queued():
        try:
            with schedule.request(cancel_event=cancelled):
                pytest.fail("must not send")
        except ProviderError as error:
            assert str(error) == "user_cancelled"
            done.set()

    with ThreadPoolExecutor(max_workers=2) as executor:
        one = executor.submit(in_flight)
        assert entered.wait(2)
        two = executor.submit(queued)
        cancelled.set()
        try:
            assert done.wait(1)
            assert not one.done()
            assert schedule.snapshot()["in_flight"]
        finally:
            release.set()
        one.result()
        two.result()


def test_mock_health_and_submit_reflect_stop_and_explicit_recovery_keeps_gate_credit(tmp_path):
    svc = service(tmp_path)
    clock = Clock()
    schedule = NativeRequestSchedule(clock=clock.clock, sleeper=clock.sleep)
    svc.gate._native_product_schedule = schedule
    try:
        svc.gate.consume()  # MOCK already charged work, never refundable.
        schedule.observe(
            dict(status="failed", http_status=429, http_failure_details={"retry_after_seconds": 23})
        )
        assert svc.health()["provider_state"]["blocked"]
        assert svc.health()["remaining_calls"] == 19
        request = ChatRequest(request_id=uuid4(), question="MOCK new topic")
        with pytest.raises(HTTPException, match="409"):
            svc.submit(request)
        assert not svc.jobs and svc.gate.remaining == 19
        with pytest.raises(HTTPException):
            svc.resume_provider(approved=False)
        with pytest.raises(HTTPException):
            svc.resume_provider(approved=True)
        clock.now = 23
        assert svc.resume_provider(approved=True)["remaining_calls"] == 19
        assert not svc.health()["provider_state"]["blocked"]
        assert svc.receipt["used_provider_calls"] == 1
        assert svc.receipt["provider_recoveries"][0]["added_calls"] == 0
        assert len(svc.receipt["provider_recoveries"]) == 1
        assert svc.resume_provider(approved=True)["provider_calls"] == 0
        assert len(svc.receipt["provider_recoveries"]) == 1
    finally:
        svc.close()


def test_mock_health_never_waits_on_inflight_http_lock(tmp_path):
    svc = service(tmp_path)
    schedule = NativeRequestSchedule(interval=0)
    svc.gate._native_product_schedule = schedule
    entered, release = Event(), Event()

    def in_flight():
        with schedule.request(task="generation"):
            entered.set()
            assert release.wait(5)

    try:
        with ThreadPoolExecutor(max_workers=2) as executor:
            first = executor.submit(in_flight)
            assert entered.wait(2)
            try:
                health = executor.submit(svc.health).result(timeout=1)
                assert health["provider_state"]["in_flight"]
                assert health["provider_state"]["task"] == "generation"
            finally:
                release.set()
            first.result()
    finally:
        svc.close()


def test_mock_provider_recovery_route_requires_local_auth_and_literal_approval(tmp_path):
    svc = service(tmp_path)
    svc.gate._native_product_schedule = NativeRequestSchedule()
    svc.gate._native_product_schedule.observe(dict(status="failed", http_status=503))
    try:
        with OfflineASGIClient(create_app(svc)) as client:
            assert client.post("/provider/resume", json={"approved": True}).status_code == 401
            headers = {"Authorization": "Bearer " + svc.token}
            assert (
                client.post(
                    "/provider/resume", headers=headers, json={"approved": "true"}
                ).status_code
                == 400
            )
            response = client.post("/provider/resume", headers=headers, json={"approved": True})
            assert response.status_code == 200 and response.json()["remaining_calls"] == 20
            assert svc.receipt["used_provider_calls"] == 0
    finally:
        svc.close()


@pytest.mark.parametrize(
    "code,reason",
    [
        (429, "provider_rate_limited"),
        (402, "provider_payment_required"),
        (401, "provider_authentication_failed"),
        (403, "provider_access_denied"),
        (503, "provider_unavailable"),
    ],
)
def test_mock_http_failure_is_not_misreported_as_planning_schema_error(code, reason):
    row = dict(status="planning_failure", llm_calls=[dict(status="failed", http_status=code)])
    diag = failure_diagnostic(row)
    assert diag["reason"] == reason and diag["http_status"] == code
    assert "规划未通过" not in diag["message"]
    assert "手动恢复" in diag["next_step"]


def test_mock_optional_chat429_cannot_replace_earlier_technical_verdict():
    diag = failure_diagnostic(
        dict(
            status="low_confidence",
            llm_calls=[dict(status="failed", http_status=429, dialogue_expression_rejected=True)],
        )
    )
    assert diag["reason"] == "low_confidence"
    assert diag["secondary_provider_failure"]["reason"] == "provider_rate_limited"


def test_mock_legacy_scalar_call_count_is_not_iterated_as_records():
    assert (
        failure_diagnostic(dict(status="planning_failure", llm_calls=3))["reason"]
        == "planning_failure"
    )


def test_mock_queue_status_copy_and_provider_state_are_bounded():
    assert "排队" in provider_state_message(dict(queued_requests=1, queue_wait_seconds=7))
    assert "生成" in provider_state_message(dict(in_flight=True, task="generation"))
    assert "限流" in provider_state_message(
        dict(blocked=True, stop_reason="http_429", retry_after_seconds=23)
    )
    assert "23" in provider_state_message(
        dict(blocked=True, stop_reason="http_429", retry_after_seconds=23)
    )


def test_mock_actual_provider_ui_disables_input_and_recovers_without_new_credit(monkeypatch):
    from unittest.mock import MagicMock

    from streamlit.testing.v1 import AppTest

    def idle_loop():
        loop = MagicMock(spec=asyncio.AbstractEventLoop)
        loop.is_closed.return_value = False
        loop.is_running.return_value = False
        return loop

    monkeypatch.setattr(asyncio, "new_event_loop", idle_loop)
    app = AppTest.from_string("""
import streamlit as st
from frontend.chat import provider_feedback
if 'blocked' not in st.session_state:
    st.session_state.blocked=True
    st.session_state.recovers=0
class MockClient:
    def resume_provider(self):
        st.session_state.recovers+=1
        st.session_state.blocked=False
        return {'state':'ready','remaining_calls':19,'provider_calls':0}
health={'busy':False,'provider_state':{'blocked':st.session_state.blocked,
        'stop_reason':'http_429','retry_after_seconds':0}}
blocked=provider_feedback(MockClient(),health)
st.chat_input('MOCK question',disabled=blocked)
st.metric('MOCK remaining',19)
""")
    app.run()
    assert not app.exception and app.chat_input[0].disabled
    assert "限流" in app.warning[0].value
    app.button[0].click().run()
    assert not app.exception and not app.chat_input[0].disabled
    assert app.session_state.recovers == 1
    assert app.metric[0].value == "19"


def test_mock_explicit_close_interrupts_queued_native_call_without_consumption():
    clock = Clock()
    closed = Event()

    def sleep(seconds):
        clock.sleep(seconds)
        closed.set()

    schedule = NativeRequestSchedule(clock=clock.clock, sleeper=sleep)
    with schedule.request():
        pass
    with pytest.raises(ProviderError, match="product_session_closed"):
        with schedule.request(closed_event=closed):
            pytest.fail("must not send")
    assert clock.now <= 0.1 and not schedule.snapshot()["in_flight"]


@pytest.mark.parametrize(
    "settings",
    [
        {"native_request_interval_seconds": -1},
        {"native_request_interval_seconds": 301},
        {"native_requests_per_minute": 0},
        {"native_requests_per_minute": 61},
        {"native_requests_per_minute": True},
    ],
)
def test_mock_native_pacing_configuration_rejects_unbounded_or_invalid_values(settings):
    from pydantic import ValidationError

    from jev_rag.config import LLMConfig

    with pytest.raises(ValidationError):
        LLMConfig(**settings)


def test_mock_gate_does_not_silently_change_pacing_policy_mid_session():
    from frontend.provider_schedule import shared_native_schedule
    from jev_rag.llm.adapter import LiveGate

    gate = LiveGate(entrypoint="benchmark-live", max_calls=4)
    policy = shared_native_schedule(gate, interval=10, starts_per_window=4)
    assert (policy.interval, policy.limit) == (10, 4)
    with pytest.raises(ValueError, match="policy changed"):
        shared_native_schedule(gate, interval=1, starts_per_window=40)
    assert gate.remaining == 4

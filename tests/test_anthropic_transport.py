"""MOCK native Messages transport and unchanged local acceptance contracts."""

import json

import httpx
import pytest

from frontend.answering import ProductBudgetAdapter
from frontend.backend import ApplicationLLMDecisions
from jev_rag.agent.contracts import DecisionRequest, ProviderError
from jev_rag.config import LLMConfig
from jev_rag.llm.adapter import CompatibleAdapter
from jev_rag.llm.policy import ModelPolicy
from jev_rag.llm.structured import StructuredOutputPolicy


def config():
    return LLMConfig(
        provider="riffle",
        base_url="https://gateway.invalid",
        model="claude-opus-5-5",
        strong_model="claude-opus-5-5",
        api_format="anthropic_messages",
        max_output_tokens=1024,
    )


def packet(text='{"ok":true}', reason="end_turn"):
    return dict(
        type="message",
        role="assistant",
        model="claude-opus-5-5",
        stop_reason=reason,
        content=[dict(type="text", text=text)],
        usage=dict(input_tokens=11, output_tokens=6),
    )


def adapter(payload=None, cls=ProductBudgetAdapter):
    requests = []

    def handler(req):
        requests.append((req, json.loads(req.content)))
        return httpx.Response(200, json=packet() if payload is None else payload)

    result = cls(
        config(),
        api_key="MOCK-credential",
        transport=httpx.MockTransport(handler),
        structured_policy=StructuredOutputPolicy(responses_format="json_object"),
    )
    return result, requests


def send(client):
    return client.complete(
        model=client.config.model,
        task="generation",
        tier="fast",
        instructions="MOCK system",
        prompt="MOCK input",
        policy_hash="MOCK",
        output_schema={
            "type": "object",
            "properties": {"ok": {"type": "boolean"}},
            "required": ["ok"],
            "additionalProperties": False,
        },
    )


def test_native_request_has_no_deepseek_or_tool_options():
    client, requests = adapter()
    assert json.loads(send(client)) == {"ok": True}
    req, body = requests[0]
    assert str(req.url) == "https://gateway.invalid/v1/messages"
    assert req.headers["anthropic-version"] == "2023-06-01"
    assert body["model"] == "claude-opus-5-5" and body["max_tokens"] == 1024
    assert "additionalProperties" in body["system"]
    assert (
        not {"tools", "tool_choice", "response_format", "thinking", "reasoning_effort"}
        & body.keys()
    )
    record = client.records[0]
    assert record["mode"] == "MOCK" and record["server_schema_enforced"] is False
    assert record["input_tokens"] == 11 and record["output_tokens"] == 6
    assert record["estimated_cost_usd"] is None and record["total_tokens"] is None
    assert "MOCK-credential" not in json.dumps(record)


def test_native_thinking_channels_are_discarded_not_logged_or_treated_as_answer():
    value = packet()
    value["content"].insert(0, {"type": "thinking", "thinking": "MOCK hidden reasoning never log"})
    client, _ = adapter(value)
    assert json.loads(send(client)) == {"ok": True}
    assert "MOCK hidden reasoning" not in json.dumps(client.records)
    assert client.records[0]["native_message_structure"]["block_types"] == ["thinking", "text"]


@pytest.mark.parametrize(
    "payload",
    [
        packet(reason="max_tokens"),
        packet("[]"),
        packet('{"ok":true,"ok":false}'),
        packet('```json\n{"ok":true}\n```'),
        {**packet(), "content": [{"type": "tool_use", "name": "shell", "input": {}}]},
        {**packet(), "content": [{"type": "thinking", "thinking": "MOCK"}]},
    ],
)
def test_native_incomplete_invalid_json_or_tools_fail_closed(payload):
    client, requests = adapter(payload)
    with pytest.raises(ProviderError):
        send(client)
    assert len(requests) == 1 and client.records[0]["status"] == "failed"


def test_native_requires_explicit_transport_policy_and_remains_gated():
    with pytest.raises(ValueError):
        CompatibleAdapter(
            config(), structured_policy=StructuredOutputPolicy(responses_format="strict_function")
        )
    client = CompatibleAdapter(
        config(), structured_policy=StructuredOutputPolicy(responses_format="json_object")
    )
    with pytest.raises(ProviderError, match="gate_and_credentials"):
        send(client)
    assert not client.records


def test_native_verifier_and_complex_generation_keep_configured_model():
    from jev_rag.llm.policy import QueryProfile

    client, _ = adapter()
    policy = ModelPolicy(client.config, QueryProfile(complex_multi_hop=True))
    assert (
        policy.model("generation") == "claude-opus-5-5"
        and policy.tier("generation").value == "fast"
    )
    decisions = ApplicationLLMDecisions(client, policy, strong_completion=True)
    request = DecisionRequest(
        task="citation", query="MOCK", candidates=["SUPPORTED", "NOT_SUPPORTED", "CONTRADICTED"]
    )
    assert decisions.request_model([request])[:2] == ("claude-opus-5-5", "fast")


def test_model_caption_uses_bound_session_model_not_hardcoded_deepseek():
    from frontend.chat import session_model_caption

    assert "claude-opus-5-5" in session_model_caption({"llm_model": "claude-opus-5-5"})
    assert "DeepSeek" not in session_model_caption({})


class MockTime:
    def __init__(self):
        self.now = 0.0

    def clock(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


def test_mock_native_schedule_shared_across_question_children_and_independent_adapters():
    from frontend.provider_schedule import NativeRequestSchedule, shared_native_schedule
    from jev_rag.llm.adapter import LiveGate

    parent = LiveGate(entrypoint="benchmark-live", max_calls=24)
    first = LiveGate(entrypoint="benchmark-live", max_calls=8, parent=parent)
    second = LiveGate(entrypoint="benchmark-live", max_calls=8, parent=parent)
    assert shared_native_schedule(first) is shared_native_schedule(second)
    time = MockTime()
    schedule = NativeRequestSchedule(clock=time.clock, sleeper=time.sleep)
    starts = []
    for _ in range(4):
        with schedule.request():
            starts.append(time.clock())
    assert starts == [0.0, 30.0, 60.0, 90.0]
    assert parent.remaining == 24  # Local queuing must not consume physical requests.


@pytest.mark.parametrize(
    "code,stop", [(429, True), (402, True), (503, True), (None, True), (200, False)]
)
def test_mock_native_schedule_stops_next_topic_after_provider_failure_without_retry(code, stop):
    from frontend.provider_schedule import NativeRequestSchedule

    time = MockTime()
    schedule = NativeRequestSchedule(clock=time.clock, sleeper=time.sleep)
    with schedule.request():
        schedule.observe({"status": "failed", "http_status": code})
    if stop:
        with pytest.raises(ProviderError, match="product_gateway_stopped"):
            with schedule.request():
                pytest.fail("must not send another topic or chat continuation")
    else:
        with schedule.request():
            pass


def test_mock_native_schedule_serializes_inflight_without_sharing_verdicts():
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from frontend.provider_schedule import NativeRequestSchedule

    schedule = NativeRequestSchedule(interval=0, starts_per_window=100)
    entered, release, second = Event(), Event(), Event()

    def source():
        with schedule.request():
            entered.set()
            assert release.wait(5)

    def whole():
        assert entered.wait(5)
        with schedule.request():
            second.set()

    with ThreadPoolExecutor(max_workers=2) as executor:
        one = executor.submit(source)
        assert entered.wait(5)
        two = executor.submit(whole)
        assert not second.is_set()
        release.set()
        one.result()
        two.result()
    assert second.is_set()


def test_mock_native_product_adapters_share_circuit_stop_without_extra_http():
    from frontend.provider_schedule import NativeRequestSchedule
    from jev_rag.llm.adapter import LiveGate

    sent = []

    def handler(req):
        sent.append(req)
        return httpx.Response(429, json={"error": "MOCK limited"}, headers={"Retry-After": "23"})

    parent = LiveGate(entrypoint="benchmark-live", max_calls=8)
    time = MockTime()
    parent._native_product_schedule = NativeRequestSchedule(clock=time.clock, sleeper=time.sleep)
    clients = [
        ProductBudgetAdapter(
            config(),
            api_key="MOCK",
            gate=parent,
            transport=httpx.MockTransport(handler),
            structured_policy=StructuredOutputPolicy(responses_format="json_object"),
        )
        for _ in range(2)
    ]
    with pytest.raises(ProviderError, match="provider_response_failure"):
        send(clients[0])
    with pytest.raises(ProviderError, match="product_gateway_stopped_http_429"):
        send(clients[1])
    assert len(sent) == 1 and len(clients[0].records) == 1 and not clients[1].records
    assert clients[0].records[0]["mode"] == "MOCK" and parent.remaining == 8


@pytest.mark.parametrize(
    "signal,expected", [("cancel", "user_cancelled"), ("close", "product_session_closed")]
)
def test_mock_native_adapter_propagates_cancel_or_close_before_queue_and_http(signal, expected):
    from threading import Event

    from frontend.backend import ApplicationGate
    from frontend.provider_schedule import NativeRequestSchedule
    from jev_rag.llm.adapter import LiveGate

    root = LiveGate(entrypoint="benchmark-live", max_calls=20)
    cancel, closed = Event(), Event()
    root._session_closed_event = closed
    child = ApplicationGate(
        entrypoint="benchmark-live", max_calls=8, parent=root, cancel_event=cancel
    )
    clock = MockTime()
    schedule = NativeRequestSchedule(clock=clock.clock, sleeper=clock.sleep)
    root._native_product_schedule = schedule
    with schedule.request():
        pass
    (cancel if signal == "cancel" else closed).set()
    sent = []
    client = ProductBudgetAdapter(
        config(),
        api_key="MOCK",
        gate=child,
        transport=httpx.MockTransport(
            lambda req: sent.append(req) or httpx.Response(200, json=packet())
        ),
        structured_policy=StructuredOutputPolicy(responses_format="json_object"),
    )
    with pytest.raises(ProviderError, match=expected):
        send(client)
    assert not sent and not client.records and clock.now == 0
    assert root.remaining == 20 and child.remaining == 8

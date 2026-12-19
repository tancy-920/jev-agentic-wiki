"""MOCK only. The test suite denies network access."""
import json
from types import SimpleNamespace

import httpx
import pytest

from frontend import session
from frontend.answering import ProductBudgetAdapter
from frontend.backend import ApplicationLLMDecisions
from frontend.model_settings import BINDING, KEY, configure, session_environment, validate_key, validate_profile
from jev_rag.agent.contracts import ProviderError
from jev_rag.config import Config
from jev_rag.llm.credentials import load_credentials
from jev_rag.llm.policy import ModelPolicy
from scripts.benchmark_live_app import grant_binding

TOKEN = "MOCK-private-value"
MODEL = "MOCK/custom-1"


@pytest.mark.parametrize("protocol,suffix", [
    ("responses", "/responses"),
    ("chat_completions", "/chat/completions"),
    ("anthropic_messages", "/messages"),
])
def test_mock_desktop_roundtrip(tmp_path, monkeypatch, protocol, suffix):
    launch = {}

    def spawn(command, **options):
        launch.update(options, command=command)
        return SimpleNamespace(pid=42)

    monkeypatch.setattr(session.subprocess, "Popen", spawn)
    fields = (protocol, "https://mock.invalid/v1/", MODEL, TOKEN)
    session.authorize_and_start(20, approved=True, workspace=tmp_path, user_model=fields)
    startup = json.loads((tmp_path / ".local/app-startup.json").read_bytes())
    assert startup["custom_model"]
    assert TOKEN not in repr(launch["command"])
    assert all(TOKEN.encode() not in f.read_bytes() for f in tmp_path.rglob("*") if f.is_file())
    grant = grant_binding(tmp_path, startup["authorization_id"], 20)
    for k in (KEY, BINDING):
        monkeypatch.setenv(k, launch["env"][k])
    env = session_environment(grant)
    config = configure(Config(), grant)
    assert KEY not in session.os.environ and TOKEN not in config.model_dump_json()
    with pytest.raises(ValueError):
        configure(Config(), grant, research=True)
    key = load_credentials(tmp_path, env, config.llm.provider)
    assert key.get_secret_value() == TOKEN
    policy = ModelPolicy(config.llm)
    assert policy.model("generation") == MODEL
    decisions = SimpleNamespace(policy=policy, strong_completion=True)
    assert ApplicationLLMDecisions.request_model(decisions, [SimpleNamespace(task="citation")])[0] == MODEL
    requests = []

    def reply(request):
        requests.append(request)
        assert str(request.url) == "https://mock.invalid/v1" + suffix
        assert TOKEN not in request.content.decode() and json.loads(request.content)["model"] == MODEL
        if protocol == "anthropic_messages":
            assert request.headers["x-api-key"] == TOKEN and "authorization" not in request.headers
            result = {"type": "message", "role": "assistant", "stop_reason": "end_turn",
                      "content": [{"type": "text", "text": "{}"}]}
        else:
            assert request.headers["authorization"] == "Bearer " + TOKEN
            result = ({"status": "completed", "output": [{"type": "message",
                       "content": [{"type": "output_text", "text": "{}"}]}]} if protocol == "responses"
                      else {"choices": [{"finish_reason": "stop", "message": {"content": "{}"}}]})
        return httpx.Response(200, json=result)

    adapter = ProductBudgetAdapter(config.llm, api_key=key.get_secret_value(),
                                   transport=httpx.MockTransport(reply), structured_policy=config.structured_output)
    adapter.complete(model=MODEL, task="reasoning", tier="fast", instructions="MOCK JSON",
                     prompt="MOCK", policy_hash="MOCK", output_schema={"type": "object"})
    assert len(requests) == 1 and TOKEN not in repr(adapter.records)


@pytest.mark.parametrize("base", ["http://mock.invalid", "https://one@mock.invalid", "https://mock.invalid?key=x",
    "https://mock.invalid#key", "https://127.0.0.1", "https://mock.invalid/v1/responses",
    "https://mock.invalid/%2f", "https://mock.invalid:0", "https://mock.invalid/../other",
    "https://mock.invalid:65536", "https://mock.invalid\\@other.invalid", "https://localhost"])
def test_mock_reject_destinations(base):
    with pytest.raises(ValueError):
        validate_profile("responses", base, MODEL)


def test_mock_no_default_key_or_replay(tmp_path, monkeypatch):
    (tmp_path / ".env.local").write_text("LLM_API_KEY=MOCK-old", encoding="utf8")
    with pytest.raises(ProviderError):
        load_credentials(tmp_path, {"LLM_API_KEY": "MOCK-old"}, "user-session")
    profile = validate_profile("responses", "https://mock.invalid/v1", MODEL)
    with pytest.raises(ValueError):
        validate_key(profile, MODEL)
    monkeypatch.setenv(KEY, TOKEN)
    monkeypatch.setenv(BINDING, "original")
    with pytest.raises(ValueError):
        session_environment({"user_model": profile, "authorization_sha256": "modified"})
    assert KEY not in session.os.environ
    with pytest.raises(ValueError):
        configure(Config(), {"user_model": profile, "carry_forward": {"added_calls": 1}})


@pytest.mark.parametrize("protocol", ["responses", "chat_completions", "anthropic_messages"])
@pytest.mark.parametrize("status", [307, 401])
def test_mock_never_forward_key_on_redirect_or_log_auth_error(protocol, status):
    profile = validate_profile(protocol, "https://mock.invalid/v1", MODEL)
    config = configure(Config(), {"user_model": profile})
    destinations = []

    def reply(request):
        destinations.append(request.url.host)
        return httpx.Response(status, headers={"Location": "https://other.invalid/v1"},
                              json={"error": {"message": TOKEN, "type": "authentication_error"}})

    adapter = ProductBudgetAdapter(config.llm, api_key=TOKEN, transport=httpx.MockTransport(reply),
                                   structured_policy=config.structured_output)
    with pytest.raises(ProviderError) as error:
        adapter.complete(model=MODEL, task="reasoning", tier="fast", instructions="MOCK JSON",
                         prompt="MOCK", policy_hash="MOCK", output_schema={"type": "object"})
    assert destinations == ["mock.invalid"]
    assert TOKEN not in repr(error.value) and TOKEN not in repr(adapter.records)

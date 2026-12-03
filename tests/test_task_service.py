"""MOCK task commands/ASGI, restart and cancellation. No provider/network allowed."""

import asyncio
import selectors
from contextlib import contextmanager
from threading import Event
from uuid import uuid4

import httpx
import pytest

from frontend.task_service import MockTaskService, SubmitTask, create_task_app
from jev_rag.agent.contracts import ProviderError
from jev_rag.task_agent.contracts import TaskLimits
from jev_rag.task_agent.repository import TaskRepository


class SocketFreeLoop(asyncio.SelectorEventLoop):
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


def request(app, method, path, **kwargs):
    async def call():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                      base_url="http://MOCK-asgi") as client:
            return await client.request(method, path, **kwargs)
    with asyncio.Runner(loop_factory=SocketFreeLoop) as runner:
        return runner.run(call())


@contextmanager
def service(tmp_path, *, factory=None, binding=lambda: "MOCK-binding"):
    @contextmanager
    def default_factory(task, repository):
        class Runtime:
            def run(self, *, source_binding):
                repository.start(task.task_id, task.owner_id, source_binding)
                repository.consume(task.task_id, task.owner_id, "iterations")
                repository.consume(task.task_id, task.owner_id, "model_calls")
                repository.record_call(task.task_id, task.owner_id,
                    {"mode": "MOCK", "status": "completed", "estimated_cost_usd": None})
                current = repository.read(task.task_id, task.owner_id)
                status = "completed"
                if "approval" in task.goal and current.model_calls == 1:
                    status = "waiting_approval"
                repository.finish(task.task_id, task.owner_id, status=status, answer="MOCK result")
        yield Runtime()

    svc = MockTaskService(repository=TaskRepository(tmp_path / "tasks.sqlite3"),
        runtime_factory=factory or default_factory, source_binding=binding,
        tokens={"MOCK-token-a": "MOCK-owner-a", "MOCK-token-b": "MOCK-owner-b"},
        limits=TaskLimits(model_calls=5))
    try:
        yield svc, create_task_app(svc, enabled=True)
    finally:
        svc.close()


def post_task(svc, app, goal="MOCK simple", *, session=None, req=None):
    body = dict(request_id=str(req or uuid4()), session_id=str(session or uuid4()), goal=goal)
    response = request(app, "POST", "/tasks", json=body,
                        headers={"Authorization": "Bearer MOCK-token-a"})
    assert response.status_code == 202, response.text
    task_id = response.json()["task_id"]
    svc.futures[task_id].result(timeout=5)
    return task_id, body


def test_routes_default_off_and_idempotent_creation_cannot_double_charge(tmp_path):
    assert request(create_task_app(), "POST", "/tasks", json={}).status_code == 404
    with service(tmp_path) as (svc, app):
        task_id, body = post_task(svc, app)
        replay = request(app, "POST", "/tasks", json=body,
                         headers={"Authorization": "Bearer MOCK-token-a"})
        assert replay.json()["task_id"] == task_id
        assert replay.json()["metrics"]["reserved_model_calls"] == 1
        conflict = request(app, "POST", "/tasks", json=body | {"goal": "MOCK changed"},
                            headers={"Authorization": "Bearer MOCK-token-a"})
        assert conflict.status_code == 409
        assert replay.json()["metrics"]["estimated_cost_usd"] is None
        assert replay.json()["metrics"]["input_tokens"] is None


def test_authenticated_owners_and_sessions_are_isolated(tmp_path):
    with service(tmp_path) as (svc, app):
        task_id, body = post_task(svc, app)
        url = f"/tasks/{task_id}?session_id={body['session_id']}"
        assert request(app, "GET", url).status_code == 401
        assert request(app, "GET", url,
            headers={"Authorization": "Bearer MOCK-token-b"}).status_code == 404
        assert request(app, "GET", f"/tasks/{task_id}?session_id={uuid4()}",
            headers={"Authorization": "Bearer MOCK-token-a"}).status_code == 404
        current = request(app, "GET", url, headers={"Authorization": "Bearer MOCK-token-a"})
        assert current.json()["status"] == "completed"
        assert request(app, "POST", "/tasks", json=body | {"model_calls": 100},
            headers={"Authorization": "Bearer MOCK-token-a"}).status_code == 422


def test_waiting_approval_survives_restart_and_requires_exact_hash(tmp_path):
    with service(tmp_path) as (svc, app):
        task_id, body = post_task(svc, app, "MOCK approval")
        current = svc.result(task_id, "MOCK-owner-a", body["session_id"])
        proposal = current["pending_approval"]
        assert proposal["decision"] == "pending"
    with service(tmp_path) as (svc, app):
        assert not svc.futures
        current = svc.result(task_id, "MOCK-owner-a", body["session_id"])
        assert current["status"] == "waiting_approval"
        base = dict(request_id=str(uuid4()), session_id=body["session_id"])
        assert request(app, "POST", f"/tasks/{task_id}/reply", json=base,
            headers={"Authorization": "Bearer MOCK-token-a"}).status_code == 409
        assert request(app, "POST", f"/tasks/{task_id}/approvals", json=base | {
            "proposal_hash": "0"*64, "approved": True},
            headers={"Authorization": "Bearer MOCK-token-a"}).status_code == 409
        decision = base | {"proposal_hash": proposal["hash"], "approved": True}
        response = request(app, "POST", f"/tasks/{task_id}/approvals", json=decision,
            headers={"Authorization": "Bearer MOCK-token-a"})
        assert response.status_code == 202
        svc.futures[task_id].result(timeout=5)
        current = svc.result(task_id, "MOCK-owner-a", body["session_id"])
        assert current["status"] == "completed" and current["metrics"]["reserved_model_calls"] == 2
        replay = request(app, "POST", f"/tasks/{task_id}/approvals", json=decision,
            headers={"Authorization": "Bearer MOCK-token-a"})
        assert replay.json()["metrics"]["reserved_model_calls"] == 2


def test_denial_never_runs_and_user_revision_preserves_total_call_cap(tmp_path):
    with service(tmp_path) as (svc, app):
        task_id, body = post_task(svc, app, "MOCK approval")
        proposal = svc.result(task_id, "MOCK-owner-a", body["session_id"])["pending_approval"]
        decision = dict(request_id=str(uuid4()), session_id=body["session_id"],
                        proposal_hash=proposal["hash"], approved=False)
        response = request(app, "POST", f"/tasks/{task_id}/approvals", json=decision,
            headers={"Authorization": "Bearer MOCK-token-a"})
        assert response.json()["status"] == "blocked"
        assert response.json()["metrics"]["reserved_model_calls"] == 1
        second, b = post_task(svc, app)
        reply = dict(request_id=str(uuid4()), session_id=b["session_id"], goal="MOCK new goal")
        response = request(app, "POST", f"/tasks/{second}/reply", json=reply,
            headers={"Authorization": "Bearer MOCK-token-a"})
        assert response.status_code == 202
        svc.futures[second].result(timeout=5)
        current = svc.result(second, "MOCK-owner-a", b["session_id"])
        assert current["revision"] == 2 and current["metrics"]["reserved_model_calls"] == 2


def test_single_worker_queue_and_cancel_do_not_wait_for_inflight_runtime(tmp_path):
    entered, release = Event(), Event()

    @contextmanager
    def blocking(task, repository):
        class Runtime:
            def run(self, *, source_binding):
                repository.start(task.task_id, task.owner_id, source_binding)
                repository.consume(task.task_id, task.owner_id, "model_calls")
                entered.set()
                assert release.wait(5)
                repository.record_call(task.task_id, task.owner_id, {"mode": "MOCK"})
                repository.finish(task.task_id, task.owner_id, status="completed", answer="MOCK late")
        yield Runtime()

    try:
        with service(tmp_path, factory=blocking) as (svc, app):
            session = uuid4()
            one = svc.submit("MOCK-owner-a", SubmitTask(request_id=uuid4(), session_id=session,
                                                      goal="MOCK blocking"))["task_id"]
            assert entered.wait(5)
            two = svc.submit("MOCK-owner-a", SubmitTask(request_id=uuid4(), session_id=session,
                                                      goal="MOCK queued"))["task_id"]
            assert svc.result(two, "MOCK-owner-a", str(session))["status"] == "queued"
            for task_id in [one, two]:
                response = request(app, "POST", f"/tasks/{task_id}/cancel",
                    json=dict(request_id=str(uuid4()), session_id=str(session)),
                    headers={"Authorization": "Bearer MOCK-token-a"})
                assert response.json()["status"] == "cancelled"
            release.set()
            svc.futures[two].result(timeout=5)
            assert svc.result(two, "MOCK-owner-a", str(session))["metrics"]["reserved_model_calls"] == 0
            assert svc.result(one, "MOCK-owner-a", str(session))["answer"] is None
    finally:
        release.set()


def test_repository_source_drift_and_budget_exhaustion_cannot_resume(tmp_path):
    repo = TaskRepository(tmp_path / "tasks.sqlite3")
    task, _ = repo.submit(owner_id="MOCK-owner", session_id="MOCK-session", request_id="MOCK-id",
        goal="MOCK", source_binding="MOCK-before", limits=TaskLimits(model_calls=1))
    repo.start(task.task_id, task.owner_id, task.source_binding)
    repo.consume(task.task_id, task.owner_id, "model_calls")
    repo.interrupt_running()
    with pytest.raises(ProviderError, match="binding_changed"):
        repo.continue_command(task.task_id, task.owner_id, task.session_id, "MOCK-resume",
                              source_binding="MOCK-after")
    with pytest.raises(ProviderError, match="model_calls_exhausted"):
        repo.continue_command(task.task_id, task.owner_id, task.session_id, "MOCK-resume",
                              source_binding="MOCK-before")


def test_second_worker_cannot_recover_or_execute_same_database(tmp_path):
    with service(tmp_path) as (svc, _):
        with pytest.raises(ValueError, match="worker_already_active"):
            MockTaskService(repository=TaskRepository(tmp_path / "tasks.sqlite3"),
                runtime_factory=svc.runtime_factory, source_binding=svc.source_binding,
                tokens=svc.tokens, limits=svc.limits)


def test_provider_outage_stops_queue_persists_and_only_explicit_recovery_clears(tmp_path):
    @contextmanager
    def failure(task, repository):
        class Runtime:
            def run(self, *, source_binding):
                repository.start(task.task_id, task.owner_id, source_binding)
                repository.consume(task.task_id, task.owner_id, "model_calls")
                repository.finish(task.task_id, task.owner_id, status="blocked",
                                   reason="provider_response_failure")
        yield Runtime()

    with service(tmp_path, factory=failure) as (svc, app):
        task_id, body = post_task(svc, app)
        assert svc.repository.control("provider_stop")["task_id"] == task_id
        with pytest.raises(ProviderError, match="task_provider_stopped"):
            svc.submit("MOCK-owner-a", SubmitTask(request_id=uuid4(), session_id=uuid4(), goal="MOCK"))
    with service(tmp_path) as (svc, app):
        assert svc.repository.control("provider_stop") and not svc.futures
        with pytest.raises(ProviderError, match="explicit_provider_resume_required"):
            svc.resume_provider()
        assert svc.resume_provider(approved=True)["real_provider_calls"] == 0
        before = svc.result(task_id, "MOCK-owner-a", body["session_id"])
        assert before["metrics"]["reserved_model_calls"] == 1 and not svc.futures
        response = request(app, "POST", f"/tasks/{task_id}/reply",
            json=dict(request_id=str(uuid4()), session_id=body["session_id"]),
            headers={"Authorization": "Bearer MOCK-token-a"})
        assert response.status_code == 202
        svc.futures[task_id].result(timeout=5)
        assert svc.result(task_id, "MOCK-owner-a", body["session_id"])["metrics"]["reserved_model_calls"] == 2


def test_real_deep_agents_service_changes_action_after_empty_observation(tmp_path):
    pytest.importorskip("deepagents")
    import json
    import sqlite3

    from langgraph.checkpoint.sqlite import SqliteSaver
    from pydantic import BaseModel, ConfigDict

    from frontend.task_agent_adapter import ReadOnlyTaskTool, controlled_tools, make_mock_model
    from jev_rag.config import LLMConfig
    from jev_rag.task_agent.contracts import ToolObservation
    from jev_rag.task_agent.runtime import ProbeRuntime

    class Args(BaseModel):
        model_config = ConfigDict(extra="forbid", strict=True)
        query: str

    seen = []

    @contextmanager
    def factory(task, repository):
        def handler(request):
            prompt = json.loads(json.loads(request.content)["messages"][0]["content"])
            observations = [json.loads(m["data"]["content"]) for m in prompt["messages"]
                            if m["type"] == "tool"]
            if not observations:
                choice = dict(kind="tool", tool=dict(name="search_wiki", arguments={"query": "MOCK first"}), answer=None)
            elif len(observations) == 1 and observations[-1]["status"] == "empty":
                choice = dict(kind="tool", tool=dict(name="search_wiki", arguments={"query": "MOCK alternative"}), answer=None)
            else:
                choice = dict(kind="final", tool=None, answer="MOCK bounded feedback completed")
            return httpx.Response(200, json={"type": "message", "role": "assistant",
                "stop_reason": "end_turn", "content": [{"type": "text", "text": json.dumps(choice)}]})

        def execute(query):
            seen.append(query)
            return ToolObservation(status="empty" if len(seen) == 1 else "ok",
                                   result={"mode": "MOCK"}, source_refs=["MOCK:source"])

        specs = [ReadOnlyTaskTool("search_wiki", "MOCK search", Args, execute, "retrievals")]
        cfg = LLMConfig(provider="riffle", model="MOCK-model", strong_model="MOCK-model",
            base_url="https://mock.invalid", api_format="anthropic_messages",
            fast_reasoning_effort=None, strong_reasoning_effort=None)
        model = make_mock_model(config=cfg, transport=httpx.MockTransport(handler),
                                ledger=repository, task=task, tools=specs)
        with sqlite3.connect(tmp_path / "checkpoints.sqlite3", check_same_thread=False) as db:
            yield ProbeRuntime(model=model, tools=controlled_tools(model), checkpointer=SqliteSaver(db))

    with service(tmp_path, factory=factory) as (svc, app):
        task_id, body = post_task(svc, app)
        current = svc.result(task_id, "MOCK-owner-a", body["session_id"])
        assert current["status"] == "completed"
        assert current["metrics"]["reserved_model_calls"] == 3 and current["metrics"]["retrievals"] == 2
        assert current["source_refs"] == ["MOCK:source"]
        assert seen == ["MOCK first", "MOCK alternative"]


def test_artifact_ids_are_owner_bound_cancel_safe_and_hash_checked(tmp_path):
    from jev_rag.task_agent.artifacts import ArtifactStore

    repo = TaskRepository(tmp_path / "tasks.sqlite3")
    artifacts = ArtifactStore(tmp_path / "artifacts", repo)
    task, _ = repo.submit(owner_id="MOCK-owner", session_id="MOCK-session", request_id="MOCK-create",
        goal="MOCK", source_binding="MOCK-binding", limits=TaskLimits(model_calls=3))
    repo.start(task.task_id, task.owner_id, task.source_binding)
    artifact = artifacts.put(task.task_id, task.owner_id, content=b"MOCK text",
                             media_type="text/plain", kind="text", source_refs=["MOCK:source"])
    identifier = artifact["artifact_id"]
    metadata, content = artifacts.read(identifier, task.task_id, task.owner_id, task.session_id)
    assert content == b"MOCK text" and "path" not in metadata and not metadata["stale"]
    with pytest.raises(KeyError):
        artifacts.read(identifier, task.task_id, "MOCK-other", task.session_id)
    with pytest.raises(KeyError):
        artifacts.read(identifier, task.task_id, task.owner_id, "MOCK-other-session")
    repo.finish(task.task_id, task.owner_id, status="completed", answer="MOCK")
    task, _ = repo.continue_command(task.task_id, task.owner_id, task.session_id, "MOCK-revision",
                                   goal="MOCK new", source_binding=task.source_binding)
    assert artifacts.list(task.task_id, task.owner_id, task.session_id)[0]["stale"]
    repo.cancel(task.task_id, task.owner_id)
    with pytest.raises(ProviderError, match="user_cancelled"):
        artifacts.put(task.task_id, task.owner_id, content=b"MOCK forbidden",
                      media_type="text/plain", kind="text")
    path = next((tmp_path / "artifacts").rglob("*.txt"))
    path.write_bytes(b"MOCK corrupt")
    with pytest.raises(ValueError, match="content_changed"):
        artifacts.read(identifier, task.task_id, task.owner_id, task.session_id)
    with pytest.raises(ValueError, match="artifact_path_invalid"):
        artifacts._path("../../outside")


def test_backend_task_mount_is_opt_in_and_artifact_download_is_authenticated(tmp_path):
    from frontend.backend import create_app
    from jev_rag.task_agent.artifacts import ArtifactStore

    assert request(create_app(), "POST", "/tasks", json={}).status_code == 404
    with service(tmp_path) as (svc, _):
        svc.artifacts = ArtifactStore(tmp_path / "artifacts", svc.repository)
        app = create_app(task_service=svc, enable_tasks=True)
        task, _ = svc.repository.submit(owner_id="MOCK-owner-a", session_id=str(uuid4()),
            request_id=str(uuid4()), goal="MOCK", source_binding="MOCK-binding", limits=svc.limits)
        svc.repository.start(task.task_id, task.owner_id, task.source_binding)
        artifact = svc.artifacts.put(task.task_id, task.owner_id, content=b"MOCK artifact",
                                     media_type="text/plain", kind="text")
        url = f"/tasks/{task.task_id}/artifacts/{artifact['artifact_id']}?session_id={task.session_id}"
        assert request(app, "GET", url).status_code == 401
        result = request(app, "GET", url, headers={"Authorization": "Bearer MOCK-token-a"})
        assert result.status_code == 200 and result.content == b"MOCK artifact"
        assert result.headers["x-content-type-options"] == "nosniff"


def test_restart_marks_old_queue_interrupted_without_running_until_explicit_reply(tmp_path):
    repo = TaskRepository(tmp_path / "tasks.sqlite3")
    task, _ = repo.submit(owner_id="MOCK-owner-a", session_id=str(uuid4()), request_id=str(uuid4()),
        goal="MOCK", source_binding="MOCK-binding", limits=TaskLimits(model_calls=2))
    with service(tmp_path) as (svc, app):
        assert not svc.futures
        current = svc.result(task.task_id, task.owner_id, task.session_id)
        assert current["status"] == "interrupted" and current["metrics"]["reserved_model_calls"] == 0
        response = request(app, "POST", f"/tasks/{task.task_id}/reply",
            json=dict(request_id=str(uuid4()), session_id=task.session_id),
            headers={"Authorization": "Bearer MOCK-token-a"})
        assert response.status_code == 202
        svc.futures[task.task_id].result(timeout=5)
        assert svc.result(task.task_id, task.owner_id, task.session_id)["status"] == "completed"


def test_changed_sources_invalidate_approval_without_altering_decision_or_spending(tmp_path):
    binding = ["MOCK-binding"]
    with service(tmp_path, binding=lambda: binding[0]) as (svc, app):
        task_id, body = post_task(svc, app, "MOCK approval")
        proposal = svc.result(task_id, "MOCK-owner-a", body["session_id"])["pending_approval"]
        binding[0] = "MOCK-drift"
        response = request(app, "POST", f"/tasks/{task_id}/approvals", json={
            "request_id": str(uuid4()), "session_id": body["session_id"],
            "proposal_hash": proposal["hash"], "approved": True},
            headers={"Authorization": "Bearer MOCK-token-a"})
        assert response.status_code == 409
        current = svc.result(task_id, "MOCK-owner-a", body["session_id"])
        assert current["pending_approval"]["decision"] == "pending"
        assert current["metrics"]["reserved_model_calls"] == 1 and not current["source_binding_current"]

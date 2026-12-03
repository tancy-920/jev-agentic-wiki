"""Opt-in P1 local MOCK task API. No live grant, service launch or /chat changes.

The host supplies credentials and a runtime factory; neither is model-selected.
One executor owns all tasks in this service. Restart only reads/reconciles state.
"""

import hmac
from concurrent.futures import ThreadPoolExecutor
from threading import RLock
from types import MappingProxyType
from uuid import UUID

import portalocker
from fastapi import FastAPI, Header, HTTPException, Response
from pydantic import BaseModel, ConfigDict, Field

from jev_rag.agent.contracts import ProviderError
from jev_rag.task_agent.contracts import TaskLimits
from jev_rag.task_agent.repository import TaskRepository


class SubmitTask(BaseModel):
    model_config = ConfigDict(extra="forbid")
    request_id: UUID
    session_id: UUID
    goal: str = Field(min_length=1, max_length=6000)


class TaskCommand(BaseModel):
    model_config = ConfigDict(extra="forbid")
    request_id: UUID
    session_id: UUID


class ContinueTask(TaskCommand):
    goal: str | None = Field(default=None, min_length=1, max_length=6000)


class DecideApproval(TaskCommand):
    proposal_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    approved: bool = Field(strict=True)


class ResumeProvider(BaseModel):
    model_config = ConfigDict(extra="forbid")
    approved: bool = Field(strict=True)


class MockTaskService:
    mode = "MOCK"

    def __init__(self, *, repository: TaskRepository, runtime_factory, source_binding,
                 tokens: dict[str, str], limits: TaskLimits, artifacts=None, diagram_goals=None):
        if not tokens or any(not key or not value for key, value in tokens.items()):
            raise ValueError("host-owned local credentials required")
        self.repository, self.runtime_factory = repository, runtime_factory
        self.source_binding, self.tokens, self.limits = source_binding, dict(tokens), limits
        self.artifacts = artifacts
        self.diagram_goals = MappingProxyType(dict(diagram_goals or {}))
        self.lease = portalocker.Lock(str(repository.path) + ".worker.lock", timeout=0,
                                      flags=portalocker.LOCK_EX | portalocker.LOCK_NB)
        try:
            self.lease.acquire()
        except portalocker.LockException:
            raise ValueError("task_worker_already_active") from None
        self.lock, self.closed = RLock(), False
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="jev-task-MOCK")
        self.active = None
        self.futures = {}
        # Includes previously queued work: a restart is never an intent to send.
        self.repository.interrupt_running(include_queued=True)
        for task in self.repository.all_records():
            self.repository.wait_proposal(task.task_id, task.owner_id)

    def owner(self, authorization):
        for token, owner_id in self.tokens.items():
            if hmac.compare_digest((authorization or "").encode(), ("Bearer " + token).encode()):
                return owner_id
        raise HTTPException(401, "local_task_authorization_required")

    def _ready(self):
        if self.closed:
            raise ProviderError("task_service_closed")
        if self.repository.control("provider_stop"):
            raise ProviderError("task_provider_stopped")

    def _schedule(self, task):
        self.futures[task.task_id] = self.executor.submit(self._execute, task)

    def _check_goal(self, goal):
        if self.diagram_goals and goal not in self.diagram_goals.values():
            raise ValueError("select_supported_diagram_goal")

    def submit(self, owner, request):
        with self.lock:
            self._ready()
            self._check_goal(request.goal)
            task, created = self.repository.submit(owner_id=owner,
                session_id=str(request.session_id), request_id=str(request.request_id),
                goal=request.goal, source_binding=self.source_binding(), limits=self.limits)
            if created:
                self._schedule(task)
        return self.result(task.task_id, owner, str(request.session_id))

    def _execute(self, task):
        with self.lock:
            if self.closed or self.repository.read(task.task_id, task.owner_id).status != "queued":
                return
            if self.repository.control("provider_stop"):
                self.repository.block_queued(task.task_id, task.owner_id, "task_provider_stopped")
                return
            self.active = task.task_id
        try:
            # Runtime factory owns finite resources (SQLite checkpoint connection).
            with self.runtime_factory(task, self.repository) as runtime:
                runtime.run(source_binding=self.source_binding())
            self.repository.wait_proposal(task.task_id, task.owner_id)
            current = self.repository.read(task.task_id, task.owner_id)
            if current.status == "blocked" and current.stop_reason == "provider_response_failure":
                self.repository.control("provider_stop", write=True, value={
                    "task_id": task.task_id, "owner_id": task.owner_id,
                    "source_binding": task.source_binding})
        except Exception as error:
            current = self.repository.read(task.task_id, task.owner_id)
            if current.status == "queued":
                self.repository.block_queued(task.task_id, task.owner_id,
                    "task_source_binding_changed" if isinstance(error, ProviderError)
                    and str(error) == "task_source_binding_changed" else "task_runtime_failure")
            current = self.repository.read(task.task_id, task.owner_id)
            if current.status == "running":
                self.repository.finish(task.task_id, task.owner_id, status="failed",
                                       reason="task_runtime_failure")
        finally:
            with self.lock:
                self.active = None

    def resume_provider(self, *, approved=False):
        with self.lock:
            if approved is not True:
                raise ProviderError("explicit_provider_resume_required")
            if self.closed or self.active or any(not f.done() for f in self.futures.values()):
                raise ProviderError("task_provider_not_idle")
            stopped = self.repository.control("provider_stop")
            if stopped:
                task = self.repository.read(stopped["task_id"], stopped["owner_id"])
                if task.source_binding != self.source_binding():
                    raise ProviderError("task_source_binding_changed")
                if task.model_calls >= task.limits.model_calls:
                    raise ProviderError("task_model_calls_exhausted")
                self.repository.control("provider_stop", value=None, write=True)
            return {"mode": "MOCK", "status": "ready", "real_provider_calls": 0}

    def cancel(self, task_id, owner, request):
        self.repository.cancel_command(task_id, owner, str(request.session_id), str(request.request_id))
        return self.result(task_id, owner, str(request.session_id))

    def continue_task(self, task_id, owner, request, *, approval=False):
        with self.lock:
            self._ready()
            if not approval and self.diagram_goals:
                # Check ownership before validating a revision and never re-run
                # a half-finished checkpoint as if it were a new request.
                self.repository.get(task_id, owner, str(request.session_id))
                self._check_goal(request.goal)
            task, schedule = self.repository.continue_command(
                task_id, owner, str(request.session_id), str(request.request_id),
                source_binding=self.source_binding(), goal=None if approval else request.goal,
                proposal_hash=request.proposal_hash if approval else None,
                approved=request.approved if approval else None)
            if schedule:
                self._schedule(task)
        return self.result(task_id, owner, str(request.session_id))

    def result(self, task_id, owner, session_id):
        task = self.repository.get(task_id, owner, session_id)
        if task.mode != "MOCK":
            raise ProviderError("live_tasks_require_benchmark_receipt")
        events = self.repository.events(task_id, owner)
        receipts = [e["data"] for e in events
                    if e["kind"] == "model_receipt"]
        source_refs = list(dict.fromkeys(ref for e in events if e["kind"] == "tool_observation"
                         and e["data"]["revision"] == task.revision
                         for ref in e["data"]["source_refs"]))
        try:
            current_binding = self.source_binding()
        except ProviderError as error:
            if str(error) != "task_source_binding_changed":
                raise
            current_binding = None
        artifacts = self.artifacts.list(task_id, owner, session_id) if self.artifacts else []
        if self.diagram_goals:
            completed = {e["data"].get("revision") for e in events if e["kind"] == "finished"
                         and e["data"]["status"] == "completed"}
            delivered = {ref for e in events if e["kind"] == "tool_observation"
                         and e["data"]["name"] == "build_diagram" and e["data"]["status"] == "ok"
                         and e["data"]["revision"] in completed for ref in e["data"]["artifact_refs"]}
            artifacts = [item for item in artifacts if item["artifact_id"] in delivered]
        for artifact in artifacts:
            artifact["stale"] = artifact["stale"] or artifact["source_binding"] != current_binding
        steps = [{"name": e["data"]["name"], "status": e["data"]["status"],
                  "error_code": e["data"]["error_code"]}
                 for e in events if e["kind"] == "tool_observation"
                 and e["data"]["revision"] == task.revision]
        render_started = any(e["kind"] == "render_started" and e["data"]["revision"] == task.revision
                             for e in events)

        def total(field):
            values = [r.get(field) for r in receipts]
            return sum(values) if values and all(type(v) is int for v in values) else None

        return {"task_id": task.task_id, "status": task.status, "revision": task.revision,
                "mode": "MOCK", "answer": task.answer, "goal": task.goal,
                "steps": steps, "rendering": task.status == "running" and render_started
                    and not any(step["name"] == "render_mechanism" for step in steps),
                "artifacts": artifacts, "source_binding": task.source_binding,
                "source_binding_current": current_binding == task.source_binding,
                "source_refs": source_refs,
                "pending_approval": task.pending_approval,
                "metrics": {"mode": "MOCK", "reserved_model_calls": task.model_calls,
                    "mock_transport_calls": len(receipts), "real_provider_calls": 0,
                    "iterations": task.iterations, "retrievals": task.retrievals,
                    "repairs": task.repairs, "remaining_model_calls": task.limits.model_calls-task.model_calls,
                    "input_tokens": total("input_tokens"), "output_tokens": total("output_tokens"),
                    "cached_input_tokens": total("cached_input_tokens"), "estimated_cost_usd": None},
                "error": {"code": task.stop_reason} if task.stop_reason else None}

    def close(self):
        with self.lock:
            self.closed = True
            for task in self.repository.all_records():
                if task.task_id in self.futures and task.status in {"queued", "running"}:
                    self.repository.cancel(task.task_id, task.owner_id)
        self.executor.shutdown(wait=True)
        self.lease.release()


def attach_task_routes(app, service=None, *, enabled=False):
    if enabled is not True:
        return
    if not isinstance(service, MockTaskService):
        raise ValueError("explicit offline task service required")

    def call(function, *args, **kwargs):
        try:
            return function(*args, **kwargs)
        except KeyError:
            raise HTTPException(404, "task_not_found") from None
        except (ValueError, ProviderError) as error:
            raise HTTPException(409, str(error)) from None

    @app.post("/tasks/provider/resume")
    async def resume_provider(request: ResumeProvider,
                              authorization: str | None = Header(default=None)):
        service.owner(authorization)
        return call(service.resume_provider, approved=request.approved)

    @app.get("/tasks/access")
    async def access(authorization: str | None = Header(default=None)):
        service.owner(authorization)
        return {"mode": service.mode}

    @app.post("/tasks", status_code=202)
    async def submit(request: SubmitTask, authorization: str | None = Header(default=None)):
        return call(service.submit, service.owner(authorization), request)

    @app.get("/tasks/{task_id}")
    async def result(task_id: UUID, session_id: UUID, authorization: str | None = Header(default=None)):
        return call(service.result, str(task_id), service.owner(authorization), str(session_id))

    @app.post("/tasks/{task_id}/cancel")
    async def cancel(task_id: UUID, request: TaskCommand,
               authorization: str | None = Header(default=None)):
        return call(service.cancel, str(task_id), service.owner(authorization), request)

    @app.post("/tasks/{task_id}/reply", status_code=202)
    async def reply(task_id: UUID, request: ContinueTask,
              authorization: str | None = Header(default=None)):
        return call(service.continue_task, str(task_id), service.owner(authorization), request)

    @app.get("/tasks/{task_id}/approvals")
    async def approvals(task_id: UUID, session_id: UUID,
                  authorization: str | None = Header(default=None)):
        return call(service.result, str(task_id), service.owner(authorization),
                    str(session_id))["pending_approval"]

    @app.get("/tasks/{task_id}/artifacts/{artifact_id}")
    async def artifact(task_id: UUID, artifact_id: UUID, session_id: UUID,
                        authorization: str | None = Header(default=None)):
        owner = service.owner(authorization)
        if service.artifacts is None:
            raise HTTPException(404, "artifact_not_found")
        if service.diagram_goals and not any(item["artifact_id"] == str(artifact_id) for item in
                call(service.result, str(task_id), owner, str(session_id))["artifacts"]):
            raise HTTPException(404, "artifact_not_found")
        metadata, content = call(service.artifacts.read, str(artifact_id), str(task_id),
                                  owner, str(session_id))
        return Response(content=content, media_type=metadata["media_type"], headers={
            "X-Content-Type-Options": "nosniff", "Content-Security-Policy": "default-src 'none'; sandbox",
            "Content-Disposition": f'attachment; filename="{artifact_id}"',
        })

    @app.post("/tasks/{task_id}/approvals", status_code=202)
    async def decide(task_id: UUID, request: DecideApproval,
               authorization: str | None = Header(default=None)):
        return call(service.continue_task, str(task_id), service.owner(authorization), request,
                    approval=True)


def create_task_app(service=None, *, enabled=False):
    app = FastAPI(title="Local Jev task agent", docs_url=None, redoc_url=None, openapi_url=None)
    attach_task_routes(app, service, enabled=enabled)
    return app

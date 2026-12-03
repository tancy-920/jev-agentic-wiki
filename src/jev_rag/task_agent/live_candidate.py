"""Validate finite live permits for the candidate benchmark and local public workbench."""

import hashlib
import json
from dataclasses import dataclass
from threading import Event
from time import monotonic
from uuid import UUID

from jev_rag.agent.contracts import ProviderError
from jev_rag.llm.adapter import LiveGate

from .execution_policy import require_live_enabled

SCOPE = "task-agent-p1-p2-first-acceptance"
MAX_CALLS = 17
WORKSPACE_RUN_TYPE = "LOCAL_PUBLIC_WORKSPACE_RUN"
WORKSPACE_REGISTRATION = "workspace-live-registration.json"
OPEN_FLOW_SCOPE = "task-agent-open-public-flow"
OPEN_FLOW_CALL_CAP = 14


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass(frozen=True)
class CandidatePermit:
    authorization_id: str
    authorization_sha256: str
    plan_sha256: str
    max_calls: int
    max_output_tokens: int
    project_root: str | None = None
    scope: str | None = None
    provider: str | None = None
    workspace_run: bool = False


def validate_candidate_grant(*, root, plan_path, authorization_id, expected_scope=SCOPE,
                             expected_max_calls=MAX_CALLS, expected_max_output_tokens=2048,
                             workspace_run=False):
    require_live_enabled(root)
    if type(expected_max_output_tokens) is not int or expected_max_output_tokens not in {2048, 4096}:
        raise ValueError("unsupported_trusted_candidate_output_bound")
    identifier = str(UUID(authorization_id))
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    destination = plan.get("destination")
    provider = destination.get("provider") if isinstance(destination, dict) else None
    require_live_enabled(root, provider=provider)
    grant_path = (plan_path.with_name(WORKSPACE_REGISTRATION) if workspace_run else
                  root / "results/private/live_authorizations" / (identifier+".json"))
    grant = json.loads(grant_path.read_text(encoding="utf-8"))
    digest = file_hash(plan_path)
    if workspace_run:
        payload = plan.get("payload", {})
        valid = (
            grant == {"type": WORKSPACE_RUN_TYPE, "bundle_id": plan_path.parent.name,
                      "authorization_id": identifier, "plan_sha256": digest}
            and plan.get("bundle_id") == plan_path.parent.name
            and plan.get("workspace_profile") == "workspace-public-diagram-v1"
            and expected_scope == "task-agent-open-public-comparison"
            and plan.get("representation", "table_or_matrix") == "table_or_matrix"
            and plan.get("saved_candidate") is None and plan.get("repetitions") == 1
            and plan.get("transport_retries") == 0 and payload.get("wiki_bodies") is False
            and payload.get("authored_answers") is False
            and destination == {"provider": "sub2api-domestic", "model": "deepseek-v4-flash",
                                "base_url": "https://sub2api.example.invalid", "api_format": "responses",
                                "structured_output": "json_object"}
        )
    else:
        valid = (
            grant.get("type") == "HUMAN_APPROVED_LIVE_AUTHORIZATION"
            and grant.get("human_attested") is True and grant.get("authorization_id") == identifier
            and grant.get("scopes") == [expected_scope] and isinstance(grant.get("approval_text"), str)
            and grant["approval_text"].strip() and grant.get("plan_binding_sha256") == digest
            and grant.get("max_calls") == expected_max_calls and type(grant.get("max_calls")) is int
            and grant.get("max_output_tokens") == expected_max_output_tokens and grant.get("transport_retries") == 0
        )
    if (not valid or plan.get("max_calls") != expected_max_calls or plan.get("max_output_tokens") != expected_max_output_tokens
            or plan.get("scope") != expected_scope):
        raise ValueError("public_diagram_preview_changed" if workspace_run else "exact_scoped_human_authorization_required")
    for name, bound_sha256 in plan["bindings"].items():
        path = (root / name).resolve()
        if not path.is_relative_to(root.resolve()) or file_hash(path) != bound_sha256:
            raise ValueError("candidate_plan_source_or_config_changed")
    # A started receipt also blocks rerun after interruption, even if used=0.
    for path in (root/"results/reports/live_study").glob("*.json"):
        receipt = json.loads(path.read_text(encoding="utf-8"))
        if receipt.get("authorization_id") == identifier:
            raise ValueError("candidate_authorization_already_started_no_replay")
    return CandidatePermit(identifier, file_hash(grant_path), digest, expected_max_calls,
                           expected_max_output_tokens, str(root.resolve()), expected_scope, provider, workspace_run)


class CandidateTaskGate(LiveGate):
    """The real adapter consumes this immediately before each physical attempt."""

    def __init__(self, *, permit, parent, ledger, task, source_check, cancel_event=None,
                 deadline=None):
        if not isinstance(permit, CandidatePermit) or not isinstance(parent, LiveGate):
            raise ValueError("candidate_benchmark_permit_and_parent_required")
        if task.mode != "LIVE":
            raise ValueError("live_task_mode_required")
        super().__init__(entrypoint="benchmark-live", max_calls=task.limits.model_calls, parent=parent)
        self.permit, self.ledger, self.task = permit, ledger, task
        self.source_check = source_check
        self.cancel_event = cancel_event or Event()
        self.deadline = deadline if deadline is not None else monotonic()+1200

    def consume(self):
        with self._consume_lock, self.parent._consume_lock:
            if self.permit.project_root is not None:
                require_live_enabled(self.permit.project_root, provider=self.permit.provider)
            if self.cancel_event.is_set():
                raise ProviderError("user_cancelled")
            if monotonic() >= self.deadline:
                raise ProviderError("candidate_wall_time_exhausted")
            self.source_check()
            self.ledger.check(self.task.task_id, self.task.owner_id)
            if self.remaining <= 0 or self.parent.remaining <= 0:
                raise ProviderError("live_call_budget_exhausted")
            self.ledger.consume(self.task.task_id, self.task.owner_id, "model_calls")
            self.parent.consume()
            self.remaining -= 1

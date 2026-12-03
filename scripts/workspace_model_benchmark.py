"""Freeze and run model-first workspace turns under an exact benchmark-live permit."""

import json
import os
from contextlib import contextmanager
from threading import Lock
from time import monotonic
from uuid import UUID, uuid4

from frontend.workspace_briefs import brief_binding, render_brief
from frontend.workspace_evidence import MAX_CHARS, MAX_EXCERPTS, WorkspaceEvidence
from frontend.workspace_planning import ANSWER_POLICY_SHA256, POLICY_SHA256, allowed_actions, grounded_answer, model_decision
from jev_rag.agent.contracts import ProviderError
from jev_rag.config import apply_chat_model_config, load_config
from jev_rag.evaluation.live_authorization import authorization_lock
from jev_rag.llm.adapter import CompatibleAdapter, LiveGate
from jev_rag.llm.credentials import load_credentials
from jev_rag.llm.structured import StructuredOutputPolicy
from jev_rag.task_agent.execution_policy import require_live_enabled
from jev_rag.task_agent.live_candidate import CandidatePermit, file_hash, validate_candidate_grant
from jev_rag.task_agent.repository import fingerprint
from scripts.benchmark_live_task_agent import write_json

SCOPE = "task-agent-workspace-model-routing"
DIRECTORY = ".local/agent_tasks/workspace-model"
DESTINATION = {"provider": "sub2api-domestic", "model": "deepseek-v4-flash",
               "base_url": "https://sub2api.example.invalid", "api_format": "responses",
               "structured_output": "json_object"}
BOUND_FILES = ("configs/transformer.yaml", "src/jev_rag/llm/adapter.py",
               "src/jev_rag/task_agent/live_candidate.py",
               "frontend/workspace_planning.py", "frontend/workspace_agent.py", "frontend/workspace_evidence.py",
               "frontend/workspace_briefs.py",
               "frontend/task_workspace.py", "scripts/workspace_model_benchmark.py",
               "scripts/workspace_model_product.py", "scripts/run_task_workspace.py")
ANSWER_CACHE_SECONDS = 300
ANSWER_CACHE_LIMIT = 32


def load_model_config(root):
    loaded = apply_chat_model_config(root, load_config(root / "configs/transformer.yaml"))
    model = loaded.llm.model_copy(update={"max_output_tokens": 2048, "timeout_seconds": 45,
                                          "fast_reasoning_effort": "low", "strong_reasoning_effort": "none"})
    if any(getattr(model, name, None) != DESTINATION[name] for name in
           ("provider", "model", "base_url", "api_format")) or model.strong_model != model.model:
        raise ValueError("workspace_model_destination_mismatch")
    return model


def build_plan(root, identifier, cases, *, graph_available, evidence=None):
    frozen = []
    briefs = getattr(evidence, "briefs", {})
    for module, prompt in cases:
        if (module not in {"wiki", "workbench"} or not isinstance(prompt, str)
                or prompt != prompt.strip() or not 1 <= len(prompt) <= 600):
            raise ValueError("invalid_workspace_model_case")
        frozen.append({"module": module, "prompt": prompt,
                       "actions": list(allowed_actions(module, graph_available=graph_available,
                                                       brief_available=bool(briefs)))})
    if not 1 <= len(frozen) <= 4 or len({(r["module"], r["prompt"]) for r in frozen}) != len(frozen):
        raise ValueError("workspace_model_requires_one_to_four_unique_cases")
    config = load_model_config(root)
    payload = {"cases": frozen, "conversation_history": False, "source_bodies": False}
    if evidence:
        payload["public_originals"] = {"catalog": evidence.binding, "max_excerpts": MAX_EXCERPTS,
                                       "max_chars_each": MAX_CHARS, "allowed_chunks": sorted(evidence.public),
                                       "topic_menu_sha256": fingerprint(evidence.topics),
                                       "answer_policy_sha256": ANSWER_POLICY_SHA256,
                                       "brief_catalog_sha256": brief_binding(briefs)}
    return {"scope": SCOPE, "bundle_id": str(UUID(identifier)), "destination": DESTINATION,
            "max_calls": len(frozen) * (3 if evidence else 1), "max_output_tokens": config.max_output_tokens,
            "request_timeout_seconds": config.timeout_seconds, "transport_retries": 0,
            "stop_on_failure": True, "policy_sha256": POLICY_SHA256,
            "model_config_sha256": fingerprint(config.model_dump(mode="json")),
            "payload": payload,
            "bindings": {name: file_hash(root / name) for name in BOUND_FILES}}


def prepare(root, cases, *, graph_available, grounded=False):
    identifier = str(uuid4())
    plan_path = root / DIRECTORY / identifier / "plan.json"
    plan = build_plan(root, identifier, cases, graph_available=graph_available,
                      evidence=WorkspaceEvidence(root) if grounded else None)
    write_json(plan_path, plan)
    return {"bundle_id": identifier, "plan_path": str(plan_path),
            "plan_sha256": file_hash(plan_path), "max_calls": plan["max_calls"]}


class WorkspaceModelSession:
    """At most one physical plan attempt per approved question and module."""

    def __init__(self, adapter, cases, *, check, record, evidence=None, record_sources=None, observe=None,
                 answer_cache=None, receipt_id=None, report_progress=lambda *_: None,
                 report_sources=lambda *_: None):
        self.adapter, self.mode = adapter, adapter.source
        self.approved = {(row["module"], row["prompt"]): tuple(row["actions"]) for row in cases}
        self.check, self.record = check, record
        self.evidence, self.record_sources = evidence, record_sources
        self.briefs = getattr(evidence, "briefs", {})
        self.observe = observe or (lambda *_: None)
        self.answer_cache = answer_cache
        self.receipt_id = receipt_id
        self.report_progress = report_progress
        self.report_sources = report_sources
        self.lock = Lock()
        self.completed = {}
        self.answered = {}
        self.failed = False

    def plan(self, *, module, prompt, actions):
        key = (module, prompt)
        with self.lock:
            if self.approved.get(key) != actions:
                raise ValueError("workspace_turn_outside_approved_plan")
            self.check()
            if self.failed:
                raise ProviderError("workspace_model_stopped_after_failure")
            if key in self.completed:
                return self.completed[key]
            try:
                decision = model_decision(self.adapter, module=module, prompt=prompt, actions=actions,
                                          topics=self.evidence.topics if self.evidence else None,
                                          briefs={topic: brief.scope for topic, brief in self.briefs.items()})
                self.record("planned")
            except (OSError, ProviderError, ValueError):
                self.failed = True
                self.record("failed")
                raise
            self.completed[key] = decision
            return decision

    def read_brief(self, *, module, prompt, decision):
        with self.lock:
            self.check()
            if (self.failed or self.completed.get((module, prompt)) != decision or decision.action != "brief"
                    or decision.topics[0] not in self.briefs):
                raise ValueError("workspace_brief_requires_validated_plan")
            self.report_progress("reuse")
            try:
                self.evidence.verify()
                topic = decision.topics[0]
                result = render_brief(self.briefs[topic], self.evidence)
                self.observe("local_brief", {"topic": topic, "catalog_sha256": brief_binding(self.briefs)})
                self.record("answered")
                return result
            except (OSError, ValueError):
                self.failed = True
                self.record("failed")
                raise

    def answer(self, *, module, prompt, decision):
        key = (module, prompt)
        with self.lock:
            if self.failed or self.completed.get(key) != decision or self.evidence is None:
                raise ValueError("workspace_answer_requires_validated_plan")
            self.check()
            if key in self.answered:
                return self.answered[key]
            actions = ["检索本机公开原文"]
            call_start = len(self.adapter.records)
            cache_key = None
            cached = None
            source_links = []
            try:
                self.report_progress("retrieve")
                self.evidence.verify()
                excerpts = self.evidence.select(prompt, decision)
                source_links = [{key: row[key] for key in ("id", "title", "url", "locator")} for row in excerpts]
                if excerpts:
                    if self.record_sources:
                        self.record_sources(excerpts)
                    self.report_sources(source_links)
                    if self.answer_cache is not None:
                        cache_key = fingerprint({"module": module, "prompt": prompt, "excerpts": excerpts,
                                                 "policy": ANSWER_POLICY_SHA256,
                                                 "config": self.adapter.config.model_dump(mode="json")})
                        cached = self.answer_cache.get(cache_key)
                        if cached and cached[0] <= monotonic():
                            del self.answer_cache[cache_key]
                            cached = None
                    if cached:
                        self.report_progress("reuse")
                        _, origin, claims, gap = cached
                        self.observe("reused_verified_answer", {"authorization_id": origin})
                        actions.append("复用同一问题已核验的回答")
                    else:
                        claims, gap = grounded_answer(self.adapter, prompt, excerpts, observe=self.observe)
                        actions.append("模型综合公开原文")
                        if any(row["task"] == "workspace_answer_review" for row in self.adapter.records[call_start:]):
                            actions.append("核验拟答与引用")
                else:
                    claims, gap = None, None
                if claims:
                    used = {source for claim in claims for source in claim.sources}
                    result = {"kind": "grounded_answer", "text": "以下是公开资料支持的部分。" if gap else "根据公开原文整理如下。",
                              "claims": [c.model_dump() for c in claims], "actions": actions,
                              "sources": [row for row in source_links if row["id"] in used]}
                else:
                    self.failed = True
                    result = {"kind": "message", "text": "本轮公开原文不足，或拟答未能通过核验。",
                              "actions": actions, "sources": source_links}
                self.record("answered" if claims else "failed")
                if claims and cache_key is not None and cached is None:
                    # The desktop serializes submissions. Keep only recent, verified public answers in memory.
                    while len(self.answer_cache) >= ANSWER_CACHE_LIMIT:
                        del self.answer_cache[next(iter(self.answer_cache))]
                    self.answer_cache[cache_key] = (monotonic() + ANSWER_CACHE_SECONDS, self.receipt_id, claims, gap)
            except (OSError, ProviderError, ValueError) as error:
                self.failed = True
                self.observe("answer_error", str(error)[:240])
                self.record("failed")
                if isinstance(error, ProviderError) and len(self.adapter.records) > call_start:
                    last = self.adapter.records[-1]
                    stage = {"workspace_synthesis": "综合回答", "workspace_answer_review": "核验拟答"}.get(last["task"])
                    reason = last.get("failure_category")
                    detail = {"transport_timeout": "模型服务响应超时", "output_limit": "模型达到输出上限"}.get(reason)
                    if stage and detail:
                        actions.append(f"{stage}时{detail}")
                        return {"kind": "message", "text": f"{stage}时{detail}，本轮已停止。你可以先查看找到的公开原文。",
                                "actions": actions, "sources": source_links,
                                "failure_stage": last["task"], "failure_reason": reason}
                raise
            self.answered[key] = result
            return result


def local_turn_permit(root, identifier, authorization_id, plan_path, plan, evidence):
    from scripts.workspace_model_product import RELEASE

    registration_path = plan_path.with_name("public-turn.json")
    release_path = root / RELEASE
    registration = json.loads(registration_path.read_bytes())
    digest = file_hash(plan_path)
    require_live_enabled(root, provider=DESTINATION["provider"])
    if (identifier != str(UUID(str(authorization_id))) or evidence is None or plan["max_calls"] != 3
            or registration != {"type": "LOCAL_PUBLIC_WORKSPACE_DIALOGUE_TURN", "bundle_id": identifier,
                                "plan_sha256": digest, "release_sha256": file_hash(release_path)}):
        raise ValueError("workspace_public_model_turn_not_registered")
    if (root / "results/reports/live_study" / f"workspace-model-{identifier}.json").exists():
        raise ValueError("workspace_model_turn_already_started")
    return CandidatePermit(identifier, file_hash(registration_path), digest, 3, plan["max_output_tokens"],
                           str(root.resolve()), SCOPE, DESTINATION["provider"], True)


@contextmanager
def open_live(root, identifier, authorization_id, *, graph_available, public_model=None,
              report_progress=lambda *_: None, report_sources=lambda *_: None):
    identifier = str(UUID(identifier))
    plan_path = root / DIRECTORY / identifier / "plan.json"
    plan = json.loads(plan_path.read_bytes())
    local_public = public_model is not None
    if local_public:
        evidence = public_model.evidence
        evidence.verify()
    else:
        evidence = WorkspaceEvidence(root) if "public_originals" in plan["payload"] else None
    approved_cases = plan["payload"]["cases"]
    cases = [(r["module"], r["prompt"]) for r in approved_cases]
    if plan != build_plan(root, identifier, cases, graph_available=graph_available, evidence=evidence):
        raise ValueError("workspace_model_plan_changed")
    with authorization_lock(root, authorization_id):
        if local_public:
            from scripts.workspace_model_product import RELEASE

            public_model.check_release()
            permit = local_turn_permit(root, identifier, authorization_id, plan_path, plan, evidence)
            release_digest = file_hash(root / RELEASE)
            grant_path = plan_path.with_name("public-turn.json")
        else:
            permit = validate_candidate_grant(root=root, plan_path=plan_path, authorization_id=authorization_id,
                                              expected_scope=SCOPE, expected_max_calls=plan["max_calls"])
            grant_path = root / "results/private/live_authorizations" / f"{permit.authorization_id}.json"
        config = load_model_config(root)
        key = load_credentials(root, os.environ, config.provider).get_secret_value()
        receipt_path = root / "results/reports/live_study" / f"workspace-model-{permit.authorization_id}.json"
        receipt = {"type": "WORKSPACE_MODEL_ROUTING", "mode": "LIVE", "scope": SCOPE,
                   "authorization_id": permit.authorization_id, "authorization_sha256": permit.authorization_sha256,
                   "plan_binding_sha256": permit.plan_sha256, "run_cap": permit.max_calls,
                   "used_provider_calls": 0, "transport_retries": 0, "status": "serving", "calls": [],
                   "estimated_cost_usd": None}
        if local_public:
            receipt["execution_origin"] = "authenticated_local_public_dialogue"
        write_json(receipt_path, receipt)

        def check():
            require_live_enabled(root, provider=config.provider)
            if (file_hash(plan_path) != permit.plan_sha256 or file_hash(grant_path) != permit.authorization_sha256
                    or (local_public and file_hash(root / RELEASE) != release_digest)
                    or any(file_hash(root / name) != digest for name, digest in plan["bindings"].items())
                    or fingerprint(load_model_config(root).model_dump(mode="json")) != plan["model_config_sha256"]):
                raise ValueError("workspace_model_plan_changed")

        def consume(remaining):
            check()
            receipt["used_provider_calls"] = permit.max_calls - remaining
            write_json(receipt_path, receipt)
            if local_public:
                # A public turn makes these calls only in order and stops at the first failure.
                report_progress(("intent", "synthesis", "review")[permit.max_calls - remaining - 1])

        gate = LiveGate(entrypoint="benchmark-live", max_calls=permit.max_calls, on_consume=consume)
        adapter = CompatibleAdapter(config, api_key=key, gate=gate,
                                    structured_policy=StructuredOutputPolicy(responses_format="json_object"))

        def record(status):
            receipt["status"] = status
            receipt["calls"] = adapter.records
            if status == "failed":
                receipt["closed_unused"] = permit.max_calls - receipt["used_provider_calls"]
            write_json(receipt_path, receipt)

        def record_sources(excerpts):
            receipt.setdefault("selected_public_excerpts", []).append([
                {"chunk_id": row["chunk_id"], "text_sha256": fingerprint(row["text"])} for row in excerpts
            ])
            write_json(receipt_path, receipt)

        def observe(stage, value):
            receipt.setdefault("answer_observations", []).append({"stage": stage, "value": value})
            write_json(receipt_path, receipt)

        session = WorkspaceModelSession(adapter, approved_cases, check=check, record=record,
                                        evidence=evidence, record_sources=record_sources, observe=observe,
                                        answer_cache=public_model.answer_cache if local_public else None,
                                        receipt_id=permit.authorization_id, report_progress=report_progress,
                                        report_sources=report_sources)
        try:
            with adapter.connection_scope():
                yield session
        finally:
            with session.lock:
                receipt["closed_unused"] = permit.max_calls - receipt["used_provider_calls"]
                record("failed" if session.failed else "closed")

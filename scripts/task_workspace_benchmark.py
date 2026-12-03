"""A single, host-selected diagram benchmark submitted from the loopback workspace."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event, Lock
from uuid import UUID

from jev_rag.knowledge import KnowledgeStore
from jev_rag.task_agent.live_candidate import (
    OPEN_FLOW_CALL_CAP,
    file_hash,
    validate_candidate_grant,
)
from jev_rag.task_agent.repository import fingerprint
from scripts.benchmark_live_task_loop import (
    CORPUS,
    DIRECTORY,
    FLOW_RESUME_NODE_TIMEOUT,
    GATEWAY_PROTOCOL,
    OPEN_WHOLE_CONTINUATION_TRANSPORT,
    WORKSPACE_CALLS,
    WORKSPACE_CASES,
    WORKSPACE_DIAGRAMS,
    WORKSPACE_PROFILE,
    flow_resume_paths,
    load_flow_resume,
    prepare,
    run,
    validate_plan,
    write_json,
)
from scripts.open_diagram_evidence import OPEN_CASE, open_workspace_diagram_inputs
from scripts.task_workspace_acceptance import DiagramRun, read_run


def prepare_workspace_trial(root, case_id="mask-matrix"):
    from scripts.prepare_sub2api_public_diagrams import prepare_public

    if case_id not in WORKSPACE_CASES:
        raise ValueError("unknown_public_workspace_case")
    prepared = (prepare(root=root, case_id=case_id, sub2api=True, repetitions=1, paired_profile=True)
                if case_id in WORKSPACE_DIAGRAMS else prepare_public(case_id, repetitions=1, paired_profile=True))
    path = root / DIRECTORY / prepared["bundle_id"] / "live-plan.json"
    plan = json.loads(path.read_bytes())
    plan.update(max_calls=WORKSPACE_CALLS, max_calls_per_task=WORKSPACE_CALLS, max_repairs=0,
                max_verification_format_repairs=0,
                stop=["Stop on the first failure or request cancellation. No content or transport retries."])
    return freeze_workspace_trial(root, path, plan)


def freeze_workspace_trial(root, path, plan):
    plan["workspace_profile"] = WORKSPACE_PROFILE
    for name in ("scripts/run_task_workspace.py", "scripts/task_workspace_acceptance.py",
                 "scripts/task_workspace_public_runs.py",
                 "frontend/task_workspace.py", "frontend/task-workspace.js", "frontend/task-workspace.html",
                 "frontend/workspace_agent.py", "frontend/workspace-agent.html", "frontend/workspace-agent.js",
                 "frontend/task-acceptance.html", "frontend/task-public-diagram.html", "frontend/task-public-run.html",
                 Path(__file__).resolve().relative_to(root).as_posix()):
        plan["bindings"][name] = file_hash(root / name)
    write_json(path, plan)
    return {"bundle_id": plan["bundle_id"], "source_ids": plan["payload"]["original_source_ids"],
            "question": plan["payload"]["public_question"], "plan_sha256": file_hash(path),
            "max_calls": plan["max_calls"], "model_provider_calls": 0}


def public_diagram_preview(root, question, *, kind="comparison"):
    inputs = open_workspace_diagram_inputs(root, KnowledgeStore(root / CORPUS), question, kind=kind)
    preview = {"question": inputs["cases"][0]["original_goal"], "sources": list(inputs["original_sources"].values()),
               "evidence_sha256": fingerprint(inputs)}
    if kind == "flow":
        preview.update(kind=kind, max_calls=OPEN_FLOW_CALL_CAP)
    return preview


def frozen_public_sources(bundle, plan):
    sources = json.loads((bundle / "packet.json").read_bytes())["model_inputs"]["original_sources"]
    return [sources[i] for i in plan["payload"]["original_source_ids"]]


def prepare_open_workspace_trial(root, question, evidence_sha256, *, expanded_whole_review=True,
                                 kind="comparison", reprepared_from=None):
    plan = prepare(root=root, case_id=OPEN_CASE, sub2api=True, repetitions=1, paired_profile=True,
                   open_goal=question, expected_open_inputs_sha256=evidence_sha256, open_kind=kind)
    if expanded_whole_review:
        plan["whole_review_transport"] = OPEN_WHOLE_CONTINUATION_TRANSPORT
    if reprepared_from is not None:
        plan["reprepared_from"] = reprepared_from
    return freeze_workspace_trial(root, root / DIRECTORY / plan["bundle_id"] / "live-plan.json", plan)


def prepare_flow_resume(root, parent_id, receipt_id):
    paths = flow_resume_paths(parent_id, receipt_id)
    parent = json.loads((root / paths[0]).read_bytes())
    question = parent["payload"]["public_question"]
    plan = prepare(root=root, case_id=OPEN_CASE, sub2api=True, repetitions=1, paired_profile=True,
                   open_goal=question, open_kind="flow")
    directory = root / DIRECTORY / plan["bundle_id"]
    plan["flow_resume"] = {"parent_id": str(UUID(parent_id)), "receipt_id": str(UUID(receipt_id))}
    plan["bindings"].update({path.as_posix(): file_hash(root / path) for path in paths})
    _, remaining = load_flow_resume(root, directory, plan)
    plan.update(max_calls=remaining, max_calls_per_task=remaining,
                whole_review_transport=parent["whole_review_transport"],
                node_generation_timeout_seconds=FLOW_RESUME_NODE_TIMEOUT)
    plan["node_generation_transport"] = plan["node_generation_transport"] | {
        "request_timeout_seconds": FLOW_RESUME_NODE_TIMEOUT}
    return freeze_workspace_trial(root, directory / "live-plan.json", plan)


class WorkspaceBenchmark:
    def __init__(self, root, bundle_id, *, authorization_id=None, workspace_run=False):
        self.root, self.bundle_id = root, str(UUID(bundle_id))
        bundle, self.plan_path, self.plan = validate_plan(root, self.bundle_id)
        self.open_comparison = self.plan.get("case_id") == OPEN_CASE
        saved = self.plan.get("saved_candidate")
        self.resuming = bool(saved and self.open_comparison and saved.get("workspace_review") is True
                             and (self.plan.get("whole_review_timeout_seconds") == 90
                                  or self.plan.get("source_review_timeout_seconds") == 90
                                  or saved.get("output_limit_receipt")))
        if (self.plan.get("workspace_profile") != WORKSPACE_PROFILE
                or self.plan["protocol_version"] != GATEWAY_PROTOCOL or self.plan["repetitions"] != 1
                or self.plan.get("kv_probe") or (saved and not self.resuming)
                or self.plan["max_repairs"] != 0 or self.plan["max_verification_format_repairs"] != 0
                or self.plan["transport_retries"] != 0 or self.plan["payload"].get("wiki_bodies") is not False
                or self.plan["payload"].get("authored_answers") is not False
                or not isinstance(self.plan["payload"].get("public_question"), str)
                or self.plan["destination"] != {"provider": "sub2api-domestic", "model": "deepseek-v4-flash",
                   "base_url": "https://sub2api.example.invalid", "api_format": "responses", "structured_output": "json_object"}):
            raise ValueError("frozen_public_workspace_plan_required")
        self.plan_hash = file_hash(self.plan_path)
        self.mock = authorization_id is None
        self.workspace_run = workspace_run
        self.run_id = self.bundle_id if self.mock else str(UUID(authorization_id))
        self.claim = bundle / f"workspace-{self.run_id}.started"
        self.receipt = (bundle / f"run-MOCK-{self.run_id}" / "receipt.json" if self.mock else
                        root / "results/reports/live_study" / f"task-loop-{self.run_id}.json")
        if not self.mock and not (self.claim.exists() or self.receipt.exists()):
            self._validate_grant()
        self.cancel = Event()
        self.lock = Lock()
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="jev-diagram-acceptance")
        self.future = None
        self.calls_started = 0
        self.closed = False

    def _validate_grant(self):
        validate_candidate_grant(root=self.root, plan_path=self.plan_path, authorization_id=self.run_id,
            expected_scope=self.plan["scope"], expected_max_calls=self.plan["max_calls"],
            expected_max_output_tokens=self.plan["max_output_tokens"], workspace_run=self.workspace_run)

    def preview(self, question):
        if not self.open_comparison or question.strip() != self.plan["payload"]["public_question"]:
            raise ValueError("public_diagram_preview_changed")
        bundle, path, _ = validate_plan(self.root, self.bundle_id)
        if file_hash(path) != self.plan_hash:
            raise ValueError("public_diagram_preview_changed")
        return {"question": question.strip(), "sources": frozen_public_sources(bundle, self.plan),
                "plan_sha256": self.plan_hash, "run_cap": self.plan["max_calls"], "mock": self.mock,
                "ready": not (self.claim.exists() or self.receipt.exists())}

    def start(self, *, reviewed_plan_sha256=None):
        with self.lock:
            if self.open_comparison and reviewed_plan_sha256 != self.plan_hash:
                raise ValueError("public_diagram_preview_changed")
            if self.closed or self.claim.exists() or self.receipt.exists():
                raise ValueError("workspace_benchmark_already_started")
            validate_plan(self.root, self.bundle_id)
            if file_hash(self.plan_path) != self.plan_hash:
                raise ValueError("workspace_benchmark_plan_changed")
            if not self.mock:
                self._validate_grant()
            try:
                with self.claim.open("x", encoding="utf-8"):
                    pass
            except FileExistsError:
                raise ValueError("workspace_benchmark_already_started") from None
            self.future = self.executor.submit(run, bundle_id=self.bundle_id, root=self.root,
                mock=self.mock, mock_id=self.run_id if self.mock else None,
                confirm_live=not self.mock, authorization_id=None if self.mock else self.run_id,
                cancel_event=self.cancel, on_progress=self._update_progress, workspace_run=self.workspace_run)

    def _update_progress(self, calls_started):
        self.calls_started = calls_started

    def stop(self):
        with self.lock:
            if self.future is not None and not self.future.done():
                self.cancel.set()

    def result(self):
        summary = {"mode": "MOCK" if self.mock else "LIVE", "goal": self.plan["payload"]["public_question"],
                   "artifacts": [], "run_cap": self.plan["max_calls"], "workspace_run": True,
                   "saved_candidate_reused": self.resuming}
        with self.lock:
            if self.future is not None and not self.future.done():
                status = "stopping" if self.cancel.is_set() else "running"
                return DiagramRun(summary | {"status": status, "calls_started": self.calls_started}, {})
            if not (self.claim.exists() or self.receipt.exists()):
                return DiagramRun(summary | {"status": "ready"}, {})
            if not self.receipt.exists() or "closed_unused" not in json.loads(self.receipt.read_bytes()):
                return DiagramRun(summary | {"status": "interrupted"}, {})
            checked, _ = read_run(self.root, self.bundle_id, self.run_id, mock=self.mock)
            return DiagramRun(summary | checked.summary, checked.files)

    def close(self):
        with self.lock:
            self.closed = True
            self.cancel.set()
        self.executor.shutdown(wait=True)

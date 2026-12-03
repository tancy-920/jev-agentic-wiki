"""Run public diagrams from the local workbench and read their receipts."""

import json
from threading import Lock
from uuid import UUID, uuid4

import portalocker

from jev_rag.task_agent.execution_policy import require_live_enabled
from jev_rag.task_agent.live_candidate import (
    OPEN_FLOW_SCOPE,
    WORKSPACE_REGISTRATION,
    WORKSPACE_RUN_TYPE,
    file_hash,
)
from scripts.benchmark_live_task_loop import (
    DIRECTORY,
    GATEWAY_PROTOCOL,
    OPEN_WHOLE_CONTINUATION_TRANSPORT,
    SAVED_REVIEW_SCOPE,
    WORKSPACE_PROFILE,
)
from scripts.open_diagram_evidence import OPEN_CASE, OPEN_SCOPE
from scripts.task_workspace_acceptance import (
    DiagramRun,
    read_run,
    reviewed_comparison,
    write_selection,
)
from scripts.task_workspace_benchmark import (
    WorkspaceBenchmark,
    frozen_public_sources,
    validate_plan,
)
from scripts.workspace_diagram_recovery import load_recoveries, recover_diagram


def _saved_plan(path):
    plan = json.loads(path.read_bytes())
    if not isinstance(plan, dict):
        return None
    payload = plan.get("payload", {})
    if not isinstance(payload, dict):
        return None
    goal = payload.get("public_question")
    if (str(UUID(path.parent.name)) != plan.get("bundle_id")
            or plan.get("case_id") != OPEN_CASE or plan.get("workspace_profile") != WORKSPACE_PROFILE
            or plan.get("protocol_version") != GATEWAY_PROTOCOL
            or plan.get("scope") not in (OPEN_SCOPE, OPEN_FLOW_SCOPE, SAVED_REVIEW_SCOPE)
            or payload.get("wiki_bodies") is not False or payload.get("authored_answers") is not False
            or not isinstance(goal, str) or not 1 <= len(goal.strip()) <= 600):
        return None
    return plan


def registration_path(root, bundle_id):
    return root / DIRECTORY / str(UUID(str(bundle_id))) / WORKSPACE_REGISTRATION


def enable_public_workspace_run(root, bundle_id, authorization_id):
    trial = WorkspaceBenchmark(root, str(UUID(str(bundle_id))), authorization_id=str(UUID(str(authorization_id))))
    try:
        if not trial.open_comparison or trial.result().summary["status"] != "ready":
            raise ValueError("fresh_authorized_public_workspace_plan_required")
        path = registration_path(root, trial.bundle_id)
        value = {"bundle_id": trial.bundle_id, "authorization_id": trial.run_id, "plan_sha256": trial.plan_hash}
        with portalocker.Lock(path.with_suffix(".lock"), timeout=0, flags=portalocker.LOCK_EX | portalocker.LOCK_NB):
            if path.exists():
                if json.loads(path.read_bytes()) != value:
                    raise ValueError("public_workspace_plan_already_linked")
            else:
                write_selection(path, value)
    finally:
        trial.close()


class PublicWorkspaceRuns:
    """Start fresh public comparisons and preserve existing host-linked runs."""

    def __init__(self, root, *, direct=False):
        self.root = root
        self.direct = direct
        self.lock = Lock()
        self.active = None
        self.closed = False

    def _registration(self, bundle_id):
        path = registration_path(self.root, bundle_id)
        try:
            record = json.loads(path.read_bytes())
        except FileNotFoundError:
            return None
        if (record["bundle_id"] != str(bundle_id)
                or str(UUID(record["authorization_id"])) != record["authorization_id"]
                or file_hash(path.with_name("live-plan.json")) != record["plan_sha256"]):
            raise ValueError("public_diagram_preview_changed")
        return record

    def _open(self, registration):
        trial = WorkspaceBenchmark(self.root, registration["bundle_id"], authorization_id=registration["authorization_id"],
                                   workspace_run=registration.get("type") == WORKSPACE_RUN_TYPE)
        if not trial.open_comparison or trial.plan_hash != registration["plan_sha256"]:
            trial.close()
            raise ValueError("public_diagram_preview_changed")
        return trial

    def _receipt(self, registration):
        return self.root / "results/reports/live_study" / f'task-loop-{registration["authorization_id"]}.json'

    def _draft(self, bundle_id, plan, *, include_preview=False):
        runnable = self.direct and plan["scope"] == OPEN_SCOPE
        awaiting = plan["scope"] == OPEN_FLOW_SCOPE
        summary = {"status": "ready" if runnable else "awaiting_acceptance" if awaiting else "unavailable",
                   "goal": plan["payload"]["public_question"], "artifacts": []}
        try:
            bundle, path, checked = validate_plan(self.root, bundle_id)
            if include_preview and (runnable or awaiting):
                summary.update(self._ready_details(checked), plan_sha256=file_hash(path),
                               run_cap=checked["max_calls"], sources=frozen_public_sources(bundle, checked))
        except (OSError, ValueError, KeyError, TypeError, AttributeError, StopIteration):
            summary["status"] = "plan_outdated"
        return DiagramRun(summary, {})

    @staticmethod
    def _ready_details(plan):
        return {"provider": plan["destination"]["model"],
                "max_output_tokens": plan["max_output_tokens"],
                "whole_output_tokens": plan.get("whole_review_transport", {}).get("max_output_tokens"),
                "source_review_timeout_seconds": plan.get("source_review_timeout_seconds"),
                "timeout_seconds": plan.get("whole_review_timeout_seconds", 60)}

    def list_saved(self):
        """Read public workbench plans without including packets, grants or other tasks."""
        entries = []
        root = self.root.resolve()
        recoveries = load_recoveries(self.root)
        for path in (self.root / DIRECTORY).glob("*/live-plan.json"):
            try:
                if not path.resolve().is_relative_to(root) or (plan := _saved_plan(path)) is None:
                    continue
                saved_at = int(path.stat().st_mtime)
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                continue
            bundle_id = plan["bundle_id"]
            try:
                with self.lock:
                    registered = self._registration(bundle_id)
                    if registered:
                        result = recover_diagram(self.root, bundle_id, registered, self._receipt(registered),
                                                 self._result(registered, include_preview=False), recoveries.get(bundle_id))
                    else:
                        result = self._draft(bundle_id, plan)
                status = result.summary["status"]
            except (OSError, ValueError, KeyError, TypeError, AttributeError, StopIteration):
                status = "unavailable"
            entries.append({"bundle_id": bundle_id, "goal": plan["payload"]["public_question"],
                "status": status, "saved_at": saved_at, "continuation": plan["scope"] == SAVED_REVIEW_SCOPE})
        by_id = {entry["bundle_id"]: entry for entry in entries}
        try:
            links = json.loads((self.root / ".local/agent_p5/workspace-record-links.json").read_bytes())
        except (OSError, ValueError):
            links = {}
        if isinstance(links, dict):
            for older, current in links.items():
                if (isinstance(current, str) and older in by_id and current in by_id
                        and older != current and current not in links
                        and by_id[older]["status"] not in {"delivered", "ready", "running", "stopping"}):
                    by_id[older]["current_bundle_id"] = current
        return sorted(entries, key=lambda entry: (entry["saved_at"], entry["bundle_id"]), reverse=True)

    def _result(self, registered, *, include_preview=True):
        bundle_id = registered["bundle_id"]
        if self.active is not None and self.active.bundle_id == bundle_id and self.active.run_id == registered["authorization_id"]:
            return self.active.result()
        receipt = self._receipt(registered)
        if receipt.exists() and "closed_unused" in json.loads(receipt.read_bytes()):
            checked, _ = read_run(self.root, bundle_id, registered["authorization_id"])
            return checked
        trial = self._open(registered)
        try:
            result = trial.result()
            if include_preview and result.summary["status"] == "ready":
                preview = trial.preview(trial.plan["payload"]["public_question"])
                result.summary.update(preview | self._ready_details(trial.plan))
            return result
        finally:
            trial.close()

    def _continuation(self, original, summary):
        parent = self.root / DIRECTORY / original["bundle_id"]
        original_plan = json.loads((parent / "live-plan.json").read_bytes())
        if original_plan.get("case_id") != OPEN_CASE or original_plan.get("workspace_profile") != WORKSPACE_PROFILE:
            return None
        receipt = self._receipt(original)
        receipt_ref = receipt.relative_to(self.root).as_posix()
        candidate = parent / f'run-{original["authorization_id"]}' / "trial1-diagram_attempt1-candidate.json"
        if not candidate.is_file():
            return None
        candidate_ref = candidate.relative_to(self.root).as_posix()
        expected = {receipt_ref: file_hash(receipt), candidate_ref: file_hash(candidate),
                    (parent / 'live-plan.json').relative_to(self.root).as_posix(): original["plan_sha256"]}
        limited = summary["failure_category"] == "output_limit"
        failure_binding = "output_limit_receipt" if limited else "timeout_receipt"
        choices = []
        for link in (self.root / DIRECTORY).glob("*/workspace-live-registration.json"):
            bundle_id = link.parent.name
            if bundle_id == original["bundle_id"]:
                continue
            try:
                registered = self._registration(bundle_id)
                if registered is None:
                    continue
                plan = json.loads(link.with_name("live-plan.json").read_bytes())
                saved = plan.get("saved_candidate") or {}
                if limited:
                    expected_transport = plan.get("whole_review_transport") == OPEN_WHOLE_CONTINUATION_TRANSPORT
                else:
                    expected_transport = ((plan.get("whole_review_timeout_seconds") == 90
                                           or plan.get("source_review_timeout_seconds") == 90)
                                          and plan.get("whole_review_transport") == original_plan.get("whole_review_transport"))
                if (plan.get("scope") != SAVED_REVIEW_SCOPE or plan.get("case_id") != OPEN_CASE
                        or plan.get("workspace_profile") != WORKSPACE_PROFILE or not expected_transport
                        or plan.get("payload") != original_plan["payload"] or plan.get("destination") != original_plan["destination"]
                        or saved.get("workspace_review") is not True or saved.get("receipt") != receipt_ref
                        or saved.get(failure_binding) != receipt_ref or saved.get("path") != candidate_ref
                        or saved.get("prior_calls") != summary["real_provider_calls"]
                        or any(plan["bindings"].get(path) != digest for path, digest in expected.items())):
                    continue
                result = self._result(registered)
                choices.append({"bundle_id": bundle_id, "status": result.summary["status"]})
            except (OSError, ValueError, KeyError, TypeError, AttributeError, StopIteration):
                continue
        for statuses in (("delivered",), ("running", "stopping"), ("ready",), ("failed", "interrupted")):
            matches = [item for item in choices if item["status"] in statuses]
            if matches:
                return matches[0] if len(matches) == 1 else None
        return None

    def _detail(self, bundle_id):
        registered = self._registration(bundle_id)
        if registered is None:
            path = registration_path(self.root, bundle_id).with_name("live-plan.json")
            if path.is_file() and (plan := _saved_plan(path)) is not None:
                return self._draft(str(bundle_id), plan, include_preview=True)
            return DiagramRun({"status": "unavailable", "artifacts": []}, {})
        result = recover_diagram(self.root, str(bundle_id), registered, self._receipt(registered),
                                 self._result(registered), load_recoveries(self.root).get(str(bundle_id)))
        if (result.summary["status"] == "failed"
                and result.summary.get("failure_category") in {"transport_timeout", "output_limit"}
                and not result.summary.get("saved_candidate_reused")):
            link = self._continuation(registered, result.summary)
            if link:
                return DiagramRun(result.summary | {"continuation": link}, result.files)
        goal = result.summary.get("goal")
        if (result.summary["status"] == "failed" and isinstance(goal, str)
                and (related := reviewed_comparison(self.root, goal))):
            return DiagramRun(result.summary | {"related_diagram": related}, result.files)
        return result

    def _history_plan(self, path):
        try:
            if path.resolve().is_relative_to(self.root.resolve()):
                return _saved_plan(path)
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            pass
        return None

    @staticmethod
    def _can_reprepare(summary):
        return summary["status"] == "plan_outdated" or (
            summary["status"] == "failed" and summary.get("failure_category") == "diagram_goal_evidence_insufficient")

    def reprepare_source(self, bundle_id):
        """Snapshot an eligible saved plan without reopening it."""
        with self.lock:
            path = registration_path(self.root, bundle_id).with_name("live-plan.json")
            try:
                if self._history_plan(path) is not None:
                    digest = file_hash(path)
                    if self._can_reprepare(self._detail(bundle_id).summary) and file_hash(path) == digest:
                        return {"bundle_id": str(bundle_id), "plan_sha256": digest}
            except (OSError, ValueError, KeyError, TypeError, StopIteration):
                pass
            raise ValueError("public_diagram_reprepare_source_unavailable")

    def _reprepared_tasks(self, bundle_id, *, show_children):
        path = registration_path(self.root, bundle_id).with_name("live-plan.json")
        plan = self._history_plan(path)
        if plan is None:
            return {}
        links = {}
        parent = plan.get("reprepared_from")
        if isinstance(parent, dict) and parent.get("bundle_id") != str(bundle_id):
            try:
                parent_path = registration_path(self.root, parent["bundle_id"]).with_name("live-plan.json")
                original = self._history_plan(parent_path)
                if original is not None and file_hash(parent_path) == parent["plan_sha256"]:
                    links["reprepared_from"] = {"bundle_id": original["bundle_id"],
                                                "goal": original["payload"]["public_question"]}
            except (OSError, ValueError, KeyError, TypeError):
                pass
        if show_children:
            try:
                binding = {"bundle_id": str(bundle_id), "plan_sha256": file_hash(path)}
            except OSError:
                return links
            children = []
            for child_path in (self.root / DIRECTORY).glob("*/live-plan.json"):
                if child_path == path:
                    continue
                child = self._history_plan(child_path)
                if child is not None and child.get("reprepared_from") == binding:
                    try:
                        children.append((child_path.stat().st_mtime_ns, child["bundle_id"],
                                         child["payload"]["public_question"]))
                    except OSError:
                        continue
            if children:
                links["reprepared_tasks"] = [{"bundle_id": child_id, "goal": goal}
                                             for _, child_id, goal in sorted(children, reverse=True)]
        return links

    def result(self, bundle_id):
        with self.lock:
            result = self._detail(bundle_id)
            active = result.summary["status"] in {"running", "stopping"}
            links = self._reprepared_tasks(bundle_id, show_children=not active)
            return DiagramRun(result.summary | links, result.files)

    def start(self, bundle_id, plan_sha256):
        with self.lock:
            if self.closed:
                raise ValueError("public_workspace_run_unavailable")
            if self.active is not None:
                if self.active.future is not None and not self.active.future.done():
                    raise ValueError("public_workspace_run_in_progress")
                self.active.close()
                self.active = None
            registered = self._registration(bundle_id)
            if registered is None:
                registered = self._register_direct_run(bundle_id, plan_sha256)
            if plan_sha256 != registered["plan_sha256"]:
                raise ValueError("public_diagram_preview_changed")
            trial = self._open(registered)
            try:
                trial.start(reviewed_plan_sha256=plan_sha256)
            except BaseException:
                trial.close()
                raise
            self.active = trial

    def _register_direct_run(self, bundle_id, plan_sha256):
        if not self.direct:
            raise ValueError("public_workspace_authorization_required")
        path = registration_path(self.root, bundle_id)
        plan = _saved_plan(path.with_name("live-plan.json"))
        if plan is None:
            raise ValueError("public_workspace_run_unavailable")
        if plan["scope"] != OPEN_SCOPE:
            raise ValueError("public_workspace_authorization_required")
        _, plan_path, checked = validate_plan(self.root, str(bundle_id))
        require_live_enabled(self.root, provider=checked["destination"]["provider"])
        if file_hash(plan_path) != plan_sha256:
            raise ValueError("public_diagram_preview_changed")
        with portalocker.Lock(path.with_suffix(".lock"), timeout=0, flags=portalocker.LOCK_EX | portalocker.LOCK_NB):
            if (existing := self._registration(bundle_id)) is not None:
                return existing
            record = {"type": WORKSPACE_RUN_TYPE, "bundle_id": str(bundle_id),
                      "authorization_id": str(uuid4()), "plan_sha256": plan_sha256}
            write_selection(path, record)
            return record

    def stop(self, bundle_id):
        with self.lock:
            if self.active is not None and self.active.bundle_id == str(bundle_id):
                self.active.stop()

    def close(self):
        with self.lock:
            self.closed = True
            if self.active is not None:
                self.active.close()

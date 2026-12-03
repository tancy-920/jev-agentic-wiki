"""Read an explicitly selected public diagram benchmark without starting a model."""

import hashlib
import json
import re
from dataclasses import dataclass
from uuid import UUID, uuid4

from frontend.task_diagram_workflow import EVIDENCE_COVERAGE_TARGET, parse_goal_evidence
from frontend.workspace_comparisons import reviewed_comparison_case
from jev_rag.task_agent.live_candidate import OPEN_FLOW_SCOPE
from jev_rag.task_agent.mechanisms import MechanismSpec, SemanticPrediction
from scripts.benchmark_live_task_loop import ACCEPTED_COVERAGE_POLICY_HASHES, DIRECTORY, GATEWAY_PROTOCOL
from scripts.open_diagram_evidence import OPEN_SCOPE

SELECTION = ".local/agent_p5/workspace-acceptance.json"
HISTORY = ".local/agent_p5/workspace-acceptance-history"
DIAGRAM_LABELS = {"norm-comparison": "对比表", "cache-conditions": "流程图", "mask-matrix": "矩阵"}


@dataclass
class DiagramRun:
    summary: dict
    files: dict[str, bytes]


def _read_bound_bytes(root, path, digest):
    path = path.resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("diagram_artifact_path_invalid")
    with path.open("rb") as stream:
        data = stream.read(2_000_001)
    if len(data) > 2_000_000 or hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("diagram_artifact_changed")
    return data


def _read_flow_example(root, bundle, output, plan, trial, diagram):
    """Resolve the shown example against the artifact and source packet of this delivery."""
    if plan.get("scope") != OPEN_FLOW_SCOPE:
        return None
    spec_digest = diagram["bindings"]["spec_sha256"]
    candidates = [item for item in trial["artifacts"] if item.get("kind") == "json"
                  and item.get("media_type") == "application/json" and item.get("stale") is False
                  and item.get("bindings") == {"spec_sha256": spec_digest, "delivery": "candidate_not_accepted"}
                  and all(item.get(key) == diagram[key] for key in ("mode", "task_id", "revision", "source_binding"))]
    if len(candidates) != 1:
        return None
    candidate, = candidates
    try:
        path = output / "artifacts" / str(UUID(diagram["task_id"])) / str(diagram["revision"])
        data = _read_bound_bytes(root, path / f"{UUID(candidate['artifact_id'])}.json", candidate["sha256"])
        spec = MechanismSpec.model_validate_json(data)
        if spec.kind != "flow" or spec.digest() != spec_digest or len(spec.reading_notes) != 1:
            return None
        note, = spec.reading_notes
        packet = bundle / "packet.json"
        packet_digest = plan["bindings"][packet.relative_to(root).as_posix()]
        frozen = json.loads(_read_bound_bytes(root, packet, packet_digest))["model_inputs"]["original_sources"]
        allowed = set(plan["payload"]["original_source_ids"])
        sources = []
        for ref in note.sources:
            source = frozen[ref.chunk_id]
            if (ref.chunk_id not in allowed or source["chunk_id"] != ref.chunk_id
                    or source["source_sha256"] != ref.source_sha256 or ref.quote not in source["text"]):
                return None
            title, locator = source["title"], source["locator"]
            if not all(isinstance(value, str) and value.strip() for value in (title, locator)):
                return None
            sources.append({"title": title, "locator": locator, "quote": ref.quote})
        return {"text": note.text, "sources": sources}
    except (OSError, ValueError, AttributeError, KeyError, TypeError):
        # The example evidence is optional for existing deliveries and independent of SVG integrity.
        return None


def _read_evidence_gap(root, output, plan, receipt):
    if plan.get("scope") not in {OPEN_SCOPE, OPEN_FLOW_SCOPE}:
        return None
    calls = [call for call in receipt["calls"] if call.get("task") == "diagram_goal_evidence"]
    if len(calls) != 1:
        return None
    call, = calls
    if (call.get("status") != "completed" or call.get("http_status") != 200
            or call.get("policy_hash") not in ACCEPTED_COVERAGE_POLICY_HASHES
            or any(call.get(key) != plan["destination"][key] for key in ("provider", "model"))):
        return None
    try:
        if "goal_evidence" in receipt:
            check, = SemanticPrediction.model_validate(receipt["goal_evidence"]).checks
        else:
            # Older runs stored the parsed decision and the original response separately.
            paths = [(output / f"trial1-diagram_goal_evidence-{name}").resolve()
                     for name in ("raw.txt", "prediction.json")]
            if any(not path.is_relative_to(root.resolve()) or path.stat().st_size > 8192 for path in paths):
                return None
            coverage = parse_goal_evidence(paths[0].read_text(encoding="utf-8"), allow_legacy=True)
            if coverage != SemanticPrediction.model_validate_json(paths[1].read_bytes()):
                return None
            check, = coverage.checks
            # Legacy negative-answer misclassifications are kept in the original receipt only.
            if check.verdict == "contradicted":
                return None
        if check.target == EVIDENCE_COVERAGE_TARGET and check.verdict != "supported":
            if reason := " ".join(check.reason.split()):
                return {"verdict": check.verdict, "reason": reason}
    except (OSError, ValueError, AttributeError, KeyError, TypeError):
        pass
    return None


def read_run(root, bundle_id, receipt_id, *, expected_receipt=None, mock=False):
    bundle = root / DIRECTORY / str(UUID(bundle_id))
    receipt_id = str(UUID(receipt_id))
    mode = "MOCK" if mock else "LIVE"
    output = bundle / (f"run-MOCK-{receipt_id}" if mock else f"run-{receipt_id}")
    plan_path = bundle / "live-plan.json"
    receipt_path = (output / "receipt.json" if mock
                    else root / "results/reports/live_study" / f"task-loop-{receipt_id}.json")
    if any(not path.resolve().is_relative_to(root.resolve()) for path in (plan_path, receipt_path)):
        raise ValueError("public_diagram_receipt_path_invalid")
    plan_bytes = plan_path.read_bytes()
    receipt_bytes = receipt_path.read_bytes()
    receipt_sha256 = hashlib.sha256(receipt_bytes).hexdigest()
    if expected_receipt is not None and receipt_sha256 != expected_receipt:
        raise ValueError("selected_receipt_changed")
    plan, receipt = json.loads(plan_bytes), json.loads(receipt_bytes)
    payload = plan["payload"]
    provider_calls, cap = receipt["used_provider_calls"], plan["max_calls"]
    used = receipt["mock_transport_calls"] if mock else provider_calls
    calls = receipt["calls"]
    if (plan["bundle_id"] != str(UUID(bundle_id)) or plan["protocol_version"] != GATEWAY_PROTOCOL
            or plan["destination"] != {"provider": "sub2api-domestic", "model": "deepseek-v4-flash",
                                       "base_url": "https://sub2api.example.invalid", "api_format": "responses",
                                       "structured_output": "json_object"}
            or payload.get("wiki_bodies") is not False or payload.get("authored_answers") is not False
            or not isinstance(payload.get("public_question"), str)
            or receipt["type"] != "DIAGRAM_TASK_LOOP_ACCEPTANCE" or receipt["mode"] != mode
            or receipt["authorization_id"] != (None if mock else receipt_id) or (mock and provider_calls != 0)
            or receipt["plan_binding_sha256"] != hashlib.sha256(plan_bytes).hexdigest()
            or receipt["run_cap"] != cap or type(used) is not int or not 0 <= len(calls) <= used <= cap
            or receipt["closed_unused"] != cap - used):
        raise ValueError("public_diagram_receipt_binding_invalid")

    def usage(name):
        values = [call.get(name) for call in calls]
        return sum(values) if values and len(values) == used and all(type(v) is int for v in values) else None

    summary = {"goal": payload["public_question"], "receipt_id": receipt_id, "mode": mode,
               "case_id": plan.get("case_id"),
               "saved_candidate_reused": bool(receipt.get("saved_candidate")),
               "real_provider_calls": provider_calls, "mock_transport_calls": used if mock else 0,
               "input_tokens": usage("input_tokens"),
               "output_tokens": usage("output_tokens"), "artifacts": []}
    if receipt["status"] == "failed":
        failed_call = next((call for call in reversed(calls) if call.get("failure_category")), {})
        failure = failed_call.get("failure_category")
        failure_code = receipt.get("failure_code")
        if failure is None and failure_code in {"diagram_goal_evidence_insufficient", "diagram_goal_evidence_response_invalid"}:
            failure = failure_code
        if failure == "diagram_goal_evidence_insufficient":
            if evidence_gap := _read_evidence_gap(root, output, plan, receipt):
                summary["evidence_gap"] = evidence_gap
        if failure is None and any(
            re.match(r"^\d+ validation errors? for MechanismSpec\s*$", str(entry.get("error", "")).partition("\n")[0])
            for trial in receipt.get("trials", []) for entry in trial.get("failures", [])
        ):
            failure = "diagram_candidate_format"
        if failure is None and any(
            entry.get("error") == "diagram_review_budget_insufficient_for_checks_and_final"
            for trial in receipt.get("trials", []) for entry in trial.get("failures", [])
        ):
            failure = "diagram_review_budget_insufficient"
        if failure == "transport_or_http" and type(failed_call.get("http_status")) is int:
            summary["gateway_http_status"] = failed_call["http_status"]
        shape = failed_call.get("incomplete_output_shape")
        if failure == "output_limit" and isinstance(shape, dict):
            visible = shape.get("visible_text_characters")
            reasoning = shape.get("reasoning_item_count")
            if type(visible) is int and visible == 0 and type(reasoning) is int and reasoning > 0:
                summary["output_limit_without_visible_text"] = True
        return DiagramRun(summary | {"status": "failed", "failure_category": failure}, {}), receipt_sha256

    trials = receipt["trials"]
    success = "MOCK_CONTRACT_PASS_NOT_LIVE" if mock else "pending_AI_source_review"
    if (receipt["status"] != success or used == 0 or len(trials) != 1
            or trials[0]["passed"] is not True):
        raise ValueError("completed_single_diagram_trial_required")
    trial = trials[0]
    observation = trial.get("observation")
    if observation is None:
        task = trial["task"]
        if task["mode"] != mode or task["status"] != "completed" or task["goal"] != payload["public_question"]:
            raise ValueError("completed_single_diagram_trial_required")
        observation = next(e["data"] for e in trial["observations"] if e["data"]["name"] == "build_diagram"
                           and e["data"]["status"] == "ok" and e["data"]["revision"] == task["revision"])
    else:
        task = None
    handles = observation["artifact_refs"]
    if observation["status"] != "ok" or len(handles) != 2 or len(set(handles)) != 2:
        raise ValueError("verified_diagram_pair_required")
    items = {item["artifact_id"]: item for item in trial["artifacts"] if item["artifact_id"] in handles}
    if len(items) != 2 or any(items[handles[0]][key] != items[handles[1]][key]
                             for key in ("task_id", "revision", "source_binding")):
        raise ValueError("verified_diagram_pair_required")
    spec_sha256 = (observation["result"]["spec_sha256"] if task is None else items[handles[0]]["bindings"]["spec_sha256"])
    delivery = "preview_draft" if mock else "semantic_checked_not_ground_truth"
    files = {}
    for handle in handles:
        item = items[handle]
        if (item["mode"] != mode or item["stale"] is not False or item["kind"] != "diagram"
                or item["media_type"] != "image/svg+xml"
                or item["bindings"]["spec_sha256"] != spec_sha256 or item["bindings"]["delivery"] != delivery
                or task is not None and any(item[key] != task[key] for key in ("task_id", "revision", "source_binding"))
                or type(item["revision"]) is not int or item["revision"] < 1):
            raise ValueError("verified_diagram_pair_required")
        task_id = str(UUID(item["task_id"]))
        entry = output / "artifacts" / task_id / str(item["revision"]) / f"{UUID(handle)}.svg"
        data = _read_bound_bytes(root, entry, item["sha256"])
        if not data.startswith(b"<svg"):
            raise ValueError("diagram_artifact_changed")
        files[handle] = data
    summary.update(status="delivered", artifacts=handles)
    if example := _read_flow_example(root, bundle, output, plan, trial, items[handles[0]]):
        summary["example"] = example
    return DiagramRun(summary, files), receipt_sha256


def write_selection(path, selection):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f".{uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(selection, ensure_ascii=False), encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def select_run(root, bundle_id, receipt_id, *, append=False):
    run, digest = read_run(root, bundle_id, receipt_id)
    selection = {"bundle_id": str(UUID(bundle_id)), "receipt_id": str(UUID(receipt_id)), "receipt_sha256": digest}
    if append:
        representation = DIAGRAM_LABELS.get(run.summary["case_id"])
        goal = run.summary["goal"]
        label = f"{representation} · {goal}" if representation else goal
        if run.summary["status"] == "failed":
            label = f"未交付 · {label}"
        entry = root / HISTORY / f"{selection['receipt_id']}.json"
        if entry.exists():
            prior = json.loads(entry.read_bytes())
            if any(prior[key] != value for key, value in selection.items()):
                raise ValueError("registered_receipt_changed")
        else:
            write_selection(entry, selection | {"label": label})
    else:
        write_selection(root / SELECTION, selection)
    return run.summary


def selected_run(root, receipt_id=None):
    path = root / SELECTION if receipt_id is None else root / HISTORY / f"{UUID(str(receipt_id))}.json"
    try:
        selected = json.loads(path.read_bytes())
    except FileNotFoundError:
        return DiagramRun({"status": "pending" if receipt_id is None else "missing"}, {})
    if receipt_id is not None and selected["receipt_id"] != str(receipt_id):
        raise ValueError("registered_receipt_id_changed")
    return read_run(root, selected["bundle_id"], selected["receipt_id"],
                    expected_receipt=selected["receipt_sha256"])[0]


def diagram_history(root):
    """Enumerate local registrations only; one damaged registration must not hide its peers."""
    entries = []
    for path in sorted((root / HISTORY).glob("*.json")):
        try:
            record = json.loads(path.read_bytes())
            if str(UUID(path.stem)) == record["receipt_id"] and isinstance(record["label"], str):
                entries.append({"receipt_id": record["receipt_id"], "label": record["label"]})
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return entries


def reviewed_comparison(root, question):
    case = reviewed_comparison_case(question)
    if case is None:
        return None
    for row in diagram_history(root):
        try:
            run = selected_run(root, row["receipt_id"])
        except (OSError, ValueError, TypeError, KeyError, StopIteration):
            continue
        if run.summary.get("case_id") == case and run.summary["status"] == "delivered":
            return row
    return None

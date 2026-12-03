"""Freeze fresh public questions for diagram regression without model calls."""
# ruff: noqa: E402

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from uuid import UUID

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from frontend.task_diagram_workflow import EVIDENCE_COVERAGE_POLICY, parse_goal_evidence
from jev_rag.task_agent.generation import source_call_chain
from jev_rag.task_agent.live_candidate import file_hash
from jev_rag.task_agent.mechanisms import MechanismSpec, SemanticPrediction, verification_units
from jev_rag.task_agent.repository import fingerprint
from jev_rag.task_agent.review_budget import SOURCE_REVIEW_SIX_WIRE, plan_review, plan_source_resume
from scripts.benchmark_live_task_agent import write_json
from scripts.benchmark_live_task_generation import generation_input, selected_cases
from scripts.benchmark_live_task_loop import (
    AUDIT_TARGETS,
    COMPACT_WHOLE_REVIEW_WIRE,
    CONDITION_REVISION_CALLS,
    CONDITION_REVISION_SCOPE,
    DIRECTORY,
    EXTENDED_REVIEW_PHASES,
    FOCUSED_AUDIT_REVIEW_WIRE,
    GATEWAY_OUTPUT_CAP,
    OPEN_WHOLE_CONTINUATION_TRANSPORT,
    OPEN_WHOLE_TRANSPORT,
    PAIRED_TRANSPORT,
    SAVED_REVIEW_SCOPE,
    SCOPE,
    TASK_CALLS,
    WORKSPACE_DIAGRAMS,
    WORKSPACE_PROFILE,
    prepare,
    require_comparison_trim,
)
from scripts.open_diagram_evidence import OPEN_CALL_CAP, OPEN_CASE, OPEN_SCOPE
from scripts.task_product_cases import KV_CACHE_QUESTION

QUESTIONS = {
    "norm-comparison": "根据两篇论文，做一张简短对照表。原始 Transformer 的 Post-LN 和 Pre-LN 分别在哪里做层归一化？说明它与残差相加的先后关系。",
    "mask-matrix": "根据《Attention Is All You Need》的 decoder 自注意力说明，画一张四个序列位置的可见性矩阵，查询位置为行、键位置为列，标出哪些位置可以读取。",
}
KV_CACHE_CASE = "cache-conditions"
KV_CACHE_PUBLIC_SOURCE = "https://raw.githubusercontent.com/huggingface/transformers/v4.57.0/docs/source/en/cache_explanation.md"
KV_CACHE_SOURCE_IDS = ("hf-transformers-cache-4.57.0:50131d48d593:c2433-4394",
                       "hf-transformers-cache-4.57.0:50131d48d593:c4136-6760")
GPT2_REVISION = "9b63575ef42771a015060c964af2c3da4cf7c8ab"
GPT2_SOURCE = f"https://github.com/openai/gpt-2/blob/{GPT2_REVISION}/src/model.py"
GPT2_CACHE_QUESTION = (
    "根据原版 GPT-2 的 attention_mask 和 past 缓存拼接源码，画一张矩形可见性矩阵。"
    "有 3 个历史位置和 2 个当前位置，按顺序列出 2 个当前查询行与 5 个键列。"
    "说明 q1、q2 对应到总键序列的哪个位置，并标出每格是否可见。"
)
GPT2_EXCERPTS = {
    "63-66": "    i = tf.range(nd)[:,None]\n    j = tf.range(ns)\n    m = i >= j - ns + nd\n    return tf.cast(m, dtype)",
    "84-86": "        # w has shape [batch, heads, dst_sequence, src_sequence], where information flows from src to dst.\n"
             "        _, _, nd, ns = shape_list(w)\n        b = attention_mask(nd, ns, dtype=w.dtype)",
    "105-109": "        if past is not None:\n            pk, pv = tf.unstack(past, axis=1)\n"
               "            k = tf.concat([pk, k], axis=-2)\n            v = tf.concat([pv, v], axis=-2)\n"
               "        a = multihead_attn(q, k, v)",
}


def public_question(case_id):
    return KV_CACHE_QUESTION if case_id == KV_CACHE_CASE else QUESTIONS[case_id]


def prepare_public(case_id, *, generation_output=None, extended_review=(), repetitions=None,
                   gpt2_cache_matrix=False, paired_profile=False, documented_calls=False, six_statement_review=False):
    if gpt2_cache_matrix and case_id != "mask-matrix":
        raise ValueError("gpt2_cache_sample_requires_matrix_case")
    if six_statement_review and not paired_profile:
        raise ValueError("six_statement_review_requires_paired_transport")
    plan = prepare(case_id=case_id, sub2api=True, generation_output=generation_output,
                   extended_review=extended_review, repetitions=repetitions, paired_profile=paired_profile)
    directory = ROOT / DIRECTORY / plan["bundle_id"]
    packet_path = directory / "packet.json"
    frozen = json.loads(packet_path.read_text(encoding="utf-8"))
    case = selected_cases(frozen, [case_id])[0]
    if case_id == KV_CACHE_CASE:
        if tuple(case["original_source_ids"]) != KV_CACHE_SOURCE_IDS or case["original_goal"] != KV_CACHE_QUESTION:
            raise ValueError("public_cache_requires_approved_question_and_excerpts")
    elif not all(source_id.startswith(("paper-1706.03762:", "depth-2002.04745:"))
                 for source_id in case["original_source_ids"]):
        raise ValueError("cross_topic_requires_public_paper_excerpts")
    if gpt2_cache_matrix:
        originals = {}
        for lines, excerpt in GPT2_EXCERPTS.items():
            key = f"gpt-2:{GPT2_REVISION}:L{lines}"
            originals[key] = {"chunk_id": key, "source_sha256": hashlib.sha256(excerpt.encode()).hexdigest(),
                "text": excerpt, "title": "Original GPT-2 src/model.py",
                "locator": f"{GPT2_SOURCE}#L{lines.replace('-', '-L')}", "source_version": GPT2_REVISION}
        case["original_source_ids"] = list(originals)
        frozen["model_inputs"] = frozen["model_inputs"] | {"cases": [case], "original_sources": originals}
        case["original_goal"] = GPT2_CACHE_QUESTION
        plan["payload"].update(original_source_ids=list(originals), public_sample="gpt2-cache-matrix")
    else:
        case["original_goal"] = public_question(case_id)
    if documented_calls:
        if case_id != KV_CACHE_CASE or not paired_profile:
            raise ValueError("documented_calls_requires_paired_dataflow")
        chain = source_call_chain(generation_input(frozen, case)["original_sources"])
        if chain is None:
            raise ValueError("documented_calls_requires_unambiguous_source_chain")
        plan.update(documented_calls_sha256=fingerprint(chain),
                    graph_generation="model metadata and source-extracted nodes and edges on the first attempt")
    if six_statement_review:
        plan.update(source_review_wire=SOURCE_REVIEW_SIX_WIRE,
                    source_review_batch="prefer6, at most8 when remaining mandatory-call budget requires it")
    frozen["model_inputs_sha256"] = fingerprint(frozen["model_inputs"])
    write_json(packet_path, frozen)
    plan["bindings"][packet_path.relative_to(ROOT).as_posix()] = file_hash(packet_path)
    plan["bindings"][Path(__file__).relative_to(ROOT).as_posix()] = file_hash(Path(__file__))
    plan["payload"]["public_question"] = case["original_goal"]
    plan_path = directory / "live-plan.json"
    write_json(plan_path, plan)
    return {"bundle_id": plan["bundle_id"], "source_ids": case["original_source_ids"],
            "question": case["original_goal"], "plan_sha256": file_hash(plan_path)}


def prepare_saved_review(bundle_id, prior_trial, *, compact_whole=False, timeout_bundle=None, timeout_trial=None,
                         browser_submit=False, revised_comparison=None):
    """Reuse a public candidate interrupted in source or whole-diagram verification."""
    old = ROOT / DIRECTORY / str(UUID(str(bundle_id)))
    prior_trial = str(UUID(str(prior_trial)))
    old_plan_path = old / "live-plan.json"
    old_plan = json.loads(old_plan_path.read_text(encoding="utf-8"))
    receipt_path = ROOT / "results/reports/live_study" / f"task-loop-{prior_trial}.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    candidate_path = old / f"run-{prior_trial}" / "trial1-diagram_attempt1-candidate.json"
    staged_path = candidate_path.with_name("trial1-diagram_attempt1-stage.json")
    old_packet_path = old / "packet.json"
    calls = receipt["calls"]
    open_question = old_plan["case_id"] == OPEN_CASE
    last = calls[-1]
    source_interruption = (open_question and old_plan.get("workspace_profile") == WORKSPACE_PROFILE
                           and old_plan.get("paired_transport") == PAIRED_TRANSPORT
                           and re.fullmatch(r"diagram_attempt1_targets[1-9][0-9]*", last.get("task", "")) is not None
                           and last.get("failure_category") == "transport_timeout"
                           and last.get("response_phase") == "waiting_for_headers")
    pre_transport = (open_question and old_plan.get("whole_review_transport") == OPEN_WHOLE_TRANSPORT
                     and len(receipt["trials"]) == 1 and receipt["trials"][0].get("failures") == [
                         {"attempt": 1, "error": "focused_diagnostic_exact_output_permit_required"}]
                     and all(call["status"] == "completed" for call in calls))
    workspace_resume = pre_transport or (old_plan.get("workspace_profile") == WORKSPACE_PROFILE
                        and old_plan["case_id"] in (*WORKSPACE_DIAGRAMS, OPEN_CASE))
    original_whole = old_plan.get("whole_review_transport")
    indexed_whole = (open_question and not pre_transport
                     and original_whole in (OPEN_WHOLE_TRANSPORT, OPEN_WHOLE_CONTINUATION_TRANSPORT))
    if browser_submit and (not indexed_whole or old_plan.get("workspace_profile") != WORKSPACE_PROFILE):
        raise ValueError("browser_review_requires_interrupted_open_workspace_run")
    if revised_comparison is not None and (not source_interruption or not indexed_whole or browser_submit
                                          or compact_whole or last["task"] != "diagram_attempt1_targets1"):
        raise ValueError("comparison_trim_requires_first_batch_timeout_and_local_benchmark")
    interrupted_transport = (PAIRED_TRANSPORT if source_interruption else original_whole if indexed_whole else {
        "max_output_tokens": 4096, "reasoning_effort": "low"})
    required_calls = len(AUDIT_TARGETS) + 1
    restore_limit = OPEN_CALL_CAP - required_calls if open_question else TASK_CALLS - 6
    if (old_plan.get("scope") != (OPEN_SCOPE if open_question else SCOPE)
            or open_question and (not workspace_resume or old_plan["max_calls"] != OPEN_CALL_CAP
                                  or receipt.get("closed_unused") != OPEN_CALL_CAP - receipt["used_provider_calls"])
            or receipt.get("mode") != "LIVE" or receipt["status"] != "failed"
            or receipt["plan_binding_sha256"] != file_hash(old_plan_path)
            or not 4 <= receipt["used_provider_calls"] == len(calls) <= restore_limit
            or not (pre_transport or source_interruption) and (last["task"] not in {"diagram_attempt1_targets1", "diagram_attempt1_whole"}
                or calls[-1].get("failure_category") not in {"output_limit", "transport_timeout"})
            or file_hash(old_packet_path) != old_plan["bindings"][old_packet_path.relative_to(ROOT).as_posix()]):
        raise ValueError("saved_public_diagram_requires_interrupted_review")
    candidate = MechanismSpec.model_validate_json(candidate_path.read_bytes())
    staged = json.loads(staged_path.read_text(encoding="utf-8"))["result"]
    if staged["integrity_passed"] is not True or staged["spec_sha256"] != candidate.digest():
        raise ValueError("saved_public_diagram_binding_changed")
    if revised_comparison is not None:
        revised = MechanismSpec.model_validate_json(revised_comparison.read_bytes())
        require_comparison_trim(candidate, revised)
    completed = calls[3:-1]
    old_task = receipt["trials"][0]["task"]
    old_packet = json.loads(old_packet_path.read_text(encoding="utf-8"))
    case = selected_cases(old_packet, [old_plan["case_id"]])[0]
    material = generation_input(old_packet, case)
    if (len(receipt["trials"]) != 1 or old_task["mode"] != "LIVE" or old_task["goal"] != material["original_goal"]
            or old_task["source_binding"] != fingerprint({"case": case, "originals": material["original_sources"]})
            or not (pre_transport or source_interruption) and completed and last["task"] != "diagram_attempt1_whole"):
        raise ValueError("saved_diagram_review_receipt_mismatch")
    limited_whole = (indexed_whole and original_whole == OPEN_WHOLE_TRANSPORT and last.get("failure_category") == "output_limit"
                     and last.get("http_status") == 200 and last.get("provider_status") == "incomplete"
                     and last.get("incomplete_reason") == "max_output_tokens"
                     and receipt.get("closed_unused") == OPEN_CALL_CAP - receipt["used_provider_calls"])
    if workspace_resume and (
            compact_whole or old_plan["max_repairs"] != 0 or old_plan["max_verification_format_repairs"] != 0
            or old_plan["transport_retries"] != 0 or receipt["authorization_id"] != prior_trial
            or not pre_transport and (not source_interruption and last["task"] != "diagram_attempt1_whole"
                or (last["failure_category"] != "transport_timeout" and not limited_whole)
                or last["request_timeout_seconds"] != 60 or last["status"] != "failed"
                or any(last.get(key) != value for key, value in interrupted_transport.items())
                or any(last.get(key) != old_plan["destination"][key] for key in ("provider", "model")))):
        raise ValueError("workspace_resume_requires_first_bound_review_interruption")
    source_reviews = {}
    artifacts = []
    covered = []
    if workspace_resume:
        first_review = next((index for index, call in enumerate(calls)
                             if call["task"] == "diagram_attempt1_targets1"), None)
        if first_review is None:
            raise ValueError("workspace_resume_requires_completed_source_reviews")
        completed = calls[first_review:] if pre_transport else calls[first_review:-1]
    for index, call in enumerate(completed, start=1):
        name = f"diagram_attempt1_targets{index}"
        if (call["task"] != name or call["status"] != "completed" or call["provider_status"] != "completed"
                or call["provider"] != old_plan["destination"]["provider"]
                or call["model"] != old_plan["destination"]["model"]):
            raise ValueError("saved_diagram_review_call_mismatch")
        raw_path = candidate_path.with_name(f"trial1-{name}-raw.txt")
        prediction_path = candidate_path.with_name(f"trial1-{name}-prediction.json")
        raw = raw_path.read_text(encoding="utf-8")
        prediction = SemanticPrediction.model_validate_json(raw)
        if (prediction != SemanticPrediction.model_validate_json(prediction_path.read_bytes())
                or any(check.verdict != "supported" or check.confidence < .75 for check in prediction.checks)):
            raise ValueError("saved_diagram_review_prediction_mismatch")
        covered.extend(check.target for check in prediction.checks)
        source_reviews[name] = {"path": raw_path.relative_to(ROOT).as_posix(), "policy_hash": call["policy_hash"],
                                "call_receipt_ref": f'{old_task["task_id"]}:{name}'}
        artifacts.extend((raw_path, prediction_path))
    if (pre_transport or calls[-1]["task"].endswith("_whole")) and (
            len(covered) != len(set(covered)) or set(covered) != set(verification_units(candidate))):
        raise ValueError("saved_diagram_review_statement_coverage_mismatch")
    if source_interruption:
        targets = list(verification_units(candidate))
        batch_count = len(source_reviews)
        initial_batch, required_calls = plan_source_resume(len(targets),
            original_review_calls=OPEN_CALL_CAP - first_review, completed_batches=batch_count, audit_calls=len(AUDIT_TARGETS))
        if (last["task"] != f"diagram_attempt1_targets{batch_count + 1}"
                or not all(call["status"] == "completed" for call in calls[:first_review])
                or len(covered) != len(set(covered)) or set(covered) != set(targets[:batch_count * initial_batch])):
            raise ValueError("saved_diagram_review_source_batch_sequence_changed")
    saved = {"path": candidate_path.relative_to(ROOT).as_posix(),
             "receipt": receipt_path.relative_to(ROOT).as_posix(),
             "spec_sha256": candidate.digest(), "prior_calls": receipt["used_provider_calls"],
             "source_reviews": source_reviews}
    bindings = [old_plan_path, old_packet_path, receipt_path, candidate_path, staged_path, *artifacts]
    if source_interruption and revised_comparison is None:
        summary = candidate_path.with_name(f'trial1-{last["task"]}-input-summary.json')
        saved["source_timeout_input_summary"] = summary.relative_to(ROOT).as_posix()
        bindings.append(summary)
    if pre_transport:
        summary = candidate_path.with_name("trial1-diagram_attempt1_whole-input-summary.json")
        saved.update(whole_not_sent=True, whole_input_summary=summary.relative_to(ROOT).as_posix())
        bindings.append(summary)
    if open_question:
        name = "diagram_goal_evidence"
        call = calls[1]
        raw = candidate_path.with_name(f"trial1-{name}-raw.txt")
        prediction_path = candidate_path.with_name(f"trial1-{name}-prediction.json")
        prediction = parse_goal_evidence(raw.read_text(encoding="utf-8"), allow_legacy=True)
        if (call["task"] != name or call["status"] != "completed" or call["provider_status"] != "completed"
                or call["provider"] != old_plan["destination"]["provider"]
                or call["model"] != old_plan["destination"]["model"]
                or call["policy_hash"] != hashlib.sha256(EVIDENCE_COVERAGE_POLICY.encode()).hexdigest()
                or prediction != SemanticPrediction.model_validate_json(prediction_path.read_bytes())
                or prediction.checks[0].verdict != "supported" or prediction.checks[0].confidence < .75):
            raise ValueError("saved_open_diagram_requires_matching_passed_goal_evidence")
        saved["goal_evidence_review"] = {"path": raw.relative_to(ROOT).as_posix(),
            "call_receipt_ref": f'{old_task["task_id"]}:{name}', "policy_hash": call["policy_hash"]}
        bindings.extend((raw, prediction_path))
    if compact_whole:
        # Count the previously attempted resume without trusting the old plan's current code bindings.
        prior_dir = ROOT / DIRECTORY / str(UUID(str(timeout_bundle)))
        prior_plan_path = prior_dir / "live-plan.json"
        prior_packet_path = prior_dir / "packet.json"
        prior_receipt_path = ROOT / "results/reports/live_study" / f"task-loop-{UUID(str(timeout_trial))}.json"
        prior_plan = json.loads(prior_plan_path.read_text(encoding="utf-8"))
        prior_receipt = json.loads(prior_receipt_path.read_text(encoding="utf-8"))
        prior_calls = prior_receipt["calls"]
        whole = calls[-1]
        if (not source_reviews or whole["failure_category"] != "transport_timeout"
                or prior_plan["scope"] != SAVED_REVIEW_SCOPE or prior_plan.get("whole_review_wire") is not None
                or prior_plan["case_id"] != old_plan["case_id"] or prior_plan["payload"] != old_plan["payload"]
                or prior_plan["destination"] != old_plan["destination"] or prior_plan["saved_candidate"] != saved
                or file_hash(prior_packet_path) != file_hash(old_packet_path)
                or prior_receipt["plan_binding_sha256"] != file_hash(prior_plan_path)
                or prior_receipt["saved_candidate"] != saved or prior_receipt["mode"] != "LIVE"
                or prior_receipt["status"] != "failed" or prior_receipt["used_provider_calls"] != 1
                or len(prior_calls) != 1
                or any(prior_calls[0].get(key) != whole.get(key) for key in (
                    "task", "provider", "model", "api_format", "policy_hash", "status", "failure_category",
                    "max_output_tokens", "request_timeout_seconds", "reasoning_effort"))
                or whole.get("request_timeout_seconds") != 60 or whole.get("max_output_tokens") != 4096
                or whole.get("reasoning_effort") != "low" or saved["prior_calls"] + 1 + 4 > TASK_CALLS):
            raise ValueError("compact_whole_requires_same_draft_and_matched_timeout_receipt")
        saved.update(prior_calls=saved["prior_calls"] + 1, timeout_receipt=prior_receipt_path.relative_to(ROOT).as_posix())
        bindings.extend((prior_plan_path, prior_packet_path, prior_receipt_path))
    if workspace_resume:
        initial = prepare(case_id=old_plan["case_id"], sub2api=True, repetitions=1, paired_profile=True,
                          open_goal=case["original_goal"] if open_question else None)
        result = {"bundle_id": initial["bundle_id"], "source_ids": case["original_source_ids"],
                  "question": case["original_goal"]}
    else:
        result = prepare_public(old_plan["case_id"], generation_output=4096, extended_review=EXTENDED_REVIEW_PHASES,
            repetitions=1, gpt2_cache_matrix=old_plan["payload"].get("public_sample") == "gpt2-cache-matrix")
    fresh = ROOT / DIRECTORY / result["bundle_id"]
    if file_hash(fresh / "packet.json") != file_hash(old_packet_path):
        raise ValueError("saved_public_diagram_inputs_changed")
    plan_path = fresh / "live-plan.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    if plan["destination"] != old_plan["destination"] or plan["payload"] != old_plan["payload"]:
        raise ValueError("saved_public_diagram_destination_changed")
    maximum = required_calls if compact_whole or workspace_resume else TASK_CALLS - saved["prior_calls"]
    plan.update(scope=SAVED_REVIEW_SCOPE, max_calls=maximum, max_calls_per_task=maximum, max_repairs=0,
        saved_candidate=saved,
        graph_generation="none; reuse integrity-checked frozen candidate",
        final_delivery="same source, whole and adversarial checks before rendering; no model regeneration")
    if workspace_resume:
        saved["workspace_review"] = True
        if revised_comparison is not None:
            revised_path = fresh / "revised-comparison.json"
            write_json(revised_path, revised.model_dump())
            saved.update(path=revised_path.relative_to(ROOT).as_posix(), spec_sha256=revised.digest(),
                         comparison_trim=candidate_path.relative_to(ROOT).as_posix())
            bindings.append(revised_path)
            plan["whole_review_transport"] = original_whole
            plan["graph_generation"] = "none; review the bound locally trimmed comparison"
        elif limited_whole:
            saved["output_limit_receipt"] = receipt_path.relative_to(ROOT).as_posix()
            plan["whole_review_transport"] = OPEN_WHOLE_CONTINUATION_TRANSPORT
        elif not pre_transport:
            saved["timeout_receipt"] = receipt_path.relative_to(ROOT).as_posix()
            if indexed_whole:
                plan["whole_review_transport"] = original_whole
                timeout_field = "source_review_timeout_seconds" if source_interruption else "whole_review_timeout_seconds"
                plan[timeout_field] = 90
            else:
                plan["verification_request_timeout_seconds"] = 90
        plan.pop("workspace_profile", None)
        plan.pop("paired_transport")
        plan["extended_review_stages"] = sorted(EXTENDED_REVIEW_PHASES)
        plan["verification_profile"]["max_output_tokens"] = GATEWAY_OUTPUT_CAP
        bindings.append(Path(__file__))
    if compact_whole or workspace_resume:
        plan.update(max_verification_format_repairs=0,
                    stop=["Stop on the first failure, cancellation, drift or budget exhaustion. No retries."])
        if not pre_transport and revised_comparison is None:
            plan["whole_review_wire"] = COMPACT_WHOLE_REVIEW_WIRE
    plan["bindings"].update({path.relative_to(ROOT).as_posix(): file_hash(path) for path in bindings})
    if browser_submit:
        from scripts.task_workspace_benchmark import freeze_workspace_trial

        return freeze_workspace_trial(ROOT, plan_path, plan)
    write_json(plan_path, plan)
    return result | {"plan_sha256": file_hash(plan_path)}


def prepare_remaining_audits(bundle_id, prior_trial):
    """Keep accepted reviews from a compact whole-diagram run, audit only the unmet categories."""
    directory = ROOT / DIRECTORY / str(UUID(str(bundle_id)))
    prior_id = str(UUID(str(prior_trial)))
    prior_plan_path = directory / "live-plan.json"
    prior = json.loads(prior_plan_path.read_bytes())
    receipt_path = ROOT / "results/reports/live_study" / f"task-loop-{prior_id}.json"
    receipt = json.loads(receipt_path.read_bytes())
    call_labels = ["diagram_attempt1_whole"] + [f"diagram_attempt1_counterexample_audit{i}"
                                               for i in range(1, len(AUDIT_TARGETS) + 1)]
    calls = receipt["calls"]
    saved = prior["saved_candidate"]
    remaining = len(call_labels) - len(calls) + 1
    if (prior["scope"] != SAVED_REVIEW_SCOPE or prior.get("whole_review_wire") != COMPACT_WHOLE_REVIEW_WIRE
            or prior["case_id"] not in QUESTIONS or prior["max_verification_format_repairs"] != 0
            or prior["payload"].get("wiki_bodies") is not False or prior["payload"].get("authored_answers") is not False
            or receipt["plan_binding_sha256"] != file_hash(prior_plan_path) or receipt["authorization_id"] != prior_id
            or receipt["mode"] != "LIVE" or receipt["status"] != "failed" or receipt["saved_candidate"] != saved
            or not 2 <= receipt["used_provider_calls"] == len(calls) <= len(call_labels)
            or [call["task"] for call in calls] != call_labels[:len(calls)]
            or calls[-1].get("failure_category") != "output_limit"
            or saved["prior_calls"] + len(calls) + remaining > TASK_CALLS):
        raise ValueError("focused_audit_requires_saved_compact_whole_and_truncated_audit")
    packet_path = directory / "packet.json"
    historical = {name: digest for name, digest in prior["bindings"].items()
                  if name.startswith((DIRECTORY.as_posix() + "/", "results/reports/live_study/"))}
    if any(file_hash(ROOT / name) != digest for name, digest in historical.items()):
        raise ValueError("focused_audit_historical_binding_changed")
    candidate = MechanismSpec.model_validate_json((ROOT / saved["path"]).read_bytes())
    run = directory / ("run-" + prior_id)
    report_path = run / "trial1-diagram_attempt1-report.json"
    report = json.loads(report_path.read_bytes())
    if report["mode"] != "LIVE" or report["spec_sha256"] != candidate.digest() or saved["spec_sha256"] != candidate.digest():
        raise ValueError("focused_audit_whole_report_binding_changed")
    source_reviews = dict(saved["source_reviews"])
    extra = [prior_plan_path, packet_path, receipt_path, report_path]
    for call in calls[:-1]:
        name = call["task"]
        raw_path = run / f"trial1-{name}-raw.txt"
        result_path = run / f"trial1-{name}-prediction.json"
        prediction = SemanticPrediction.model_validate_json(raw_path.read_bytes())
        if (call["provider"] != prior["destination"]["provider"] or call["model"] != prior["destination"]["model"]
                or call["status"] != "completed" or call["provider_status"] != "completed"
                or prediction != SemanticPrediction.model_validate_json(result_path.read_bytes())
                or any(check.verdict != "supported" or check.confidence < .75 for check in prediction.checks)):
            raise ValueError("focused_audit_saved_verdict_changed")
        source_reviews[name] = {"path": raw_path.relative_to(ROOT).as_posix(), "policy_hash": call["policy_hash"],
                                "call_receipt_ref": f"{prior_id}:{name}"}
        extra.extend((raw_path, result_path))
    result = prepare_public(prior["case_id"], generation_output=4096, extended_review=EXTENDED_REVIEW_PHASES,
                            repetitions=1, gpt2_cache_matrix=prior["payload"].get("public_sample") == "gpt2-cache-matrix")
    fresh = ROOT / DIRECTORY / result["bundle_id"]
    plan_path = fresh / "live-plan.json"
    plan = json.loads(plan_path.read_bytes())
    if (file_hash(fresh / "packet.json") != file_hash(packet_path) or plan["payload"] != prior["payload"]
            or plan["destination"] != prior["destination"]):
        raise ValueError("focused_audit_approved_inputs_changed")
    plan.update(scope=SAVED_REVIEW_SCOPE, max_calls=remaining, max_calls_per_task=remaining, max_repairs=0,
        saved_candidate=saved | {"source_reviews": source_reviews, "prior_calls": saved["prior_calls"] + len(calls),
                                 "review_receipt": receipt_path.relative_to(ROOT).as_posix()},
        audit_review_wire=FOCUSED_AUDIT_REVIEW_WIRE, max_verification_format_repairs=0,
        graph_generation="none; reuse integrity-checked frozen candidate",
        final_delivery="reuse accepted reviews, require all counterexamples before rendering",
        stop=["Stop on the first failure, cancellation, drift or budget exhaustion. No retries."])
    plan["bindings"].update(historical)
    plan["bindings"].update({path.relative_to(ROOT).as_posix(): file_hash(path) for path in extra})
    write_json(plan_path, plan)
    return result | {"plan_sha256": file_hash(plan_path)}


def prepare_condition_revision(explanation_bundle, explanation_trial):
    """Freeze the scope-checked revision as a new verification-only task."""
    from scripts.benchmark_live_kv_metadata import (
        BOUNDARY_SCOPE,
        BUNDLES,
        documented_inputs,
        load_condition_revision,
    )

    directory = BUNDLES / str(UUID(str(explanation_bundle)))
    previous_plan_path = directory / "live-plan.json"
    receipt_path = ROOT / "results/reports/live_study" / f"kv-metadata-{UUID(str(explanation_trial))}.json"
    previous_plan = json.loads(previous_plan_path.read_bytes())
    receipt = json.loads(receipt_path.read_bytes())
    candidate_path = directory / "candidate.json"
    files, originals, _, previous = documented_inputs(previous_plan["graph_bundle"], previous_plan["graph_trial"])
    candidate = load_condition_revision(candidate_path, previous)
    selected = ROOT / previous_plan["condition_revision"]
    if (previous_plan["scope"] != BOUNDARY_SCOPE or receipt["used_provider_calls"] != 1
            or receipt["mode"] != "LIVE" or receipt["status"] != "boundary_comparison_pass_pending_AI_review"
            or receipt["plan_binding_sha256"] != file_hash(previous_plan_path)
            or receipt["spec_sha256"] != candidate.digest() or receipt["previous_spec_sha256"] != previous.digest()
            or receipt["calls"][0]["provider"] != "sub2api-domestic"
            or previous_plan["case_material_sha256"] != fingerprint(originals)
            or previous_plan["bindings"][previous_plan["condition_revision"]] != file_hash(selected)
            or load_condition_revision(selected, previous) != candidate):
        raise ValueError("kv_condition_revision_binding_changed")
    plan_review(len(verification_units(candidate)), remaining_calls=CONDITION_REVISION_CALLS,
                audit_calls=len(AUDIT_TARGETS), format_available=False)
    result = prepare_public(KV_CACHE_CASE, generation_output=4096, extended_review=EXTENDED_REVIEW_PHASES, repetitions=1)
    prepared = ROOT / DIRECTORY / result["bundle_id"]
    plan_path = prepared / "live-plan.json"
    plan = json.loads(plan_path.read_bytes())
    packet = json.loads((prepared / "packet.json").read_bytes())
    if generation_input(packet, selected_cases(packet, [KV_CACHE_CASE])[0]) != originals:
        raise ValueError("kv_condition_revision_public_sources_changed")
    plan.update(scope=CONDITION_REVISION_SCOPE, max_calls=CONDITION_REVISION_CALLS,
                max_calls_per_task=CONDITION_REVISION_CALLS, max_repairs=0, max_verification_format_repairs=0,
                saved_candidate={"path": candidate_path.relative_to(ROOT).as_posix(),
                                 "receipt": receipt_path.relative_to(ROOT).as_posix(),
                                 "spec_sha256": candidate.digest(), "condition_revision": True},
                whole_review_wire=COMPACT_WHOLE_REVIEW_WIRE, audit_review_wire=FOCUSED_AUDIT_REVIEW_WIRE,
                graph_generation="none; verify the frozen condition revision without regenerating the graph",
                stop=["First failed check or provider error; no repairs or transport retries"])
    plan["bindings"].update({p.relative_to(ROOT).as_posix(): file_hash(p) for p in
                             (*files, previous_plan_path, selected, receipt_path, candidate_path)})
    write_json(plan_path, plan)
    return result | {"plan_sha256": file_hash(plan_path)}


def resume_condition_revision(bundle_id, trial_id):
    """Reuse the completed prefix from a single timed-out revision review."""
    directory = ROOT / DIRECTORY / str(UUID(str(bundle_id)))
    trial_id = str(UUID(str(trial_id)))
    old_plan_path = directory / "live-plan.json"
    receipt_path = ROOT / "results/reports/live_study" / f"task-loop-{trial_id}.json"
    old = json.loads(old_plan_path.read_bytes())
    receipt = json.loads(receipt_path.read_bytes())
    saved = old["saved_candidate"]
    calls = receipt["calls"]
    if (old["scope"] != CONDITION_REVISION_SCOPE or saved.get("source_reviews")
            or old.get("verification_request_timeout_seconds", 60) != 60
            or receipt["plan_binding_sha256"] != file_hash(old_plan_path) or receipt["authorization_id"] != trial_id
            or receipt["saved_candidate"] != saved or receipt["mode"] != "LIVE" or receipt["status"] != "failed"
            or not 2 <= receipt["used_provider_calls"] == len(calls) <= CONDITION_REVISION_CALLS
            or calls[-1]["failure_category"] != "transport_timeout"
            or calls[-1]["response_phase"] != "waiting_for_headers"
            or calls[-1].get("request_timeout_seconds") != 60):
        raise ValueError("condition_revision_requires_matching_header_timeout")
    run = directory / ("run-" + trial_id)
    candidate = MechanismSpec.model_validate_json((ROOT / saved["path"]).read_bytes())
    if (candidate.digest() != saved["spec_sha256"]
            or candidate != MechanismSpec.model_validate_json((run / "trial1-diagram_attempt1-candidate.json").read_bytes())):
        raise ValueError("condition_revision_resume_candidate_changed")
    reviews = {}
    files = [old_plan_path, receipt_path]
    for call in calls[:-1]:
        name = call["task"]
        if (not re.fullmatch(r"diagram_attempt1_(targets[1-9][0-9]*|whole|counterexample_audit[1-3])", name)
                or name in reviews or call["status"] != "completed" or call["provider_status"] != "completed"
                or call["provider"] != "sub2api-domestic" or call["model"] != old["destination"]["model"]):
            raise ValueError("condition_revision_resume_call_changed")
        raw_path = run / f"trial1-{name}-raw.txt"
        verdict_path = run / f"trial1-{name}-prediction.json"
        summary_path = run / f"trial1-{name}-input-summary.json"
        prediction = SemanticPrediction.model_validate_json(raw_path.read_bytes())
        if (prediction != SemanticPrediction.model_validate_json(verdict_path.read_bytes())
                or any(check.verdict != "supported" or check.confidence < .75 for check in prediction.checks)):
            raise ValueError("condition_revision_resume_verdict_changed")
        reviews[name] = {"path": raw_path.relative_to(ROOT).as_posix(), "policy_hash": call["policy_hash"],
                         "call_receipt_ref": f"{trial_id}:{name}",
                         "wire_profile": json.loads(summary_path.read_bytes()).get("wire_profile")}
        files.extend((raw_path, verdict_path, summary_path))
    result = prepare_condition_revision(Path(saved["path"]).parent.name,
                                        Path(saved["receipt"]).stem.removeprefix("kv-metadata-"))
    fresh = ROOT / DIRECTORY / result["bundle_id"]
    plan_path = fresh / "live-plan.json"
    plan = json.loads(plan_path.read_bytes())
    if (plan["saved_candidate"] != saved or plan["payload"] != old["payload"]
            or file_hash(fresh / "packet.json") != old["bindings"][(directory / "packet.json").relative_to(ROOT).as_posix()]):
        raise ValueError("condition_revision_resume_material_changed")
    remaining = CONDITION_REVISION_CALLS - len(reviews)
    plan.update(max_calls=remaining, max_calls_per_task=remaining, verification_request_timeout_seconds=90)
    plan["saved_candidate"].update(source_reviews=reviews, timeout_receipt=receipt_path.relative_to(ROOT).as_posix())
    plan["bindings"].update({p.relative_to(ROOT).as_posix(): file_hash(p) for p in files})
    write_json(plan_path, plan)
    return result | {"plan_sha256": file_hash(plan_path)}


def prepare_saved_kv(explanation_bundle, explanation_trial, *, verification_bundle=None,
                     verification_trial=None, timeout_bundle=None, timeout_trial=None):
    """Combine same-question reviewed KV material, then freeze it for complete verification."""
    from scripts.benchmark_live_kv_metadata import BUNDLES, inputs

    upstream_paths, upstream_material, _ = inputs()
    saved = BUNDLES / str(UUID(str(explanation_bundle)))
    receipt_path = ROOT / "results/reports/live_study" / f"kv-metadata-{UUID(str(explanation_trial))}.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    candidate_path = saved / "candidate.json"
    review_path = saved / "ai-source-review.json"
    stored = MechanismSpec.model_validate_json(candidate_path.read_bytes())
    review = json.loads(review_path.read_text(encoding="utf-8"))
    if (receipt["mode"] != "LIVE" or receipt["used_provider_calls"] != 1
            or receipt["status"] != "pending_AI_source_review" or receipt["spec_sha256"] != stored.digest()
            or receipt["calls"][0]["provider"] != "sub2api-domestic"
            or receipt["plan_binding_sha256"] != file_hash(saved / "live-plan.json")
            or review["status"] != "pass" or review["candidate_sha256"] != file_hash(candidate_path)):
        raise ValueError("saved_kv_review_binding_changed")
    plan = prepare(case_id="cache-conditions", sub2api=True, generation_output=4096,
                   extended_review=EXTENDED_REVIEW_PHASES, repetitions=1)
    directory = ROOT / DIRECTORY / plan["bundle_id"]
    packet = json.loads((directory / "packet.json").read_text(encoding="utf-8"))
    material = generation_input(packet, selected_cases(packet, ["cache-conditions"])[0])
    if material != upstream_material:
        raise ValueError("saved_kv_public_inputs_changed")

    # The former input port described internal state, not a public argument.
    graph = stored.model_dump()
    cache_node = graph["nodes"][0]
    removed = [port for port in cache_node["inputs"] if "内部状态" in port["label"]["text"]]
    if len(removed) != 1 or any(edge["target_node"] == cache_node["node_id"]
            and edge["target_port"] == removed[0]["port_id"] for edge in graph["edges"]):
        raise ValueError("saved_kv_internal_port_changed")
    cache_node["inputs"].remove(removed[0])
    graph["summary"][0]["text"] = (
        "自注意力将历史 K/V 与当前 K/V 拼接。注意力权重的查询长度是本轮输入长度，"
        "键长度是历史与本轮输入的合计。"
    )
    candidate = MechanismSpec.model_validate(graph)
    combined = directory / "reviewed-parts-candidate.json"
    write_json(combined, candidate.model_dump())
    prior_calls = (json.loads(upstream_paths[2].read_text(encoding="utf-8"))["used_provider_calls"]
                   + receipt["used_provider_calls"])
    previous_files = []
    source_reviews = {}
    timeout_receipt = None
    if verification_bundle and verification_trial:
        previous = ROOT / DIRECTORY / str(verification_bundle)
        previous_plan_path = previous / "live-plan.json"
        previous_plan = json.loads(previous_plan_path.read_text(encoding="utf-8"))
        previous_receipt_path = ROOT / "results/reports/live_study" / f"task-loop-{verification_trial}.json"
        previous_receipt = json.loads(previous_receipt_path.read_text(encoding="utf-8"))
        calls = previous_receipt["calls"]
        if (previous_plan["scope"] != SAVED_REVIEW_SCOPE or previous_plan["case_id"] != "cache-conditions"
                or previous_plan["destination"] != plan["destination"]
                or previous_plan["saved_candidate"]["spec_sha256"] != candidate.digest()
                or previous_plan["saved_candidate"]["prior_calls"] != prior_calls
                or previous_plan["saved_candidate"].get("source_reviews")
                or file_hash(previous / "packet.json") != file_hash(directory / "packet.json")
                or previous_receipt["plan_binding_sha256"] != file_hash(previous_plan_path)
                or previous_receipt["status"] != "failed" or previous_receipt["mode"] != "LIVE"
                or len(calls) != previous_receipt["used_provider_calls"]
                or not re.fullmatch(r"diagram_attempt1_counterexample_audit[1-3]", calls[-1]["task"])
                or calls[-1].get("failure_category") != "transport_timeout"):
            raise ValueError("saved_kv_verification_receipt_changed")
        run_directory = previous / f"run-{verification_trial}"
        report_path = run_directory / "trial1-diagram_attempt1-report.json"
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if report["mode"] != "LIVE" or report["spec_sha256"] != candidate.digest():
            raise ValueError("saved_kv_verification_report_changed")
        previous_files.extend((previous_plan_path, previous_receipt_path, previous / "packet.json", report_path))
        for call in calls[:-1]:
            name = call["task"]
            if (not re.fullmatch(r"diagram_attempt1_(targets[1-9][0-9]*|whole|counterexample_audit[1-2])", name)
                    or name in source_reviews or call["provider"] != plan["destination"]["provider"]
                    or call["model"] != plan["destination"]["model"]
                    or call["status"] != "completed" or call["provider_status"] != "completed"):
                raise ValueError("saved_kv_verification_call_changed")
            raw_path = run_directory / f"trial1-{name}-raw.txt"
            prediction_path = run_directory / f"trial1-{name}-prediction.json"
            prediction = SemanticPrediction.model_validate_json(raw_path.read_bytes())
            if (prediction != SemanticPrediction.model_validate_json(prediction_path.read_bytes())
                    or any(check.verdict != "supported" or check.confidence < .75 for check in prediction.checks)):
                raise ValueError("saved_kv_verification_prediction_changed")
            source_reviews[name] = {"path": raw_path.relative_to(ROOT).as_posix(), "policy_hash": call["policy_hash"],
                                    "call_receipt_ref": f"{verification_trial}:{name}"}
            previous_files.extend((raw_path, prediction_path))
        prior_calls += len(calls)
        if timeout_bundle and timeout_trial:
            timeout_plan_path = ROOT / DIRECTORY / str(timeout_bundle) / "live-plan.json"
            timeout_plan = json.loads(timeout_plan_path.read_text(encoding="utf-8"))
            timeout_receipt = ROOT / "results/reports/live_study" / f"task-loop-{timeout_trial}.json"
            timed = json.loads(timeout_receipt.read_text(encoding="utf-8"))
            if (timeout_plan["scope"] != SAVED_REVIEW_SCOPE or timeout_plan["case_id"] != "cache-conditions"
                    or timeout_plan["destination"] != plan["destination"]
                    or timeout_plan["saved_candidate"]["spec_sha256"] != candidate.digest()
                    or timeout_plan["saved_candidate"]["prior_calls"] != prior_calls
                    or timeout_plan["saved_candidate"]["source_reviews"] != source_reviews
                    or timed["plan_binding_sha256"] != file_hash(timeout_plan_path)
                    or timed["status"] != "failed" or timed["mode"] != "LIVE"
                    or timed["used_provider_calls"] != 1 or len(timed["calls"]) != 1
                    or timed["calls"][0]["task"] != calls[-1]["task"]
                    or timed["calls"][0].get("request_timeout_seconds") != 60
                    or timed["calls"][0].get("failure_category") != "transport_timeout"):
                raise ValueError("saved_kv_repeated_timeout_receipt_changed")
            prior_calls += 1
            previous_files.extend((timeout_plan_path, timeout_receipt))
    maximum = TASK_CALLS - prior_calls
    plan.update(scope=SAVED_REVIEW_SCOPE, max_calls=maximum, max_calls_per_task=maximum, max_repairs=0,
                saved_candidate={"path": combined.relative_to(ROOT).as_posix(), "spec_sha256": candidate.digest(),
                    "receipt": receipt_path.relative_to(ROOT).as_posix(), "prior_calls": prior_calls,
                    "composition": True, "source_reviews": source_reviews},
                graph_generation="none; verify combined previously reviewed KV material",
                final_delivery="same source, whole and adversarial checks before rendering; no model regeneration")
    plan["payload"]["candidate_origin"] = "prior model output with local source-grounded port and wording correction"
    if timeout_receipt:
        plan["saved_candidate"]["timeout_receipt"] = timeout_receipt.relative_to(ROOT).as_posix()
        plan["verification_request_timeout_seconds"] = 90
    plan["bindings"].update({path.relative_to(ROOT).as_posix(): file_hash(path) for path in
        (Path(__file__), *upstream_paths, saved / "live-plan.json", receipt_path, candidate_path, review_path,
         combined, *previous_files)})
    plan_path = directory / "live-plan.json"
    write_json(plan_path, plan)
    return {"bundle_id": plan["bundle_id"], "plan_sha256": file_hash(plan_path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--case", choices=(*QUESTIONS, KV_CACHE_CASE))
    mode.add_argument("--resume-incomplete", type=UUID)
    mode.add_argument("--resume-audits", type=UUID)
    mode.add_argument("--saved-kv", type=UUID)
    mode.add_argument("--condition-revision", type=UUID)
    mode.add_argument("--resume-condition-revision", type=UUID)
    parser.add_argument("--prior-trial", type=UUID)
    parser.add_argument("--verification-bundle", type=UUID)
    parser.add_argument("--verification-trial", type=UUID)
    parser.add_argument("--timeout-bundle", type=UUID)
    parser.add_argument("--timeout-trial", type=UUID)
    parser.add_argument("--generation-output", type=int, choices=[2048, 4096])
    parser.add_argument("--extended-review", action="append", choices=EXTENDED_REVIEW_PHASES, default=[])
    parser.add_argument("--repetitions", type=int, choices=[1, 2])
    parser.add_argument("--gpt2-cache-matrix", action="store_true")
    parser.add_argument("--paired-profile", action="store_true")
    parser.add_argument("--documented-calls", action="store_true")
    parser.add_argument("--six-statement-review", action="store_true")
    parser.add_argument("--compact-whole", action="store_true")
    parser.add_argument("--browser-submit", action="store_true")
    parser.add_argument("--revised-comparison", type=Path)
    args = parser.parse_args()
    if args.browser_submit and not args.resume_incomplete:
        parser.error("--browser-submit requires --resume-incomplete")
    if args.revised_comparison and not args.resume_incomplete:
        parser.error("--revised-comparison requires --resume-incomplete")
    if args.six_statement_review and (not args.case or not args.paired_profile):
        parser.error("six-statement review requires a new public case with --paired-profile")
    if args.compact_whole and not (args.resume_incomplete and args.timeout_bundle and args.timeout_trial):
        parser.error("compact whole review requires an interrupted public draft and a matched timeout resume")
    if args.resume_audits:
        if not args.prior_trial:
            parser.error("remaining audits require the prior review trial")
        print(json.dumps(prepare_remaining_audits(args.resume_audits, args.prior_trial), ensure_ascii=True))
        return
    if args.condition_revision:
        if not args.prior_trial:
            parser.error("condition revision requires the focused review trial")
        print(json.dumps(prepare_condition_revision(args.condition_revision, args.prior_trial), ensure_ascii=True))
        return
    if args.resume_condition_revision:
        if not args.prior_trial:
            parser.error("condition revision resume requires the timed-out trial")
        print(json.dumps(resume_condition_revision(args.resume_condition_revision, args.prior_trial), ensure_ascii=True))
        return
    if args.saved_kv:
        if not args.prior_trial:
            parser.error("saved KV verification requires the explanation trial")
        if bool(args.verification_bundle) != bool(args.verification_trial):
            parser.error("resuming KV verification requires its prior bundle and trial")
        if bool(args.timeout_bundle) != bool(args.timeout_trial) or (args.timeout_bundle and not args.verification_bundle):
            parser.error("the timeout recheck requires both its bundle and trial plus the preceding review")
        print(json.dumps(prepare_saved_kv(args.saved_kv, args.prior_trial,
            verification_bundle=args.verification_bundle, verification_trial=args.verification_trial,
            timeout_bundle=args.timeout_bundle, timeout_trial=args.timeout_trial), ensure_ascii=True))
        return
    if args.resume_incomplete:
        if not args.prior_trial:
            parser.error("saved verification requires the prior trial")
        print(json.dumps(prepare_saved_review(args.resume_incomplete, args.prior_trial,
            compact_whole=args.compact_whole, timeout_bundle=args.timeout_bundle, timeout_trial=args.timeout_trial,
            browser_submit=args.browser_submit, revised_comparison=args.revised_comparison),
            ensure_ascii=True))
        return
    print(json.dumps(prepare_public(args.case, generation_output=args.generation_output,
                                    extended_review=args.extended_review,
                                    repetitions=args.repetitions,
                                    gpt2_cache_matrix=args.gpt2_cache_matrix,
                                    paired_profile=args.paired_profile,
                                    documented_calls=args.documented_calls,
                                    six_statement_review=args.six_statement_review), ensure_ascii=True))


if __name__ == "__main__":
    main()

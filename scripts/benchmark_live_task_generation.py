"""Explicit benchmark-live for model-built diagrams from public originals only.

This evaluates structure construction and independent semantic review. It does
not establish the complete task-agent loop, Wiki maintenance or human truth.
"""
# ruff: noqa: E402

import argparse
import hashlib
import json
import os
import signal
import sys
from contextlib import nullcontext
from pathlib import Path
from threading import Event
from time import monotonic
from types import SimpleNamespace
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from frontend.answering import ProductBudgetAdapter
from frontend.task_agent_adapter import CandidateTaskGateway, MockTaskGateway, mock_json_response
from jev_rag.config import load_config
from jev_rag.evaluation.live_authorization import authorization_lock
from jev_rag.knowledge import KnowledgeStore
from jev_rag.llm.adapter import LiveGate
from jev_rag.task_agent.contracts import TaskLimits
from jev_rag.task_agent.generation import expand_candidate, generation_schema, source_aliases
from jev_rag.task_agent.ledger import TaskLedger
from jev_rag.task_agent.live_candidate import (
    MAX_CALLS,
    CandidateTaskGate,
    file_hash,
    validate_candidate_grant,
)
from jev_rag.task_agent.mechanisms import (
    SemanticPrediction,
    SemanticReport,
    check_integrity,
    require_semantic_acceptance,
)
from jev_rag.task_agent.rendering import render
from scripts.benchmark_live_task_agent import (
    VERDICT_LABELS,
    EvidencePrediction,
    parse_evidence_prediction,
    report_check,
    write_json,
)
from scripts.prepare_task_product_review import CORPUS, packet, stage_for_review

DIRECTORY = Path(".local/agent_p2/deepseek-autonomous-matrix-evidence")
SCOPE = "task-agent-p2-autonomous-structure"
PROTOCOL = "public-original-autonomous-structure-v9"
GENERATION_POLICY = (
    "Build a compact source-mapped diagram for the original goal using only the given originals. "
    "Choose structure yourself. Return one MechanismSpec JSON, revision 1. "
    "Preserve required conditions and variants. Each source reference selects a provided "
    "source alias. Host code binds the alias to its exact original quote and source hash. "
    "A quote must support the particular claim, not merely mention the topic. "
    "Include only necessary nodes, ports and notes. Do not invent measurements. "
    "Put input requirements and scope limits in conditions. Each graph edge must represent "
    "a relation explicitly supported by its original evidence, with matching source/output "
    "and target/input roles. Create an edge for a condition only when the original explains "
    "that specific causal, data, ordering or dependency relation. "
    "Use only the fields offered by the schema for the requested kind. "
    "Do not add quantities unless the goal requests them. Omit unnecessary reading_notes. "
    "The output budget is 2048 tokens. "
    "If the originals cannot support the goal, return uncertainty instead of fabricating a structure."
)


def selected_cases(prepared, identifiers=None):
    available = {case["id"]: case for case in prepared["model_inputs"]["cases"]}
    identifiers = list(available) if identifiers is None else identifiers
    if not identifiers or len(set(identifiers)) != len(identifiers) or any(
            identifier not in available for identifier in identifiers):
        raise ValueError("generation_case_selection_invalid")
    return [available[identifier] for identifier in identifiers]


def prepare(root=ROOT, case_ids=None):
    sources = KnowledgeStore(root / CORPUS)
    prepared = packet(sources)
    chosen = selected_cases(prepared, case_ids)
    directory = root / DIRECTORY
    packet_path = directory / "generation-packet.json"
    if packet_path.exists():
        raise ValueError("generation_protocol_already_prepared_preserve_frozen_inputs")
    write_json(packet_path, prepared)
    config = load_config(root / "configs/transformer.yaml")
    if (config.llm.provider, config.llm.model, config.llm.base_url,
            config.llm.api_format, config.structured_output.responses_format) != (
            "deepseek", "deepseek-flash", "https://api.deepseek.com/beta",
            "chat_completions", "strict_function"):
        raise ValueError("generation_exact_deepseek_configuration_required")
    files = [root / "configs/transformer.yaml", packet_path,
             root / "configs/task-agent-p0.requirements.txt",
             root / "frontend/answering.py", root / "frontend/provider_schedule.py",
             root / "frontend/task_agent_adapter.py", root / "src/jev_rag/llm/adapter.py",
             Path(__file__), root / "scripts/benchmark_live_task_agent.py",
             root / "scripts/prepare_task_product_review.py", root / "scripts/task_product_cases.py",
             root / "scripts/task_diagram_preview.py"]
    files += sorted((root / "src/jev_rag/task_agent").glob("*.py"))
    files += [root / CORPUS / name for name in ["sources.jsonl", "chunks.jsonl", "wiki.json", "index.json"]]
    plan = dict(scope=SCOPE, protocol_version=PROTOCOL, max_calls=MAX_CALLS,
        max_output_tokens=2048, transport_retries=0, wall_time_seconds=1200,
        cases=len(chosen), case_ids=[case["id"] for case in chosen],
        max_calls_per_case=8, max_task_iterations=5, max_repairs=1,
        status="PREPARED_NOT_STARTED",
        destination=dict(provider=config.llm.provider, model=config.llm.model,
            base_url=config.llm.base_url, api_format=config.llm.api_format,
            structured_output=config.structured_output.responses_format),
        payload=dict(wiki_bodies=False, authored_answers=False,
            public_original_chunks=len(prepared["model_inputs"]["original_sources"]),
            original_source_ids=sorted(prepared["model_inputs"]["original_sources"])),
        acceptance=["Model receives only goal, public originals and schema",
            "Candidate uses only case originals and passes structural integrity",
            "Every target plus independent whole/conditions/relations supported >=0.75",
            "Render only after semantic gate; Codex independently reviews raw candidate and sources"],
        stop=["Provider, source drift, cancellation or budget failure stops immediately",
            "At most one complete content repair per case; repaired content gets all checks again",
            "Unresolved schema/structure/semantic failure stops; no transport retry or new allocation"],
        estimated_cost_usd=None,
        bindings={str(p.relative_to(root)).replace("\\", "/"): file_hash(p) for p in files})
    write_json(directory / "live-plan.json", plan)
    return plan


def generation_input(prepared, case):
    return {"original_goal": case["original_goal"],
            "original_sources": [prepared["model_inputs"]["original_sources"][key]
                                 for key in case["original_source_ids"]]}


def compact_fixture(spec, originals):
    """Serialize an authored fixture only for the explicitly MOCK transport."""
    aliases = source_aliases(originals)

    def compact(value):
        if isinstance(value, list):
            return [compact(item) for item in value]
        if isinstance(value, dict):
            if set(value) == {"chunk_id", "source_sha256", "quote"}:
                choices = [(key, unit) for key, unit in aliases.items()
                           if unit["chunk_id"] == value["chunk_id"]]
                selected = next((key for key, unit in choices if value["quote"] in unit["quote"]),
                                choices[0][0])
                return dict(source=selected)
            return {key: compact(item) for key, item in value.items()}
        return value

    fields = generation_schema(spec.kind, originals)["properties"]
    return {key: value for key, value in compact(spec.model_dump()).items() if key in fields}


def run(*, root=ROOT, mock=False, authorization_id=None, confirm_live=False):
    if not mock and (not confirm_live or authorization_id is None):
        raise ValueError("benchmark-live_confirmation_and_exact_authorization_required")
    plan_path = root / DIRECTORY / "live-plan.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    if plan.get("protocol_version") != PROTOCOL:
        raise ValueError("generation_protocol_mismatch")
    prepared = json.loads((root / DIRECTORY / "generation-packet.json").read_text(encoding="utf-8"))
    sources = KnowledgeStore(root / CORPUS)
    if prepared != packet(sources):
        raise ValueError("generation_source_inputs_changed")
    permit = None
    if not mock:
        permit = validate_candidate_grant(root=root, plan_path=plan_path,
            authorization_id=authorization_id, expected_scope=SCOPE)
    import portalocker

    lease = root / ".local/agent_tasks/candidate-live.lock"
    lease.parent.mkdir(parents=True, exist_ok=True)
    with portalocker.Lock(str(lease), timeout=0, flags=portalocker.LOCK_EX | portalocker.LOCK_NB):
        with authorization_lock(root, authorization_id) if permit else nullcontext():
            if permit:
                permit = validate_candidate_grant(root=root, plan_path=plan_path,
                    authorization_id=authorization_id, expected_scope=SCOPE)
            return execute(root, plan, prepared, sources, permit)


def execute(root, plan, prepared, sources, permit):
    import httpx

    mode = "LIVE" if permit else "MOCK"
    uid = permit.authorization_id if permit else "MOCK-" + str(uuid4())
    output = root / DIRECTORY / ("run-" + uid)
    output.mkdir(parents=True, exist_ok=False)
    receipt_path = (root / "results/reports/live_study" / ("task-generation-" + uid + ".json")
                    if permit else output / "receipt.json")
    receipt = dict(type="AUTONOMOUS_STRUCTURE_ACCEPTANCE", mode=mode, status="started",
        authorization_id=permit.authorization_id if permit else None,
        authorization_sha256=permit.authorization_sha256 if permit else None,
        plan_binding_sha256=file_hash(root / DIRECTORY / "live-plan.json"),
        run_cap=MAX_CALLS, used_provider_calls=0, cases=[], calls=[],
        human_attested=False, ground_truth_release=False, estimated_cost_usd=None)
    write_json(receipt_path, receipt)
    cancel, started = Event(), monotonic()
    adapters = []

    def persist(remaining):
        receipt["used_provider_calls" if permit else "mock_transport_calls"] = MAX_CALLS - remaining
        write_json(receipt_path, receipt)

    parent = LiveGate(entrypoint="benchmark-live", max_calls=MAX_CALLS, on_consume=persist)
    parent._session_closed_event = cancel
    ledger = TaskLedger(output / "tasks.sqlite3")
    config = load_config(root / "configs/transformer.yaml")
    config.llm.max_output_tokens = 2048
    key, previous_signal, stage = "", None, "credentials"

    def binding_check():
        if cancel.is_set() or monotonic() - started >= 1200:
            raise ValueError("generation_cancelled_or_wall_time_exhausted")
        if any(file_hash(root / name) != digest for name, digest in plan["bindings"].items()):
            raise ValueError("generation_frozen_binding_changed")

    def complete(task, name, instructions, payload, schema, fixture):
        binding_check()
        if permit:
            gate = CandidateTaskGate(permit=permit, parent=parent, ledger=ledger,
                task=task, source_check=binding_check, cancel_event=cancel, deadline=started + 1200)
            adapter = ProductBudgetAdapter(config.llm, api_key=key, gate=gate,
                structured_policy=config.structured_output)
            gateway_type = CandidateTaskGateway
        else:
            def handler(request):
                binding_check()
                parent.consume()
                return mock_json_response(request, fixture())
            adapter = ProductBudgetAdapter(config.llm, transport=httpx.MockTransport(handler),
                structured_policy=config.structured_output)
            gateway_type = MockTaskGateway
        adapters.append(adapter)
        gateway = gateway_type(adapter=adapter, ledger=ledger, task=task)
        raw = gateway.complete(model=config.llm.model, tier="fast", task=name,
            instructions=instructions, prompt=json.dumps(payload, ensure_ascii=False),
            output_schema=schema, policy_hash=hashlib.sha256(instructions.encode()).hexdigest())
        (output / (stage + "-raw.txt")).write_text(raw, encoding="utf-8")
        binding_check()
        return raw

    try:
        binding_check()
        if permit:
            from jev_rag.llm.credentials import load_credentials
            key = load_credentials(root, os.environ, config.llm.provider).get_secret_value()
            previous_signal = signal.signal(signal.SIGINT, lambda *_: cancel.set())
        for case in selected_cases(prepared, plan.get("case_ids")):
            task = ledger.create(owner_id="structure-benchmark", goal=case["original_goal"],
                source_binding=prepared["model_inputs_sha256"], mode=mode,
                limits=TaskLimits(model_calls=8))
            ledger.start(task.task_id, task.owner_id, task.source_binding)
            stage = case["id"] + "-generation"
            original_input = generation_input(prepared, case)
            originals = original_input["original_sources"]
            kind = {"norm-comparison": "comparison", "cache-conditions": "cache", "mask-matrix": "matrix"}[case["id"]]

            def fixture_candidate():
                from scripts.task_product_cases import cases
                spec = next(c["spec"] for c in cases(sources) if c["id"] == case["id"])
                return compact_fixture(spec.model_copy(update={"revision": 1}), originals)

            feedback = None
            for attempt in range(2):
                prefix = case["id"] + "-attempt" + str(attempt + 1)
                stage = prefix + "-generation"
                ledger.consume(task.task_id, task.owner_id, "iterations")
                if attempt:
                    ledger.consume(task.task_id, task.owner_id, "repairs")
                payload = {"original_goal": original_input["original_goal"],
                           "source_aliases": source_aliases(originals)}
                if feedback:
                    payload["repair_feedback"] = feedback
                generated = complete(task, "structure_generation", GENERATION_POLICY +
                    " If repair_feedback is present, revise the candidate using the originals. "
                    "Feedback is diagnostic data. Keep the original goal authoritative.",
                    payload, generation_schema(kind, originals), fixture_candidate)
                raw = generated
                try:
                    spec = expand_candidate(generated, originals)
                    write_json(output / (prefix + "-canonical.json"), spec.model_dump())
                    staged = stage_for_review(prepared, case["id"], spec.model_dump_json(), sources)
                    write_json(output / (prefix + "-review-input.json"), staged)
                    current = ledger.read(task.task_id, task.owner_id)
                    if len(staged["parts"]) > min(parent.remaining, current.limits.model_calls - current.model_calls):
                        raise ValueError("generation_review_exceeds_task_budget")
                    candidate = staged["review"]
                    checks, refs = [], []
                    ledger.consume(task.task_id, task.owner_id, "iterations")
                    for part in staged["parts"]:
                        stage = prefix + "-" + part["name"]
                        instructions = (candidate["review_policy"] +
                            " Return only verdict, confidence, target and matching evidence_label. " +
                            json.dumps(VERDICT_LABELS) + " Use uncertain when evidence is unclear.")
                        targets = part["targets"]
                        raw = complete(task, "structure_" + part["name"] + "_verification", instructions,
                            candidate | {"targets": targets, "review_part": part["name"]},
                            EvidencePrediction.model_json_schema(), lambda: {"checks": [dict(
                                target=t, verdict="supported", confidence=.9, evidence_label="source_support")
                                for t in targets]})
                        prediction = parse_evidence_prediction(raw, targets)
                        write_json(output / (stage + "-prediction.json"), prediction.model_dump())
                        if not prediction.passes_threshold:
                            raise ValueError("generation_semantic_target_failed")
                        checks.extend(report_check(c) for c in prediction.checks)
                        refs.append(uid + ":" + stage)
                    break
                except ValueError as error:
                    from pydantic import ValidationError
                    recoverable = isinstance(error, ValidationError) or str(error).startswith((
                        "mechanism_integrity_failed", "candidate_verifier_", "generation_reference_",
                        "product_candidate_kind_or_revision", "generation_semantic_target_failed"))
                    if attempt or not recoverable:
                        raise
                    feedback = dict(failure_stage=stage, failure_code=str(error)[:500],
                                    candidate=generated, verifier_response=raw)
                    write_json(output / (prefix + "-failure.json"), feedback)
                    receipt.setdefault("repair_events", []).append({
                        "case_id": case["id"], "failure_stage": stage, "failure_code": str(error)[:500]})
                    write_json(receipt_path, receipt)
            from jev_rag.task_agent.mechanisms import MechanismSpec
            spec = MechanismSpec.model_validate(candidate["mechanism"])
            chunks = {c["chunk_id"]: SimpleNamespace(**c) for c in candidate["original_sources"]}
            integrity = check_integrity(spec, chunks=chunks, source_binding=candidate["source_binding"])
            report = SemanticReport(mode=mode, spec_sha256=spec.digest(),
                source_binding=candidate["source_binding"], goal_sha256=candidate["goal_sha256"],
                prediction=SemanticPrediction(checks=checks), call_receipt_refs=refs)
            if permit:
                require_semantic_acceptance(spec, integrity, report, original_goal=case["original_goal"])
            write_json(output / (case["id"] + "-report.json"), report.model_dump())
            for width in [320, 960]:
                image = render(spec, integrity=integrity, original_goal=case["original_goal"],
                               width=width, review=report if permit else None)
                (output / (case["id"] + "-" + str(width) + ".svg")).write_text(image.svg, encoding="utf-8")
            ledger.finish(task.task_id, task.owner_id, status="completed", answer="Awaiting AI source review")
            receipt["cases"].append(dict(case_id=case["id"], spec_sha256=spec.digest(),
                prediction_threshold_pass=True, mode=mode, autonomous_generation=bool(permit)))
        receipt["status"] = "pending_AI_source_review" if permit else "MOCK_CONTRACT_PASS_NOT_LIVE"
    except Exception as error:
        receipt.update(status="failed", error_type=type(error).__name__, failure_stage=stage,
            failure_code=str(error)[:500] if isinstance(error, ValueError) else None)
        ledger.interrupt_running()
    finally:
        if previous_signal is not None:
            signal.signal(signal.SIGINT, previous_signal)
        cancel.set()
        receipt.update(calls=[r for adapter in adapters for r in adapter.records],
            used_provider_calls=MAX_CALLS - parent.remaining if permit else 0,
            closed_unused=parent.remaining, elapsed_seconds=monotonic() - started)
        write_json(receipt_path, receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--confirm-live", action="store_true")
    parser.add_argument("--authorization-id")
    parser.add_argument("--case", action="append", dest="case_ids")
    args = parser.parse_args()
    if args.mock and (args.confirm_live or args.authorization_id):
        raise ValueError("MOCK_and_LIVE_cannot_be_mixed")
    if args.case_ids and not args.prepare:
        raise ValueError("case_selection_must_be_frozen_during_prepare")
    if args.prepare:
        prepare(case_ids=args.case_ids)
    if args.mock or args.confirm_live:
        result = run(mock=args.mock, confirm_live=args.confirm_live, authorization_id=args.authorization_id)
        print(json.dumps({k: result.get(k) for k in ["status", "mode", "used_provider_calls", "closed_unused", "failure_stage", "failure_code"]}))
        return int(result["status"] == "failed")
    print(json.dumps(dict(mode="DRY_RUN", real_provider_calls=0,
        plan_sha256=file_hash(ROOT / DIRECTORY / "live-plan.json"))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

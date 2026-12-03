"""Explicit benchmark-live for source -> diagram specialist -> artifact delivery.

Default DRY_RUN. Frozen UUID bundles preserve every trial and failed attempt.
"""
# ruff: noqa: E402

import argparse
import hashlib
import json
import os
import re
import signal
import sqlite3
import sys
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from threading import Event, current_thread, main_thread
from time import monotonic
from types import SimpleNamespace
from typing import Callable
from uuid import UUID, uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from frontend.answering import ProductBudgetAdapter
from frontend.task_agent_adapter import (
    CandidateTaskGateway,
    MockTaskGateway,
    controlled_tools,
    mock_json_response,
)
from frontend.task_diagram_workflow import (
    AUDIT_TARGETS,
    COMPACT_WHOLE_REVIEW_WIRE,
    EVIDENCE_COVERAGE_POLICY,
    FOCUSED_AUDIT_REVIEW_WIRE,
    DiagramTaskChatModel,
    DiagramWorkflow,
    generate_section,
    parse_goal_evidence,
    require_wired_nodes,
)
from jev_rag.config import apply_chat_model_config, load_config
from jev_rag.evaluation.live_authorization import authorization_lock
from jev_rag.knowledge import KnowledgeStore
from jev_rag.llm.adapter import LiveGate
from jev_rag.llm.structured import StructuredOutputPolicy, parse_json
from jev_rag.task_agent.artifacts import ArtifactStore
from jev_rag.task_agent.contracts import TaskLimits
from jev_rag.task_agent.generation import (
    expand_indexed_structure,
    expand_source_references,
    flow_example_notes,
    source_aliases,
    source_call_chain,
    structure_sections,
)
from jev_rag.task_agent.live_candidate import (
    OPEN_FLOW_CALL_CAP,
    OPEN_FLOW_SCOPE,
    CandidateTaskGate,
    file_hash,
    validate_candidate_grant,
)
from jev_rag.task_agent.mechanisms import (
    GroundedText,
    MechanismSpec,
    SemanticPrediction,
    check_integrity,
    verification_units,
)
from jev_rag.task_agent.repository import TaskRepository, fingerprint
from jev_rag.task_agent.review_budget import MAX_BATCH, PUBLIC_FLOW_MAX_BATCH, SOURCE_REVIEW_SIX_WIRE, plan_source_resume
from jev_rag.task_agent.runtime import CandidateRuntime, ProbeRuntime
from scripts.benchmark_live_task_agent import write_json
from scripts.benchmark_live_task_generation import compact_fixture, generation_input, selected_cases
from scripts.benchmark_live_task_verifier import DiagnosticAdapter
from scripts.open_diagram_evidence import (
    OPEN_CALL_CAP,
    OPEN_CASE,
    OPEN_SCOPE,
    open_workspace_diagram_inputs,
)
from scripts.prepare_task_product_review import CORPUS, original_inputs, packet
from scripts.replay_kv_candidates_offline import SAVED_RUNS, replay
from scripts.task_diagram_preview import (
    BERT_CASE,
    BERT_GOAL,
    BERT_SOURCE_ID,
    CROSS_CASE,
    CROSS_GOAL,
    CROSS_SOURCE_ID,
    FFN_CASE,
    FFN_GOAL,
    FFN_SOURCE_ID,
    GQA_CASE,
    GQA_GOAL,
    GQA_SOURCE_ID,
    WORKSPACE_CASES,
    bert_nsp_example,
    cross_attention_example,
    cross_public_excerpt,
    ffn_public_excerpt,
    ffn_sharing_example,
    gqa_public_excerpt,
    gqa_sharing_example,
)

DIRECTORY = Path(".local/agent_p2/task-loop")
SCOPE = "task-agent-p2-diagram-tool-loop"
PROTOCOL = "diagram-task-loop-v26-offline"
MAX_CALLS = 34
TASK_CALLS = 17
OUTPUT_CAP = 4096
GATEWAY_OUTPUT_CAP = 2048
GATEWAY_PROTOCOL = "diagram-task-loop-sub2api-low-v2"
KV_PROBE_SCOPE = "task-agent-p2-kv-node-edge-probe"
SAVED_REVIEW_SCOPE = "task-agent-p2-public-saved-diagram-review"
CONDITION_REVISION_SCOPE = "task-agent-p2-public-condition-revision-review"
CONDITION_REVISION_CALLS = 8
EXTENDED_REVIEW_PHASES = ("source_statements", "whole", "counterexample_audit")
PAIRED_TRANSPORT = {"max_output_tokens": OUTPUT_CAP, "reasoning_effort": "low", "request_timeout_seconds": 60}
OPEN_WHOLE_TRANSPORT = {"max_output_tokens": GATEWAY_OUTPUT_CAP, "reasoning_effort": "none"}
OPEN_WHOLE_CONTINUATION_TRANSPORT = OPEN_WHOLE_TRANSPORT | {"max_output_tokens": OUTPUT_CAP}
OPEN_FLOW_NODE_TRANSPORT = PAIRED_TRANSPORT | {"reasoning_effort": "none"}
FLOW_RESUME_NODE_TIMEOUT = 90
WORKSPACE_PROFILE = "workspace-public-diagram-v1"
WORKSPACE_CALLS = 12
ACCEPTED_COVERAGE_POLICY_HASHES = {
    # Historical positive coverage verdicts remain bound to their original review.
    "3a51ddcf80bbe230efe2904fbc5625a8fb9e4b42e152c84478c8840bf3419c43",
    "1e37271d4a5d996a9bf91b1eacea2dbfe79572880848987176e37089f7f856f9",
    hashlib.sha256(EVIDENCE_COVERAGE_POLICY.encode()).hexdigest(),
}


class OpenWholeReviewAdapter(DiagnosticAdapter):
    def _output_budget(self, native):
        if self.config.max_output_tokens == GATEWAY_OUTPUT_CAP:
            return ProductBudgetAdapter._output_budget(self, native)
        return super()._output_budget(native)

@dataclass(frozen=True)
class WorkspaceDiagram:
    goal: str
    source_id: str
    kind: str
    mock_spec: Callable[[KnowledgeStore], MechanismSpec]
    checks: tuple[str, ...]
    excerpt: Callable[[KnowledgeStore], str] | None = None


WORKSPACE_DIAGRAMS = {
    BERT_CASE: WorkspaceDiagram(BERT_GOAL, BERT_SOURCE_ID, "comparison", bert_nsp_example, (
        "True next sentence and random corpus sentence are distinct options, each with a 50% rate.",
        "The comparison is limited to the paper's sampling description.",
    )),
    FFN_CASE: WorkspaceDiagram(FFN_GOAL, FFN_SOURCE_ID, "comparison", ffn_sharing_example, (
        "Different positions within a layer use the same FFN parameters.",
        "Different layers have independent FFN parameters.",
    )),
    GQA_CASE: WorkspaceDiagram(GQA_GOAL, GQA_SOURCE_ID, "comparison", gqa_sharing_example, (
        "Eight query heads in every case. MHA uses eight K and eight V heads, MQA uses one of each.",
        "GQA has two K and two V heads. Each group of four queries shares one K head and one V head.",
        "Counts describe head architecture in the example. No training, quality or latency claims.",
    ), gqa_public_excerpt),
    CROSS_CASE: WorkspaceDiagram(CROSS_GOAL, CROSS_SOURCE_ID, "flow", cross_attention_example, (
        "Query comes from the decoder side; keys and values come from the encoder output.",
        "Decoder positions can attend over all positions in the input sequence described by the paper.",
        "Do not depict reverse data flow or transfer the decoder self-attention restriction here.",
    ), cross_public_excerpt),
}


def workspace_diagram_inputs(sources, case_id):
    diagram = WORKSPACE_DIAGRAMS[case_id]
    if case_id == FFN_CASE:
        ffn_public_excerpt(sources)
    case = {"id": case_id, "original_goal": diagram.goal, "original_source_ids": [diagram.source_id]}
    originals = original_inputs(sources, case["original_source_ids"])
    if diagram.excerpt:
        originals[diagram.source_id]["text"] = diagram.excerpt(sources)
    return {"cases": [case], "original_sources": originals}


def load_loop_config(root, sub2api):
    base = load_config(root / "configs/transformer.yaml")
    return apply_chat_model_config(root, base) if sub2api else base


def trial_settings(sub2api, kv_probe, repetitions=None):
    if kv_probe and not sub2api:
        raise ValueError("kv_probe_requires_the_new_gateway")
    runs = (1 if kv_probe else 2) if repetitions is None else repetitions
    if type(runs) is not int or runs not in {1, 2} or (kv_probe and runs != 1) or (not sub2api and runs != 2):
        raise ValueError("unsupported_task_loop_repetition_count")
    return (
        KV_PROBE_SCOPE if kv_probe else SCOPE,
        GATEWAY_PROTOCOL if sub2api else PROTOCOL,
        2 if kv_probe else TASK_CALLS * runs,
        runs,
    )


def indexed_fixture(spec, originals, *, compact_layout=False):
    """MOCK-only source material serialized for the indexed wire contract."""
    value = compact_fixture(spec, originals)
    for key in ["mechanism_id", "schema_version", "revision", "kind"]:
        value.pop(key, None)
    if spec.kind in {"flow", "cache"}:
        stage_ids = {stage.stage_id: i for i, stage in enumerate(spec.stages)}
        node_ids = {node.node_id: i for i, node in enumerate(spec.nodes)}
        value["stages"] = [stage["label"] for stage in value["stages"]]
        value["edges"] = [dict(kind=edge["kind"], label=edge["label"],
            source_node=node_ids[edge["source_node"]], target_node=node_ids[edge["target_node"]],
            source_port=next(i for i, port in enumerate(spec.nodes[node_ids[edge["source_node"]]].outputs)
                             if port.port_id == edge["source_port"]),
            target_port=next(i for i, port in enumerate(spec.nodes[node_ids[edge["target_node"]]].inputs)
                             if port.port_id == edge["target_port"])) for edge in value["edges"]]
        value["nodes"] = [dict(label=node["label"], stage=stage_ids[node["stage_id"]],
            inputs=[port["label"] for port in node["inputs"]],
            outputs=[port["label"] for port in node["outputs"]]) for node in value["nodes"]]
    if compact_layout:
        for key in ["stages", "reading_notes", "quantities"]:
            value.pop(key, None)
        for node in value.get("nodes", []):
            node.pop("stage")
        if spec.kind == "matrix":
            for key in ["row_axis", "column_axis"]:
                value["matrix"][key].pop("text")
    return value


def section_fixture(value, prompt):
    result = {key: value[key] for key in prompt["output_fields"]}
    if prompt["generation_section"] == "nodes":
        def label(field):
            return [field["text"], [item["source"] for item in field["sources"]]]

        result["nodes"] = [dict(label=label(node["label"]),
            inputs=[label(port) for port in node["inputs"]],
            outputs=[label(port) for port in node["outputs"]]) for node in result["nodes"]]
    return result


def prepare(*, case_id="cache-conditions", root=ROOT, sub2api=False, kv_probe=False,
            generation_output=None, extended_review=(), repetitions=None, paired_profile=False,
            open_goal=None, expected_open_inputs_sha256=None, open_kind="comparison"):
    scope, protocol, max_calls, repetitions = trial_settings(sub2api, kv_probe, repetitions)
    if paired_profile and (not sub2api or kv_probe or repetitions != 1 or generation_output not in {None, OUTPUT_CAP}
                           or extended_review):
        raise ValueError("paired_profile_requires_one_fresh_sub2api_trial")
    sources = KnowledgeStore(root / CORPUS)
    prepared = packet(sources)
    if ((case_id == OPEN_CASE) != (open_goal is not None) or (open_goal is not None and not paired_profile)
            or (open_goal is None and open_kind != "comparison")):
        raise ValueError("open_comparison_requires_one_fresh_public_profile")
    if open_goal is not None:
        current = open_workspace_diagram_inputs(root, sources, open_goal, kind=open_kind)
        if expected_open_inputs_sha256 is not None and fingerprint(current) != expected_open_inputs_sha256:
            raise ValueError("public_diagram_preview_changed")
        prepared["model_inputs"].update(current)
        prepared["model_inputs_sha256"] = fingerprint(prepared["model_inputs"])
        prepared["host_review"]["cases"] = [{"id": OPEN_CASE, "checks": [
            "The sources cover all parts of the original question or the workflow stops before generation.",
        ]}]
        prepared["host_review_sha256"] = fingerprint(prepared["host_review"])
    diagram = WORKSPACE_DIAGRAMS.get(case_id)
    if diagram:
        if not paired_profile:
            raise ValueError("diagram_requires_fresh_public_workspace_profile")
        prepared["model_inputs"].update(workspace_diagram_inputs(sources, case_id))
        prepared["model_inputs_sha256"] = fingerprint(prepared["model_inputs"])
        prepared["host_review"]["cases"] = [{"id": case_id, "checks": list(diagram.checks)}]
        prepared["host_review_sha256"] = fingerprint(prepared["host_review"])
    selected_cases(prepared, [case_id])
    config = load_loop_config(root, sub2api)
    destination = dict(provider=config.llm.provider, model=config.llm.model,
        base_url=config.llm.base_url, api_format=config.llm.api_format,
        structured_output=config.structured_output.responses_format)
    expected = (["sub2api-domestic", "deepseek-v4-flash", "https://sub2api.example.invalid", "responses", "json_object"]
                if sub2api else ["deepseek", "deepseek-flash", "https://api.deepseek.com/beta",
                                 "chat_completions", "strict_function"])
    if list(destination.values()) != expected:
        raise ValueError("task_loop_exact_gateway_configuration_required")
    bundle_id = str(uuid4())
    directory = root / DIRECTORY / bundle_id
    packet_path = directory / "packet.json"
    write_json(packet_path, prepared)
    names = ["configs/transformer.yaml", "configs/task-agent-p0.requirements.txt",
             "frontend/task_diagram_workflow.py", "frontend/task_agent_adapter.py",
             "frontend/task_mechanism_tools.py", "frontend/answering.py", "frontend/provider_schedule.py",
             "src/jev_rag/llm/adapter.py", "src/jev_rag/llm/diagnostics.py", "scripts/benchmark_live_task_loop.py",
             "scripts/benchmark_live_task_generation.py", "scripts/benchmark_live_task_agent.py",
             "scripts/prepare_task_product_review.py", "scripts/task_product_cases.py",
             "scripts/task_diagram_preview.py", "scripts/benchmark_live_task_verifier.py"]
    files = [root / name for name in names] + [packet_path]
    files += sorted((root / "src/jev_rag/task_agent").glob("*.py"))
    files += [root / CORPUS / name for name in ["sources.jsonl", "chunks.jsonl", "wiki.json", "index.json"]]
    if sub2api:
        files += [root / ".local/chat-llm.yaml", root / "src/jev_rag/config.py"]
    if open_goal is not None:
        files += [root / "scripts/open_diagram_evidence.py", root / "src/jev_rag/knowledge.py",
                  root / "src/jev_rag/technical_aliases.py"]
        if open_kind == "flow":
            files.append(root / "frontend/workspace_papers.py")
            if any(key.startswith("archive:") for key in current["original_sources"]):
                files += [root / "data/papers.jsonl", root / "data/processed/chunks.jsonl"]
    if generation_output is not None and (not sub2api or generation_output not in {GATEWAY_OUTPUT_CAP, OUTPUT_CAP}):
        raise ValueError("output_override_requires_explicit_sub2api_profile")
    default_cap = OUTPUT_CAP if not sub2api or case_id == "cache-conditions" and not kv_probe else GATEWAY_OUTPUT_CAP
    output_cap = generation_output if generation_output is not None else default_cap
    if paired_profile:
        output_cap = OUTPUT_CAP
    if (set(extended_review) - set(EXTENDED_REVIEW_PHASES)
            or extended_review and (not sub2api or kv_probe or output_cap != OUTPUT_CAP)):
        raise ValueError("extended_review_requires_an_explicit_sub2api_profile")
    profile = dict(model=config.llm.model, structured_output="json_object",
                   reasoning_effort="low", max_output_tokens=output_cap)
    verification_profile = (profile | {"max_output_tokens": GATEWAY_OUTPUT_CAP}
                            if sub2api and not kv_probe and not paired_profile else profile)
    dataflow = open_kind == "flow" or case_id == "cache-conditions" or (diagram and diagram.kind == "flow")
    plan = dict(scope=scope, protocol_version=protocol, bundle_id=bundle_id,
        case_id=case_id, representation="dataflow" if dataflow else "table_or_matrix",
        repetitions=repetitions, max_calls=max_calls, max_output_tokens=output_cap,
        planning_output_tokens=2048, generation_output_tokens=output_cap,
        generation_profile=profile,
        verification_profile=verification_profile,
        extended_review_stages=sorted(set(extended_review)),
        counterexample_audit="three separately bounded one-target requests",
        graph_generation="metadata then validated nodes then edges over fixed endpoint choices",
        final_delivery="host validates current diagram handles and digest; no provider echo",
        source_review_batch="prefer5, at most8 when remaining mandatory-call budget requires it",
        source_review_context="full mechanism and original sources; each unit references its parent field",
        transport_retries=0, max_task_iterations=5, max_calls_per_task=TASK_CALLS, max_repairs=1,
        max_verification_format_repairs=1,
        wall_time_seconds=1200, destination=destination,
        payload=dict(wiki_bodies=False, authored_answers=False,
                     original_source_ids=next(c["original_source_ids"] for c in prepared["model_inputs"]["cases"]
                                             if c["id"] == case_id)),
        acceptance=["Actual Deep Agents graph chooses source reading and diagram specialist tools",
            "Generator receives only goal and approved originals; all checks and one repair share task budget",
            "Every fact and all relation/condition/whole targets supported >=0.75 with evidence reasons",
            "Host accepts final handles only for task-local semantic-checked SVG artifacts",
            "Each planned trial passes; one trial only establishes an integration check; no human GT"],
        stop=["First failed trial, provider failure, drift, cancellation or exhausted bound",
              "One complete content repair and one verification JSON/schema correction per task",
              "All requests share the same call cap; no transport retry or new allocation"],
        estimated_cost_usd=None,
        bindings={str(p.relative_to(root)).replace("\\", "/"): file_hash(p) for p in files})
    if paired_profile:
        plan.update(paired_transport=PAIRED_TRANSPORT, planning_output_tokens=OUTPUT_CAP)
    if open_goal is not None:
        open_scope, cap = (OPEN_FLOW_SCOPE, OPEN_FLOW_CALL_CAP) if open_kind == "flow" else (OPEN_SCOPE, OPEN_CALL_CAP)
        plan.update(scope=open_scope, max_calls=cap, max_calls_per_task=cap,
                    max_repairs=0, max_verification_format_repairs=0,
                    whole_review_transport=OPEN_WHOLE_TRANSPORT,
                    stop=["Stop before generation on inadequate evidence, or on first failure or cancellation."])
        plan["payload"]["public_question"] = prepared["model_inputs"]["cases"][0]["original_goal"]
        if open_kind == "flow":
            plan["node_generation_transport"] = OPEN_FLOW_NODE_TRANSPORT
            plan["flow_source_review_batch_cap"] = PUBLIC_FLOW_MAX_BATCH
    if diagram:
        plan.update(workspace_profile=WORKSPACE_PROFILE, max_calls=WORKSPACE_CALLS,
                    max_calls_per_task=WORKSPACE_CALLS, max_repairs=0, max_verification_format_repairs=0,
                    stop=["Stop on the first failure or request cancellation. No content or transport retries."])
        plan["payload"]["public_question"] = diagram.goal
    if kv_probe:
        if case_id != "cache-conditions" or root.resolve() != ROOT:
            raise ValueError("kv_probe_requires_the_frozen_public_cache_case")
        entry = replay(*SAVED_RUNS[0])
        historical_paths = entry["input_sha256"]
        historical_packet = next(name for name in historical_paths if name.endswith("/packet.json"))
        historical_metadata = next(name for name in historical_paths if name.endswith("_metadata_generation-raw.txt"))
        old_packet = json.loads((root / historical_packet).read_text(encoding="utf-8"))
        old_case = selected_cases(old_packet, [case_id])[0]
        new_case = selected_cases(prepared, [case_id])[0]
        if generation_input(old_packet, old_case) != generation_input(prepared, new_case):
            raise ValueError("historical_cache_probe_inputs_changed")
        plan["bindings"].update(historical_paths)
        plan.update(kv_probe=True, metadata_file=historical_metadata, max_calls_per_task=2,
                    max_repairs=0, max_verification_format_repairs=0,
                    acceptance=["Generate nodes, validate ports and source references, then generate edges",
                                "Validate graph integrity and independently check original sources before full tasks"],
                    stop=["First failed stage, provider failure or source drift; zero retries"])
    write_json(directory / "live-plan.json", plan)
    return plan


def require_comparison_trim(original, revised):
    """Allow removing wording from comparison mechanisms while preserving every source reference."""
    expected = original.model_dump()
    if original.kind != "comparison" or len(original.comparisons) != len(revised.comparisons):
        raise ValueError("comparison_trim_requires_original_rows")
    for row, updated in zip(expected["comparisons"], revised.comparisons, strict=True):
        previous = iter(row["mechanism"]["text"])
        if not all(character in previous for character in updated.mechanism.text):
            raise ValueError("comparison_trim_can_only_remove_text")
        row["mechanism"]["text"] = updated.mechanism.text
    if (expected != revised.model_dump() or revised.digest() == original.digest()
            or verification_units(revised).keys() != verification_units(original).keys()):
        raise ValueError("comparison_trim_changed_bound_fields")


def validate_comparison_trim(root, directory, plan, saved):
    bindings = plan["bindings"]
    receipt_path = saved["receipt"]
    original_path = saved["comparison_trim"]
    parent_path = (Path(original_path).parents[1] / "live-plan.json").as_posix()
    packet_path = Path(parent_path).with_name("packet.json").as_posix()
    raw_path = Path(original_path).with_name("trial1-diagram_goal_evidence-raw.txt").as_posix()
    prediction_path = Path(raw_path).with_name("trial1-diagram_goal_evidence-prediction.json").as_posix()
    stage_path = Path(original_path).with_name("trial1-diagram_attempt1-stage.json").as_posix()
    fresh_packet = (directory / "packet.json").relative_to(root).as_posix()
    if (not all(path in bindings for path in (parent_path, packet_path, original_path, raw_path, prediction_path, stage_path))
            or bindings[packet_path] != bindings.get(fresh_packet)
            or saved["goal_evidence_review"]["path"] != raw_path
            or saved["path"] != (directory / "revised-comparison.json").relative_to(root).as_posix()):
        raise ValueError("comparison_trim_requires_bound_source_and_candidate")
    parent = json.loads((root / parent_path).read_bytes())
    prior = json.loads((root / receipt_path).read_bytes())
    calls = prior["calls"]
    if (parent.get("scope") != OPEN_SCOPE or parent.get("workspace_profile") != WORKSPACE_PROFILE
            or parent.get("paired_transport") != PAIRED_TRANSPORT or parent.get("max_calls") != OPEN_CALL_CAP
            or parent.get("saved_candidate") or parent["bindings"].get(packet_path) != bindings[packet_path]
            or parent.get("whole_review_transport") != plan.get("whole_review_transport")
            or parent["payload"] != plan["payload"] or parent["destination"] != plan["destination"]
            or prior.get("plan_binding_sha256") != bindings[parent_path]
            or prior.get("mode") != "LIVE" or prior.get("status") != "failed"
            or prior.get("saved_candidate")
            or Path(receipt_path).stem != f'task-loop-{prior["authorization_id"]}'
            or Path(original_path).parent.name != f'run-{prior["authorization_id"]}'
            or prior.get("used_provider_calls") != len(calls) or len(calls) != saved["prior_calls"]
            or prior.get("closed_unused") != OPEN_CALL_CAP - len(calls)
            or len(calls) < 4 or not all(call["status"] == "completed" for call in calls[:-1])
            or calls[-1].get("task") != "diagram_attempt1_targets1"
            or calls[-1].get("failure_category") != "transport_timeout"
            or calls[-1].get("response_phase") != "waiting_for_headers" or calls[-1].get("status") != "failed"):
        raise ValueError("comparison_trim_requires_original_first_batch_timeout")
    coverage = parse_goal_evidence((root / raw_path).read_text(encoding="utf-8"), allow_legacy=True)
    call = calls[1]
    if (call["task"] != "diagram_goal_evidence" or call["provider_status"] != "completed"
            or call["policy_hash"] != saved["goal_evidence_review"]["policy_hash"]
            or any(call.get(key) != plan["destination"][key] for key in ("provider", "model"))
            or coverage != SemanticPrediction.model_validate_json((root / prediction_path).read_bytes())
            or coverage.checks[0].verdict != "supported" or coverage.checks[0].confidence < .75):
        raise ValueError("comparison_trim_requires_passed_original_preflight")
    old = MechanismSpec.model_validate_json((root / original_path).read_bytes())
    revised = MechanismSpec.model_validate_json((root / saved["path"]).read_bytes())
    stage = json.loads((root / stage_path).read_bytes())["result"]
    if stage["integrity_passed"] is not True or stage["spec_sha256"] != old.digest() or revised.digest() != saved["spec_sha256"]:
        raise ValueError("comparison_trim_candidate_binding_changed")
    require_comparison_trim(old, revised)
    _, remaining = plan_source_resume(len(verification_units(revised)),
        original_review_calls=OPEN_CALL_CAP - len(calls) + 1, completed_batches=0, audit_calls=len(AUDIT_TARGETS))
    return remaining


def flow_resume_paths(parent_id, receipt_id):
    parent = DIRECTORY / str(UUID(parent_id))
    receipt_id = str(UUID(receipt_id))
    attempt = parent / ("run-" + receipt_id)
    return (parent / "live-plan.json", parent / "packet.json",
            Path(f"results/reports/live_study/task-loop-{receipt_id}.json"),
            attempt / "trial1-diagram_goal_evidence-raw.txt",
            attempt / "trial1-diagram_goal_evidence-prediction.json",
            attempt / "trial1-diagram_attempt1_metadata_generation-raw.txt")


def load_flow_resume(root, directory, plan):
    resume = plan["flow_resume"]
    if set(resume) != {"parent_id", "receipt_id"}:
        raise ValueError("flow_resume_requires_original_run")
    paths = flow_resume_paths(resume["parent_id"], resume["receipt_id"])
    for path in paths:
        if (not (root / path).resolve().is_relative_to(root.resolve())
                or plan["bindings"].get(path.as_posix()) != file_hash(root / path)):
            raise ValueError("flow_resume_binding_changed")
    prior_plan = json.loads((root / paths[0]).read_bytes())
    prior = json.loads((root / paths[2]).read_bytes())
    calls = prior["calls"]
    last = calls[-1] if calls else {}
    node_timeout = (last.get("failure_category") == "transport_timeout"
                    and last.get("response_phase") == "waiting_for_headers")
    node_output_limit = (last.get("failure_category") == "output_limit" and last.get("http_status") == 200
                         and last.get("response_phase") == "body_received" and last.get("provider_status") == "incomplete"
                         and last.get("incomplete_reason") == "max_output_tokens"
                         and last.get("output_tokens") == last.get("max_output_tokens") == OUTPUT_CAP)
    if (prior_plan["bundle_id"] != resume["parent_id"] or prior_plan.get("flow_resume") is not None
            or prior_plan["scope"] != OPEN_FLOW_SCOPE or prior_plan["max_calls"] != OPEN_FLOW_CALL_CAP
            or prior_plan["representation"] != "dataflow" or prior_plan["payload"] != plan["payload"]
            or prior_plan["destination"] != plan["destination"]
            or file_hash(directory / "packet.json") != plan["bindings"][paths[1].as_posix()]
            or prior_plan["bindings"].get(paths[1].as_posix()) != plan["bindings"][paths[1].as_posix()]
            or prior["authorization_id"] != resume["receipt_id"]
            or prior["plan_binding_sha256"] != plan["bindings"][paths[0].as_posix()]
            or prior["mode"] != "LIVE" or prior["status"] != "failed" or prior["run_cap"] != OPEN_FLOW_CALL_CAP
            or prior["used_provider_calls"] != len(calls) or prior["closed_unused"] != OPEN_FLOW_CALL_CAP - len(calls)
            or [call["task"] for call in calls] != ["task_planning", "diagram_goal_evidence", "task_planning",
                "diagram_attempt1_metadata_generation", "diagram_attempt1_nodes_generation"]
            or not all(call["status"] == "completed" and call["http_status"] == 200 for call in calls[:-1])
            or any(call.get(key) != plan["destination"][key] for call in calls for key in ("provider", "model"))
            or not (node_timeout or node_output_limit) or last.get("status") != "failed"
            or last.get("request_timeout_seconds") != 60):
        raise ValueError("flow_resume_requires_original_node_timeout_or_output_limit")
    coverage = parse_goal_evidence((root / paths[3]).read_text(encoding="utf-8"))
    if (calls[1]["policy_hash"] not in ACCEPTED_COVERAGE_POLICY_HASHES
            or coverage != SemanticPrediction.model_validate_json((root / paths[4]).read_bytes())
            or coverage.checks[0].verdict != "supported" or coverage.checks[0].confidence < .75):
        raise ValueError("flow_resume_requires_supported_original_evidence")
    raw = (root / paths[5]).read_text(encoding="utf-8")
    metadata = parse_json(raw)
    required_metadata = {"topic", "variant", "conditions", "summary"}
    if (not isinstance(metadata, dict) or set(metadata) - {"reading_notes"} != required_metadata
            or not isinstance(metadata["conditions"], list) or not isinstance(metadata["summary"], list)
            or not 1 <= len(metadata["summary"]) <= 2):
        raise ValueError("flow_resume_metadata_invalid")
    flow_example_notes(metadata)
    return metadata, prior["closed_unused"]


def validate_plan(root, bundle_id):
    directory = root / DIRECTORY / str(UUID(bundle_id))
    plan_path = directory / "live-plan.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    sub2api = plan.get("protocol_version") == GATEWAY_PROTOCOL
    kv_probe = plan.get("kv_probe") is True
    scope, protocol, max_calls, repetitions = trial_settings(sub2api, kv_probe, plan.get("repetitions"))
    task_calls = 2 if kv_probe else TASK_CALLS
    saved = plan.get("saved_candidate")
    flow_resume = plan.get("flow_resume")
    if "flow_source_review_batch_cap" in plan and (plan.get("scope") != OPEN_FLOW_SCOPE
            or plan.get("flow_source_review_batch_cap") != PUBLIC_FLOW_MAX_BATCH):
        raise ValueError("public_flow_source_review_batch_cap_changed")
    node_transport = plan.get("node_generation_transport")
    expected_node_transport = (OPEN_FLOW_NODE_TRANSPORT | {"request_timeout_seconds": FLOW_RESUME_NODE_TIMEOUT}
                               if flow_resume is not None else OPEN_FLOW_NODE_TRANSPORT)
    if node_transport is not None and (plan.get("scope") != OPEN_FLOW_SCOPE or node_transport != expected_node_transport):
        raise ValueError("public_flow_node_transport_changed")
    if flow_resume is not None and (saved is not None or plan.get("scope") != OPEN_FLOW_SCOPE
                                    or plan.get("case_id") != OPEN_CASE or plan.get("repetitions") != 1
                                    or plan.get("node_generation_timeout_seconds") != FLOW_RESUME_NODE_TIMEOUT):
        raise ValueError("flow_resume_requires_public_dataflow")
    if flow_resume is None and "node_generation_timeout_seconds" in plan:
        raise ValueError("node_timeout_requires_bound_flow_resume")
    revision = saved is not None and saved.get("condition_revision") is True
    workspace_resume = saved is not None and saved.get("workspace_review") is True
    comparison_trim = workspace_resume and "comparison_trim" in saved
    pre_transport = workspace_resume and saved.get("whole_not_sent") is True
    output_resume = workspace_resume and "output_limit_receipt" in saved
    source_timeout = plan.get("source_review_timeout_seconds")
    whole_timeout = plan.get("whole_review_timeout_seconds")
    interruption_receipt = (saved.get("output_limit_receipt") if output_resume else
                            saved.get("timeout_receipt") if saved else None)
    if revision:
        source_reviews = saved.get("source_reviews", {})
        if (not sub2api or kv_probe or repetitions != 1 or plan["case_id"] != "cache-conditions"
                or saved.get("path") not in plan["bindings"] or saved.get("receipt") not in plan["bindings"]
                or not isinstance(source_reviews, dict) or len(source_reviews) >= CONDITION_REVISION_CALLS
                or any(item.get("path") not in plan["bindings"] for item in source_reviews.values())
                or (source_reviews and saved.get("timeout_receipt") not in plan["bindings"])
                or plan.get("max_repairs") != 0
                or plan.get("max_verification_format_repairs") != 0
                or plan.get("extended_review_stages") != sorted(EXTENDED_REVIEW_PHASES)
                or plan.get("whole_review_wire") != COMPACT_WHOLE_REVIEW_WIRE
                or plan.get("audit_review_wire") != FOCUSED_AUDIT_REVIEW_WIRE):
            raise ValueError("condition_revision_requires_frozen_candidate_and_full_review")
        scope = CONDITION_REVISION_SCOPE
        max_calls = task_calls = CONDITION_REVISION_CALLS - len(source_reviews)
    elif saved is not None:
        composed = saved.get("composition") is True
        source_reviews = saved.get("source_reviews", {})
        eligible = (*WORKSPACE_DIAGRAMS, OPEN_CASE) if workspace_resume else (
            {"cache-conditions"} if composed else {"norm-comparison", "mask-matrix"})
        if (not sub2api or kv_probe or repetitions != 1
                or plan["case_id"] not in eligible
                or type(saved.get("prior_calls")) is not int
                or not 3 <= saved["prior_calls"] <= TASK_CALLS - (2 if source_reviews else 6)
                or (composed and not source_reviews and saved["prior_calls"] != 3)
                or not isinstance(source_reviews, dict)
                or any(item.get("path") not in plan["bindings"] for item in source_reviews.values())
                or saved.get("path") not in plan["bindings"] or saved.get("receipt") not in plan["bindings"]
                or plan.get("max_repairs") != 0 or plan.get("extended_review_stages") != sorted(EXTENDED_REVIEW_PHASES)):
            raise ValueError("saved_diagram_review_protocol_mismatch")
        scope = SAVED_REVIEW_SCOPE
        max_calls = task_calls = TASK_CALLS - saved["prior_calls"]
        if workspace_resume and (revision or composed or (not source_reviews and source_timeout != 90 and not comparison_trim)
                or any(not re.fullmatch(r"diagram_attempt1_targets[1-9][0-9]*", name) for name in source_reviews)
                or (plan.get("workspace_profile") is not None and (plan["case_id"] != OPEN_CASE or pre_transport
                    or not (output_resume or whole_timeout == 90 or source_timeout == 90)))
                or plan.get("paired_transport") is not None
                or plan.get("audit_review_wire") is not None or plan.get("transport_retries") != 0
                or (pre_transport and (plan["case_id"] != OPEN_CASE or plan.get("whole_review_wire") is not None
                    or saved.get("whole_input_summary") not in plan["bindings"]))
                or (not pre_transport and not comparison_trim and (plan.get("whole_review_wire") != COMPACT_WHOLE_REVIEW_WIRE
                    or interruption_receipt != saved.get("receipt")))):
            raise ValueError("workspace_resume_requires_finished_source_checks_and_bound_whole_timeout")
        if pre_transport:
            max_calls = task_calls = 4
        if comparison_trim:
            if (plan["case_id"] != OPEN_CASE or source_reviews or plan.get("workspace_profile") is not None
                    or interruption_receipt is not None or pre_transport or source_timeout is not None or whole_timeout is not None
                    or plan.get("whole_review_wire") is not None):
                raise ValueError("comparison_trim_requires_all_new_semantic_reviews")
            max_calls = task_calls = validate_comparison_trim(root, directory, plan, saved)
    whole_review_wire = plan.get("whole_review_wire")
    if whole_review_wire is not None and not revision:
        if (whole_review_wire != COMPACT_WHOLE_REVIEW_WIRE or not saved or composed
                or (not source_reviews and source_timeout != 90)
                or interruption_receipt not in plan["bindings"]
                or task_calls < 4 or plan.get("max_verification_format_repairs") != 0):
            raise ValueError("compact_whole_review_requires_bound_saved_timeout")
        max_calls = task_calls = 4
    audit_review_wire = plan.get("audit_review_wire")
    if audit_review_wire is not None and not revision:
        if (audit_review_wire != FOCUSED_AUDIT_REVIEW_WIRE or not saved or composed or whole_review_wire is not None
                or "diagram_attempt1_whole" not in source_reviews
                or saved.get("review_receipt") not in plan["bindings"]
                or plan.get("max_verification_format_repairs") != 0):
            raise ValueError("focused_audit_requires_bound_whole_review")
        remaining = sum(f"diagram_attempt1_counterexample_audit{i}" not in source_reviews
                        for i in range(1, len(AUDIT_TARGETS) + 1))
        if not 1 <= remaining <= task_calls:
            raise ValueError("focused_audit_remaining_reviews_exceed_budget")
        max_calls = task_calls = remaining
    timeout = plan.get("verification_request_timeout_seconds", 60)
    if type(timeout) is not int or (timeout != 60 and (timeout != 90 or not saved
            or not (revision or workspace_resume or saved.get("composition"))
            or saved.get("timeout_receipt") not in plan["bindings"] or not saved.get("source_reviews"))):
        raise ValueError("saved_diagram_request_timeout_not_bound")
    output_cap = plan.get("max_output_tokens") if sub2api else OUTPUT_CAP
    paired_transport = plan.get("paired_transport")
    if paired_transport is not None and (paired_transport != PAIRED_TRANSPORT or not sub2api or kv_probe
            or saved or repetitions != 1 or output_cap != OUTPUT_CAP or plan.get("extended_review_stages")
            or plan.get("planning_output_tokens") != OUTPUT_CAP or timeout != 60):
        raise ValueError("paired_transport_profile_changed")
    if plan.get("workspace_profile") == WORKSPACE_PROFILE:
        if ((paired_transport is None and not workspace_resume)
                or plan["case_id"] not in (*WORKSPACE_CASES, OPEN_CASE) or plan.get("max_repairs") != 0
                or plan.get("max_verification_format_repairs") != 0 or plan.get("transport_retries") != 0):
            raise ValueError("workspace_benchmark_requires_bounded_public_diagram")
        if not workspace_resume:
            max_calls = task_calls = WORKSPACE_CALLS
    if plan["case_id"] == OPEN_CASE:
        public = plan["payload"]
        is_flow = plan.get("scope") == OPEN_FLOW_SCOPE
        if (not workspace_resume and (paired_transport is None or saved)
                or plan.get("workspace_profile") not in {None, WORKSPACE_PROFILE}
                or plan.get("max_repairs") != 0 or plan.get("max_verification_format_repairs") != 0
                or plan.get("transport_retries") != 0 or public.get("wiki_bodies") is not False
                or public.get("authored_answers") is not False or not isinstance(public.get("public_question"), str)
                or not 1 <= len(public["public_question"]) <= 600
                or plan.get("representation", "table_or_matrix") != ("dataflow" if is_flow else "table_or_matrix")
                or is_flow and (plan.get("workspace_profile") != WORKSPACE_PROFILE or workspace_resume)):
            raise ValueError("open_comparison_requires_bounded_public_plan")
        if not workspace_resume:
            scope = OPEN_FLOW_SCOPE if is_flow else OPEN_SCOPE
            max_calls = task_calls = OPEN_FLOW_CALL_CAP if is_flow else OPEN_CALL_CAP
            if flow_resume is not None:
                _, max_calls = load_flow_resume(root, directory, plan)
                task_calls = max_calls
        else:
            coverage = saved.get("goal_evidence_review", {})
            if (coverage.get("path") not in plan["bindings"] or max_calls + saved["prior_calls"] > OPEN_CALL_CAP
                    or coverage.get("policy_hash") not in ACCEPTED_COVERAGE_POLICY_HASHES):
                raise ValueError("saved_open_diagram_goal_evidence_not_bound")
    whole_transport = plan.get("whole_review_transport")
    allowed_whole = (OPEN_WHOLE_TRANSPORT,)
    if output_resume:
        allowed_whole = (OPEN_WHOLE_CONTINUATION_TRANSPORT,)
    elif comparison_trim or source_timeout == 90 or whole_timeout == 90 or not saved and plan.get("workspace_profile") == WORKSPACE_PROFILE:
        allowed_whole += (OPEN_WHOLE_CONTINUATION_TRANSPORT,)
    if ((plan["case_id"] == OPEN_CASE and whole_transport not in allowed_whole)
            or (whole_transport is not None and plan["case_id"] != OPEN_CASE)):
        raise ValueError("open_comparison_whole_review_transport_changed")
    if output_resume:
        if (plan["case_id"] != OPEN_CASE or pre_transport or "timeout_receipt" in saved
                or "whole_review_timeout_seconds" in plan or timeout != 60
                or plan["max_output_tokens"] != OUTPUT_CAP or interruption_receipt not in plan["bindings"]):
            raise ValueError("open_comparison_requires_bound_whole_output_limit")
        prior = json.loads((root / interruption_receipt).read_bytes())
        last = prior["calls"][-1]
        if (prior.get("mode") != "LIVE" or prior.get("status") != "failed"
                or prior.get("used_provider_calls") != saved["prior_calls"]
                or prior.get("closed_unused") != OPEN_CALL_CAP - saved["prior_calls"]
                or last.get("task") != "diagram_attempt1_whole" or last.get("failure_category") != "output_limit"
                or last.get("provider_status") != "incomplete" or last.get("incomplete_reason") != "max_output_tokens"
                or last.get("http_status") != 200 or last.get("request_timeout_seconds") != 60
                or last.get("status") != "failed"
                or any(last.get(key) != value for key, value in OPEN_WHOLE_TRANSPORT.items())
                or any(last.get(key) != plan["destination"][key] for key in ("provider", "model"))):
            raise ValueError("open_comparison_requires_bound_whole_output_limit")
    if "whole_review_timeout_seconds" in plan:
        if (whole_timeout != 90 or not whole_transport or not workspace_resume or pre_transport
                or timeout != 60 or saved.get("timeout_receipt") not in plan["bindings"]):
            raise ValueError("open_comparison_review_timeout_requires_bound_interruption")
        prior = json.loads((root / saved["timeout_receipt"]).read_bytes())
        last = prior["calls"][-1]
        if (prior.get("mode") != "LIVE" or prior.get("status") != "failed"
                or last.get("task") != "diagram_attempt1_whole" or last.get("failure_category") != "transport_timeout"
                or last.get("request_timeout_seconds") != 60 or last.get("status") != "failed"
                or any(last.get(key) != value for key, value in whole_transport.items())
                or any(last.get(key) != plan["destination"][key] for key in ("provider", "model"))):
            raise ValueError("open_comparison_review_timeout_requires_bound_interruption")
    if "source_review_timeout_seconds" in plan:
        if (source_timeout != 90 or plan["case_id"] != OPEN_CASE or not workspace_resume or pre_transport
                or output_resume or "whole_review_timeout_seconds" in plan or timeout != 60
                or plan.get("max_output_tokens") != OUTPUT_CAP or saved.get("timeout_receipt") not in plan["bindings"]):
            raise ValueError("open_comparison_source_timeout_requires_bound_interruption")
        prior = json.loads((root / saved["timeout_receipt"]).read_bytes())
        original_calls = prior["calls"]
        last = original_calls[-1]
        first_review = len(original_calls) - len(source_reviews) - 1
        prefix_names = [f"diagram_attempt1_targets{index}" for index in range(1, len(source_reviews) + 1)]
        summary = saved.get("source_timeout_input_summary")
        if (prior.get("mode") != "LIVE" or prior.get("status") != "failed" or prior.get("saved_candidate")
                or prior.get("used_provider_calls") != len(original_calls) or len(original_calls) != saved["prior_calls"]
                or prior.get("closed_unused") != OPEN_CALL_CAP - saved["prior_calls"]
                or first_review < 3 or not all(call["status"] == "completed" for call in original_calls[:-1])
                or list(source_reviews) != prefix_names
                or [call["task"] for call in original_calls[first_review:-1]] != prefix_names
                or (not source_reviews or summary is not None) and (
                    summary != Path(saved["path"]).with_name(f'trial1-{last["task"]}-input-summary.json').as_posix()
                    or summary not in plan["bindings"])
                or last.get("task") != f"diagram_attempt1_targets{len(source_reviews) + 1}"
                or last.get("failure_category") != "transport_timeout" or last.get("response_phase") != "waiting_for_headers"
                or last.get("status") != "failed" or any(last.get(key) != value for key, value in PAIRED_TRANSPORT.items())
                or any(last.get(key) != plan["destination"][key] for key in ("provider", "model"))):
            raise ValueError("open_comparison_source_timeout_requires_bound_interruption")
        candidate = MechanismSpec.model_validate_json((root / saved["path"]).read_bytes())
        if candidate.digest() != saved["spec_sha256"]:
            raise ValueError("saved_diagram_candidate_changed")
        _, remaining = plan_source_resume(len(verification_units(candidate)),
            original_review_calls=OPEN_CALL_CAP - first_review, completed_batches=len(source_reviews),
            audit_calls=len(AUDIT_TARGETS))
        max_calls = task_calls = remaining
    if source_timeout == 90 or whole_timeout == 90 and whole_transport == OPEN_WHOLE_CONTINUATION_TRANSPORT:
        parent_path = (Path(saved["path"]).parents[1] / "live-plan.json").as_posix()
        parent_digest = plan["bindings"].get(parent_path)
        parent = json.loads((root / parent_path).read_bytes()) if parent_digest else {}
        if (not parent_digest or prior.get("plan_binding_sha256") != parent_digest
                or parent.get("scope") != OPEN_SCOPE or parent.get("workspace_profile") != WORKSPACE_PROFILE
                or parent.get("whole_review_transport") != whole_transport or parent.get("saved_candidate")
                or parent.get("payload") != plan["payload"] or parent.get("destination") != plan["destination"]
                or prior.get("used_provider_calls") != saved["prior_calls"]
                or prior.get("closed_unused") != OPEN_CALL_CAP - saved["prior_calls"]):
            raise ValueError("open_comparison_timeout_requires_bound_original_plan")
    diagram = WORKSPACE_DIAGRAMS.get(plan["case_id"])
    if diagram:
        if ((plan.get("workspace_profile") != WORKSPACE_PROFILE and not workspace_resume)
                or plan["payload"] != {"public_question": diagram.goal, "original_source_ids": [diagram.source_id],
                                       "wiki_bodies": False, "authored_answers": False}):
            raise ValueError("public_workspace_diagram_payload_changed")
    source_review_wire = plan.get("source_review_wire")
    if source_review_wire is not None and (source_review_wire != SOURCE_REVIEW_SIX_WIRE or paired_transport is None
            or not isinstance(plan["payload"].get("public_question"), str)
            or plan["payload"].get("wiki_bodies") is not False or plan["payload"].get("authored_answers") is not False):
        raise ValueError("six_statement_review_requires_fresh_public_pair")
    chain_sha256 = plan.get("documented_calls_sha256")
    if chain_sha256 is not None and (paired_transport is None or plan["case_id"] != "cache-conditions"
            or not isinstance(chain_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", chain_sha256)):
        raise ValueError("documented_call_chain_not_bound_to_paired_dataflow")
    profile = dict(model="deepseek-v4-flash" if sub2api else "deepseek-flash",
                   structured_output="json_object", reasoning_effort="low",
                   max_output_tokens=output_cap)
    verification_profile = (profile | {"max_output_tokens": GATEWAY_OUTPUT_CAP}
                            if sub2api and not kv_probe and paired_transport is None else profile)
    extended = plan.get("extended_review_stages", [])
    if (plan.get("bundle_id") != str(UUID(bundle_id)) or plan.get("scope") != scope
            or plan.get("protocol_version") != protocol or plan.get("max_calls") != max_calls
            or plan.get("repetitions") != repetitions
            or plan.get("max_calls_per_task") != task_calls
            or output_cap not in {2048, 4096} or plan.get("max_output_tokens") != output_cap
            or plan.get("generation_output_tokens") != output_cap
            or not isinstance(extended, list)
            or any(stage not in EXTENDED_REVIEW_PHASES for stage in extended)
            or extended and (not sub2api or kv_probe or output_cap != OUTPUT_CAP)
            or plan.get("generation_profile") != profile
            or plan.get("verification_profile") != verification_profile):
        raise ValueError("task_loop_protocol_mismatch")
    for name, digest in plan["bindings"].items():
        if file_hash(root / name) != digest:
            raise ValueError("frozen_candidate_binding_changed")
    return directory, plan_path, plan


def require_open_review_capacity(root, plan):
    """Count prior paid follow-ups from the same original run before any new call."""
    if resume := plan.get("flow_resume"):
        for path in (root / "results/reports/live_study").glob("task-loop-*.json"):
            receipt = json.loads(path.read_bytes())
            if receipt.get("mode") == "LIVE" and receipt.get("flow_resume", {}).get("receipt_id") == resume["receipt_id"]:
                raise ValueError("flow_resume_original_already_followed_up")
        return
    saved = plan.get("saved_candidate")
    if plan["case_id"] != OPEN_CASE or saved is None:
        return
    spent = saved["prior_calls"]
    for path in (root / "results/reports/live_study").glob("task-loop-*.json"):
        receipt = json.loads(path.read_bytes())
        previous = receipt.get("saved_candidate") or {}
        if receipt.get("mode") == "LIVE" and previous.get("receipt") == saved["receipt"]:
            spent += receipt["used_provider_calls"]
    if spent + plan["max_calls"] > OPEN_CALL_CAP:
        raise ValueError("open_comparison_followup_budget_exhausted")


def run(*, bundle_id, root=ROOT, mock=False, confirm_live=False, authorization_id=None,
        mock_id=None, cancel_event=None, mock_missing_evidence=False, on_progress=None, workspace_run=False):
    if not mock and (not confirm_live or authorization_id is None):
        raise ValueError("benchmark-live_confirmation_and_exact_authorization_required")
    if mock and (confirm_live or authorization_id or workspace_run):
        raise ValueError("MOCK_and_LIVE_cannot_be_mixed")
    if mock_id is not None and not mock:
        raise ValueError("mock_receipt_id_requires_mock")
    directory, plan_path, plan = validate_plan(root, bundle_id)
    if mock_missing_evidence and (not mock or plan["case_id"] != OPEN_CASE):
        raise ValueError("evidence_fixture_requires_open_question_mock")
    if (workspace_run or plan.get("workspace_profile") == WORKSPACE_PROFILE) and cancel_event is None:
        raise ValueError("workspace_plan_requires_browser_submission")
    permit = None
    if not mock:
        permit = validate_candidate_grant(root=root, plan_path=plan_path,
            authorization_id=authorization_id, expected_scope=plan["scope"], expected_max_calls=plan["max_calls"],
            expected_max_output_tokens=plan["max_output_tokens"], workspace_run=workspace_run)
    import portalocker

    lease = root / ".local/agent_tasks/candidate-live.lock"
    lease.parent.mkdir(parents=True, exist_ok=True)
    from contextlib import nullcontext
    with portalocker.Lock(str(lease), timeout=0, flags=portalocker.LOCK_EX | portalocker.LOCK_NB):
        with authorization_lock(root, authorization_id) if permit else nullcontext():
            if permit:
                require_open_review_capacity(root, plan)
                permit = validate_candidate_grant(root=root, plan_path=plan_path,
                    authorization_id=authorization_id, expected_scope=plan["scope"], expected_max_calls=plan["max_calls"],
                    expected_max_output_tokens=plan["max_output_tokens"], workspace_run=workspace_run)
            return execute(root, directory, plan, permit, mock_id=mock_id, cancel_event=cancel_event,
                           mock_missing_evidence=mock_missing_evidence, on_progress=on_progress)


def execute(root, directory, plan, permit, *, mock_id=None, cancel_event=None, mock_missing_evidence=False,
            on_progress=None):
    import httpx
    from langgraph.checkpoint.sqlite import SqliteSaver

    mode = "LIVE" if permit else "MOCK"
    uid = permit.authorization_id if permit else "MOCK-" + str(UUID(mock_id) if mock_id else uuid4())
    output = directory / ("run-" + uid)
    output.mkdir(exist_ok=False)
    receipt_path = (root / "results/reports/live_study" / ("task-loop-" + uid + ".json")
                    if permit else output / "receipt.json")
    max_calls = plan["max_calls"]
    kv_probe = plan.get("kv_probe") is True
    sub2api = plan["protocol_version"] == GATEWAY_PROTOCOL
    receipt = dict(type="KV_NODE_EDGE_PROBE" if kv_probe else "DIAGRAM_TASK_LOOP_ACCEPTANCE", mode=mode, status="started",
        authorization_id=permit.authorization_id if permit else None,
        authorization_sha256=permit.authorization_sha256 if permit else None,
        plan_binding_sha256=file_hash(directory / "live-plan.json"), run_cap=max_calls,
        used_provider_calls=0, mock_transport_calls=0, trials=[], calls=[],
        human_attested=False, ground_truth_release=False, estimated_cost_usd=None)
    receipt["verification_profile"] = plan["verification_profile"]
    if permit and permit.workspace_run:
        receipt["execution_origin"] = "local_public_workbench"
    receipt["generation_profile"] = plan["generation_profile"]
    flow_resume = plan.get("flow_resume")
    node_transport = plan.get("node_generation_transport")
    if node_transport is None and flow_resume:
        node_transport = PAIRED_TRANSPORT | {"request_timeout_seconds": plan["node_generation_timeout_seconds"]}
    if node_transport:
        receipt["node_generation_transport"] = node_transport
    if flow_resume:
        receipt["flow_resume"] = flow_resume
        receipt["node_generation_timeout_seconds"] = plan["node_generation_timeout_seconds"]
    whole_review_wire = plan.get("whole_review_wire")
    if whole_review_wire:
        receipt["whole_review_wire"] = whole_review_wire
    audit_review_wire = plan.get("audit_review_wire")
    if audit_review_wire:
        receipt["audit_review_wire"] = audit_review_wire
    paired_transport = plan.get("paired_transport")
    if paired_transport:
        receipt["paired_transport"] = paired_transport
    source_review_wire = plan.get("source_review_wire")
    if source_review_wire:
        receipt["source_review_wire"] = source_review_wire
    extended_review_stages = plan.get("extended_review_stages", [])
    receipt["extended_review_stages"] = extended_review_stages
    write_json(receipt_path, receipt)
    cancel, started = cancel_event if cancel_event is not None else Event(), monotonic()

    def persist(remaining):
        receipt["used_provider_calls" if permit else "mock_transport_calls"] = max_calls - remaining
        write_json(receipt_path, receipt)
        if on_progress is not None:
            on_progress(max_calls - remaining)

    parent = LiveGate(entrypoint="benchmark-live", max_calls=max_calls, on_consume=persist)
    parent._session_closed_event = cancel
    adapters = []
    repo = TaskRepository(output / "tasks.sqlite3")
    artifacts = ArtifactStore(output / "artifacts", repo)
    config = load_loop_config(root, sub2api)
    config.llm.max_output_tokens = 2048
    verification_timeout = plan.get("verification_request_timeout_seconds", 60)
    generation_config = config.llm.model_copy(update={"max_output_tokens": plan["max_output_tokens"],
        "fast_reasoning_effort": plan["verification_profile"]["reasoning_effort"],
        "strong_reasoning_effort": plan["verification_profile"]["reasoning_effort"]})
    if verification_timeout > generation_config.timeout_seconds:
        generation_config.timeout_seconds = verification_timeout
    if paired_transport:
        config.llm = generation_config
    verification_cap = plan["verification_profile"]["max_output_tokens"]
    whole_transport = plan.get("whole_review_transport")
    whole_timeout = plan.get("whole_review_timeout_seconds", 60)
    source_timeout = plan.get("source_review_timeout_seconds")
    resumed_source_part = None
    source_resume_prompt = None
    if source_timeout:
        resume = plan["saved_candidate"]
        resumed_source_part = f'targets{len(resume["source_reviews"]) + 1}'
        if summary := resume.get("source_timeout_input_summary"):
            prompt_sha = json.loads((root / summary).read_bytes())["prompt_sha256"]
            policy_sha = json.loads((root / resume["timeout_receipt"]).read_bytes())["calls"][-1]["policy_hash"]
            source_resume_prompt = (prompt_sha, policy_sha)
    verifier_policy = StructuredOutputPolicy(responses_format="json_object")
    prepared = json.loads((directory / "packet.json").read_text(encoding="utf-8"))
    sources = KnowledgeStore(root / CORPUS)
    case = selected_cases(prepared, [plan["case_id"]])[0]
    originals = generation_input(prepared, case)["original_sources"]
    saved_metadata = None
    if flow_resume:
        saved_metadata, _ = load_flow_resume(root, directory, plan)
        expanded = expand_source_references(saved_metadata, originals)
        for label in (expanded["topic"], expanded["variant"], *expanded["conditions"], *expanded["summary"],
                      *flow_example_notes(expanded)):
            GroundedText.model_validate(label)
    open_question = case["id"] == OPEN_CASE
    open_kind = "flow" if plan["scope"] == OPEN_FLOW_SCOPE else "comparison"
    if open_question:
        recomputed = open_workspace_diagram_inputs(root, sources, plan["payload"]["public_question"], kind=open_kind)
        if (any(prepared["model_inputs"].get(key) != value for key, value in recomputed.items())
                or case["original_source_ids"] != plan["payload"]["original_source_ids"]):
            raise ValueError("open_comparison_evidence_changed")
    diagram = WORKSPACE_DIAGRAMS.get(case["id"])
    if diagram and any(prepared["model_inputs"].get(key) != value
                       for key, value in workspace_diagram_inputs(sources, case["id"]).items()):
        raise ValueError("public_workspace_diagram_evidence_changed")
    kind = diagram.kind if diagram else {
        "norm-comparison": "comparison", "cache-conditions": "cache", "mask-matrix": "matrix",
        OPEN_CASE: open_kind,
    }[case["id"]]
    binding = fingerprint({"case": case, "originals": originals})
    documented_chain = None
    if chain_sha256 := plan.get("documented_calls_sha256"):
        documented_chain = source_call_chain(originals)
        if documented_chain is None or fingerprint(documented_chain) != chain_sha256:
            raise ValueError("documented_call_chain_binding_changed")
        receipt["documented_calls_sha256"] = chain_sha256
        write_json(receipt_path, receipt)
    saved = plan.get("saved_candidate")
    saved_spec = None
    source_reviews = {}
    if saved is not None:
        saved_spec = MechanismSpec.model_validate_json((root / saved["path"]).read_bytes())
        if saved_spec.digest() != saved["spec_sha256"]:
            raise ValueError("saved_diagram_candidate_changed")
        if open_question:
            raw = (root / saved["goal_evidence_review"]["path"]).read_text(encoding="utf-8")
            coverage = parse_goal_evidence(raw, allow_legacy=True).checks[0]
            if coverage.verdict != "supported" or coverage.confidence < .75:
                raise ValueError("saved_open_diagram_goal_evidence_not_supported")
        receipt["saved_candidate"] = saved
        source_reviews = {name: item | {"raw": (root / item["path"]).read_text(encoding="utf-8")}
                          for name, item in saved.get("source_reviews", {}).items()}
        write_json(receipt_path, receipt)
    previous_signal, key = None, ""

    def source_binding():
        if cancel.is_set() or monotonic() - started >= 1200:
            raise ValueError("task_loop_cancelled_or_deadline")
        validate_plan(root, plan["bundle_id"])
        return binding

    def fixture(request):
        source_binding()
        parent.consume()
        body = json.loads(request.content)
        if sub2api:
            prompt = json.loads(body["input"].removeprefix("Return JSON.\n"))
        else:
            prompt = json.loads(next(m["content"] for m in reversed(body["messages"]) if m["role"] == "user"))
        is_planning = "tools" in prompt and "messages" in prompt
        if node_transport and prompt.get("generation_section") == "nodes":
            assert request.extensions["timeout"]["read"] == node_transport["request_timeout_seconds"]
            assert body.get("reasoning") == {"effort": node_transport["reasoning_effort"]}
            assert body["max_output_tokens"] == node_transport["max_output_tokens"]
        elif whole_transport and prompt.get("review_part") == "whole":
            assert body["max_output_tokens"] == whole_transport["max_output_tokens"]
            assert body.get("reasoning") == {"effort": whole_transport["reasoning_effort"]}
            assert request.extensions["timeout"]["read"] == whole_timeout
        elif paired_transport:
            assert body["max_output_tokens"] == paired_transport["max_output_tokens"]
            assert body.get("reasoning") == {"effort": paired_transport["reasoning_effort"]}
        elif sub2api:
            review_part = prompt.get("review_part")
            if source_timeout:
                expected_timeout = source_timeout if review_part == resumed_source_part else 60
                assert request.extensions["timeout"]["read"] == expected_timeout
            phase = "source_statements" if review_part and review_part.startswith("targets") else review_part
            expects_small = is_planning or phase and phase not in extended_review_stages
            expected_cap = GATEWAY_OUTPUT_CAP if expects_small else plan["max_output_tokens"]
            assert body["max_output_tokens"] == expected_cap
            assert body.get("reasoning") == (None if is_planning else {"effort": "low"})
        else:
            assert body["max_tokens"] == (2048 if is_planning else OUTPUT_CAP)
            assert body["thinking"]["type"] == ("disabled" if is_planning else "enabled")
        if "tools" in prompt and "messages" in prompt:
            action = "read_evidence" if not workflow.evidence_read else "build_diagram" if not workflow.build_started else "final"
            value = dict(action=action, artifact_ids=workflow.artifact_ids if action == "final" else [])
        elif prompt.get("check") == "goal_evidence":
            assert "targets" not in prompt
            value = dict(verdict="not_supported" if mock_missing_evidence else "supported",
                         confidence=.95, reason=("MOCK 现有原文没有给出题目要求的具体结果。"
                                                 if mock_missing_evidence else "MOCK evidence coverage"))
        elif "review_part" in prompt:
            value = {"checks": [dict(target=t, verdict="supported", confidence=.9,
                                    reason="MOCK original support fixture") for t in prompt["targets"]]}
            if source_review_wire and prompt["review_part"].startswith("targets"):
                by_chunk = {item["chunk_id"]: item["text"] for item in prompt["original_sources"]}
                units = {unit["target"]: unit["parent"] for unit in prompt["review_units"]}
                for check in value["checks"]:
                    parent_field = prompt["mechanism"]
                    for part in units[check["target"]].split("/")[1:]:
                        parent_field = parent_field[int(part)] if isinstance(parent_field, list) else parent_field[part]
                    span = prompt["source_spans"][parent_field["sources"][0]["source_span"]]
                    original = by_chunk[span["chunk_id"]]
                    quote = span.get("quote")
                    if quote is None:
                        start, end = span["character_range"]
                        quote = original[start:end]
                    check.update(source_chunk_id=span["chunk_id"], source_quote=quote.strip()[:300])
        elif plan["payload"].get("public_sample") == "gpt2-cache-matrix":
            def label(text, alias="s0"):
                return {"text": text, "sources": [{"source": alias}]}

            value = dict(topic=label("MOCK 矩形遮罩"), variant=label("MOCK GPT-2 缓存", "s2"),
                conditions=[label("MOCK 3 个历史位置和 2 个当前位置", "s2")],
                summary=[label("MOCK 第一个查询对应第 4 个键位置，第二个查询对应第 5 个。")],
                matrix=dict(row_axis={"sources": [{"source": "s1"}]},
                    column_axis={"sources": [{"source": "s1"}]},
                    rule=label("MOCK i >= j - ns + nd"),
                    cells=[["visible"] * 4 + ["blocked"], ["visible"] * 5]))
        elif open_question:
            def label(text):
                return {"text": f"MOCK {text}", "sources": [{"source": "s0"}]}

            value = {"topic": label(kind), "variant": label("fixed fixture"),
                     "conditions": [], "summary": [label("mechanism summary")]}
            if kind == "flow":
                value.update(reading_notes=[label("example input 2 becomes output 4 under the fixture rule")], nodes=[
                    {"label": label("read input"), "inputs": [], "outputs": [label("input")]},
                    {"label": label("transform value"), "inputs": [label("input")], "outputs": [label("value")]},
                    {"label": label("return result"), "inputs": [label("value")], "outputs": []},
                ], edges=[
                    {"source_node": index, "source_port": 0, "target_node": index + 1, "target_port": 0,
                     "kind": "data", "label": label(data)}
                    for index, data in enumerate(("input", "value"))
                ])
                value = section_fixture(value, prompt)
            else:
                value["summary"] = [label("comparison summary")]
                value["comparisons"] = [{"name": label("variant"), "mechanism": label("relationship")}]
        else:
            from scripts.task_product_cases import cases
            spec = (diagram.mock_spec(sources) if diagram else
                    next(c["spec"] for c in cases(sources) if c["id"] == case["id"]))
            value = indexed_fixture(spec.model_copy(update={"revision": 1}), originals, compact_layout=True)
            value = section_fixture(value, prompt)
        if sub2api:
            return httpx.Response(200, json={"model": config.llm.model, "status": "completed",
                "output": [{"type": "message", "content": [{"type": "output_text", "text": json.dumps(value)}]}]})
        return mock_json_response(request, value)

    try:
        source_binding()
        if permit:
            from jev_rag.llm.credentials import load_credentials
            key = load_credentials(root, os.environ, config.llm.provider).get_secret_value()
            if current_thread() is main_thread():
                previous_signal = signal.signal(signal.SIGINT, lambda *_: cancel.set())
        for trial in range(plan["repetitions"]):
            task = repo.create(owner_id="task-loop-benchmark", goal=case["original_goal"],
                source_binding=binding, limits=TaskLimits(model_calls=plan["max_calls_per_task"],
                                                         repairs=plan["max_repairs"]), mode=mode)
            if permit:
                gate = CandidateTaskGate(permit=permit, parent=parent, ledger=repo, task=task,
                    source_check=source_binding, cancel_event=cancel, deadline=started + 1200)
                generation_adapter = DiagnosticAdapter(generation_config, api_key=key, gate=gate,
                    structured_policy=verifier_policy, product_request_timeout_seconds=verification_timeout)
                generation_gateway = CandidateTaskGateway(adapter=generation_adapter, ledger=repo, task=task)
                if paired_transport:
                    adapter, gateway = generation_adapter, generation_gateway
                else:
                    adapter = ProductBudgetAdapter(config.llm, api_key=key, gate=gate,
                                                   structured_policy=config.structured_output)
                    gateway = CandidateTaskGateway(adapter=adapter, ledger=repo, task=task)
                if verification_cap == plan["max_output_tokens"]:
                    verifier_adapter, verifier_gateway = generation_adapter, generation_gateway
                else:
                    verifier_adapter = ProductBudgetAdapter(
                        generation_config.model_copy(update={"max_output_tokens": verification_cap}),
                        api_key=key, gate=gate, structured_policy=verifier_policy, product_request_timeout_seconds=60)
                    verifier_gateway = CandidateTaskGateway(adapter=verifier_adapter, ledger=repo, task=task)
            else:
                generation_adapter = DiagnosticAdapter(generation_config, transport=httpx.MockTransport(fixture),
                    structured_policy=verifier_policy, product_request_timeout_seconds=verification_timeout)
                generation_gateway = MockTaskGateway(adapter=generation_adapter, ledger=repo, task=task)
                if paired_transport:
                    adapter, gateway = generation_adapter, generation_gateway
                else:
                    adapter = ProductBudgetAdapter(config.llm, transport=httpx.MockTransport(fixture),
                                                   structured_policy=config.structured_output)
                    gateway = MockTaskGateway(adapter=adapter, ledger=repo, task=task)
                if verification_cap == plan["max_output_tokens"]:
                    verifier_adapter, verifier_gateway = generation_adapter, generation_gateway
                else:
                    verifier_adapter = ProductBudgetAdapter(
                        generation_config.model_copy(update={"max_output_tokens": verification_cap}),
                        transport=httpx.MockTransport(fixture), structured_policy=verifier_policy)
                    verifier_gateway = MockTaskGateway(adapter=verifier_adapter, ledger=repo, task=task)
            adapters.append(adapter)
            if generation_adapter is not adapter:
                adapters.append(generation_adapter)
            if verifier_adapter is not generation_adapter:
                adapters.append(verifier_adapter)

            whole_gateway = None
            if whole_transport:
                effort = whole_transport["reasoning_effort"]
                whole_config = generation_config.model_copy(update={"max_output_tokens": whole_transport["max_output_tokens"],
                    "fast_reasoning_effort": effort, "strong_reasoning_effort": effort,
                    "timeout_seconds": max(whole_timeout, generation_config.timeout_seconds)})
                connection = {"api_key": key, "gate": gate} if permit else {"transport": httpx.MockTransport(fixture)}
                whole_adapter = OpenWholeReviewAdapter(whole_config, **connection, structured_policy=verifier_policy,
                    product_request_timeout_seconds=whole_timeout)
                adapters.append(whole_adapter)
                whole_gateway = (CandidateTaskGateway if permit else MockTaskGateway)(adapter=whole_adapter,
                    ledger=repo, task=task)
            source_resume_gateway = None
            if source_timeout:
                resumed_config = generation_config.model_copy(update={"timeout_seconds": source_timeout})
                connection = {"api_key": key, "gate": gate} if permit else {"transport": httpx.MockTransport(fixture)}
                resumed_adapter = DiagnosticAdapter(resumed_config, **connection, structured_policy=verifier_policy,
                    product_request_timeout_seconds=source_timeout)
                adapters.append(resumed_adapter)
                source_resume_gateway = (CandidateTaskGateway if permit else MockTaskGateway)(adapter=resumed_adapter,
                    ledger=repo, task=task)

            node_gateway = None
            if node_transport:
                effort, node_timeout = node_transport["reasoning_effort"], node_transport["request_timeout_seconds"]
                node_config = generation_config.model_copy(update={"timeout_seconds": node_timeout,
                    "fast_reasoning_effort": effort, "strong_reasoning_effort": effort})
                connection = {"api_key": key, "gate": gate} if permit else {"transport": httpx.MockTransport(fixture)}
                node_adapter = DiagnosticAdapter(node_config, **connection, structured_policy=verifier_policy,
                    product_request_timeout_seconds=node_timeout)
                adapters.append(node_adapter)
                node_gateway = (CandidateTaskGateway if permit else MockTaskGateway)(adapter=node_adapter,
                    ledger=repo, task=task)

            def generate(**kwargs):
                if node_gateway is not None and kwargs["task"] == "diagram_attempt1_nodes_generation":
                    return node_gateway.complete(**kwargs)
                return generation_gateway.complete(**kwargs)

            def record(name, value):
                stem = "trial" + str(trial + 1) + "-" + name
                if isinstance(value, str):
                    (output / (stem + ".txt")).write_text(value, encoding="utf-8")
                else:
                    write_json(output / (stem + ".json"), value)
                if name == "diagram_goal_evidence-prediction":
                    check, = value["checks"]
                    if check["verdict"] != "supported" or check["confidence"] < .75:
                        receipt["goal_evidence"] = value

            def verify(**kwargs):
                name = kwargs["task"]
                phase = ("source_statements" if "_targets" in name else
                         "counterexample_audit" if "_counterexample_audit" in name else "whole")
                if whole_gateway is not None and phase == "whole":
                    return whole_gateway.complete(**kwargs)
                if source_resume_gateway is not None and name == f"diagram_attempt1_{resumed_source_part}":
                    if source_resume_prompt is not None and source_resume_prompt != (
                            hashlib.sha256(kwargs["prompt"].encode()).hexdigest(), kwargs["policy_hash"]):
                        raise ValueError("saved_diagram_source_review_prompt_changed")
                    return source_resume_gateway.complete(**kwargs)
                extended = phase in extended_review_stages
                gateway_for_review = generation_gateway if extended else verifier_gateway
                return gateway_for_review.complete(**kwargs)

            workflow = DiagramWorkflow(repository=repo, task=task, artifacts=artifacts, originals=originals,
                kind=kind, complete=generate, source_binding=source_binding, record=record,
                model=config.llm.model, verification_complete=verify, compact_whole_review=bool(whole_review_wire),
                focused_audit_review=bool(audit_review_wire),
                allow_verification_format_repair=plan["max_verification_format_repairs"] == 1,
                documented_chain=documented_chain, source_review_wire=source_review_wire,
                check_goal_evidence=open_question and saved is None and not flow_resume,
                indexed_whole_review=bool(whole_transport), compact_nodes=bool(node_transport),
                source_review_batch_cap=plan.get("flow_source_review_batch_cap", MAX_BATCH),
                allow_flow_example=open_question and kind == "flow")
            if kv_probe:
                repo.start(task.task_id, task.owner_id, binding)
                parts = parse_json((root / plan["metadata_file"]).read_text(encoding="utf-8"))
                payload = {"original_goal": task.goal, "source_aliases": source_aliases(originals)}
                sections = structure_sections(kind, originals, edge_kinds=("data",),
                                              compact_layout=True, split_graph=True)
                for section, schema in sections:
                    if section != "metadata":
                        value, _ = generate_section(workflow._call, originals, payload, parts, section, schema, "kv_probe")
                        parts.update(value)
                spec = expand_indexed_structure(json.dumps(parts), kind=kind, originals=originals,
                                                original_goal=task.goal, edge_kinds=("data",), compact_layout=True)
                integrity = check_integrity(spec, chunks={item["chunk_id"]: SimpleNamespace(**item)
                    for item in originals}, source_binding=binding)
                record("kv-probe-candidate", spec.model_dump())
                require_wired_nodes(spec)
                if not integrity.passed or not spec.edges:
                    raise ValueError("kv_probe_integrity_failed " + json.dumps(integrity.errors))
                repo.finish(task.task_id, task.owner_id, status="completed")
                receipt["trials"].append({"structural_pass": True, "nodes": len(spec.nodes), "edges": len(spec.edges)})
                continue
            if saved_spec is not None or saved_metadata is not None:
                repo.start(task.task_id, task.owner_id, binding)
                if open_question:
                    record("diagram_goal_evidence-reused-review", flow_resume or saved["goal_evidence_review"])
                if saved_metadata is not None:
                    record("diagram_attempt1_metadata_generation-reused", saved_metadata)
                workflow.read_evidence()
                checked = workflow.build_diagram(saved_candidate=saved_spec, saved_source_reviews=source_reviews,
                                                 saved_metadata=saved_metadata)
                passed = checked.status == "ok" and len(workflow.artifact_ids) == 2 and len(workflow.reviews) == 1
                repo.finish(task.task_id, task.owner_id, status="completed" if passed else "failed")
                receipt["trials"].append(dict(trial=trial + 1, passed=passed, observation=checked.model_dump(),
                    artifacts=artifacts.list(task.task_id, task.owner_id, task.session_id), failures=workflow.failures))
                if not passed:
                    raise ValueError(checked.error_code or "saved_diagram_review_failed")
                continue
            model = DiagramTaskChatModel(adapter=adapter, ledger=repo, task=task, tools=workflow.tools(),
                workflow=workflow, candidate_gateway=gateway if permit else None)
            with closing(sqlite3.connect(output / "checkpoints.sqlite3", check_same_thread=False)) as db:
                runtime = (CandidateRuntime if permit else ProbeRuntime)(model=model,
                    tools=controlled_tools(model), checkpointer=SqliteSaver(db))
                result = runtime.run(source_binding=binding)
            items = artifacts.list(task.task_id, task.owner_id, task.session_id)
            observations = [e for e in repo.events(task.task_id, task.owner_id) if e["kind"] == "tool_observation"]
            passed = (result.status == "completed" and len(workflow.artifact_ids) == 2
                      and len(workflow.reviews) == 1 and all(any(a["artifact_id"] == handle
                          and a["kind"] == "diagram" and not a["stale"] for a in items)
                          for handle in workflow.artifact_ids))
            receipt["trials"].append(dict(trial=trial + 1, passed=passed, task=result.model_dump(),
                observations=observations, artifacts=items, failures=workflow.failures,
                verification_format_repairs_reserved=sum(e["kind"] == "verification_format_repair_reserved"
                    and e["data"].get("revision") == result.revision
                    for e in repo.events(task.task_id, task.owner_id))))
            write_json(receipt_path, receipt)
            if not passed:
                if open_question and workflow.last_result and workflow.last_result.error_code in {
                        "diagram_goal_evidence_insufficient", "diagram_goal_evidence_response_invalid"}:
                    raise ValueError(workflow.last_result.error_code)
                raise ValueError("task_loop_trial_failed")
        receipt["status"] = "pending_AI_source_review" if permit else "MOCK_CONTRACT_PASS_NOT_LIVE"
    except Exception as error:
        receipt.update(status="failed", error_type=type(error).__name__, failure_code=str(error)[:1000])
        repo.interrupt_running()
    finally:
        if previous_signal is not None:
            signal.signal(signal.SIGINT, previous_signal)
        cancel.set()
        receipt.update(calls=sorted([r for adapter in adapters for r in adapter.records],
                                   key=lambda record: record.get("timestamp_utc", "")),
            used_provider_calls=max_calls - parent.remaining if permit else 0,
            closed_unused=parent.remaining, elapsed_seconds=monotonic() - started)
        write_json(receipt_path, receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--case", default="cache-conditions")
    parser.add_argument("--sub2api", action="store_true")
    parser.add_argument("--kv-probe", action="store_true")
    parser.add_argument("--generation-output", "--probe-output", type=int, choices=[GATEWAY_OUTPUT_CAP, OUTPUT_CAP])
    parser.add_argument("--extended-review", action="append", choices=EXTENDED_REVIEW_PHASES, default=[])
    parser.add_argument("--repetitions", type=int, choices=[1, 2])
    parser.add_argument("--bundle-id")
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--open-goal")
    parser.add_argument("--mock-missing-evidence", action="store_true")
    parser.add_argument("--confirm-live", action="store_true")
    parser.add_argument("--authorization-id")
    args = parser.parse_args()
    if args.open_goal is not None and not args.prepare:
        parser.error("--open-goal requires --prepare")
    if args.prepare and args.open_goal is not None:
        if args.mock or args.confirm_live or args.authorization_id or args.bundle_id or args.mock_missing_evidence:
            parser.error("Prepare the exact public question before any execution")
        try:
            result = prepare(case_id=OPEN_CASE, open_goal=args.open_goal, sub2api=True, repetitions=1,
                             paired_profile=True)
        except ValueError as error:
            if str(error) != "no_public_paper_evidence_for_diagram":
                raise
            print(json.dumps({"mode": "DRY_RUN", "status": str(error), "real_provider_calls": 0}))
            return 0
        _, path, _ = validate_plan(ROOT, result["bundle_id"])
        print(json.dumps({"mode": "DRY_RUN", "bundle_id": result["bundle_id"], "plan_sha256": file_hash(path),
                          "original_source_ids": result["payload"]["original_source_ids"],
                          "real_provider_calls": 0}, ensure_ascii=False))
        return 0
    bundle_id = (prepare(case_id=args.case, sub2api=args.sub2api, kv_probe=args.kv_probe,
                         generation_output=args.generation_output, extended_review=args.extended_review,
                         repetitions=args.repetitions)["bundle_id"]
                 if args.prepare else args.bundle_id)
    if not bundle_id:
        raise ValueError("prepare_a_frozen_bundle_first")
    if args.mock or args.confirm_live:
        result = run(bundle_id=bundle_id, mock=args.mock, confirm_live=args.confirm_live,
                     authorization_id=args.authorization_id, mock_missing_evidence=args.mock_missing_evidence)
        print(json.dumps({k: result.get(k) for k in ["status", "mode", "used_provider_calls", "closed_unused", "failure_code"]}
                         | {"bundle_id": bundle_id}))
        return int(result["status"] == "failed")
    _, path, _ = validate_plan(ROOT, bundle_id)
    print(json.dumps(dict(mode="DRY_RUN", bundle_id=bundle_id, real_provider_calls=0,
                          plan_sha256=file_hash(path))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

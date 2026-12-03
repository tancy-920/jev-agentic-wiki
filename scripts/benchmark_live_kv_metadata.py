"""Generate the KV explanation once, keeping the previously checked graph local."""
# ruff: noqa: E402

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID, uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from frontend.answering import CALL_BOUNDARY_AUDIT
from frontend.task_diagram_workflow import generate_section, parse_review, require_wired_nodes
from jev_rag.config import apply_chat_model_config, load_config
from jev_rag.evaluation.live_authorization import authorization_lock
from jev_rag.io import write_json
from jev_rag.llm.adapter import CompatibleAdapter, LiveGate
from jev_rag.llm.credentials import load_credentials
from jev_rag.llm.structured import parse_json
from jev_rag.task_agent.execution_policy import require_live_enabled
from jev_rag.task_agent.generation import (
    expand_indexed_structure,
    source_aliases,
    source_call_chain,
    structure_sections,
)
from jev_rag.task_agent.live_candidate import file_hash, validate_candidate_grant
from jev_rag.task_agent.mechanisms import MechanismSpec, SemanticPrediction, check_integrity
from jev_rag.task_agent.repository import fingerprint
from scripts.benchmark_live_public_qa import DESTINATION
from scripts.benchmark_live_task_generation import generation_input, selected_cases
from scripts.benchmark_live_task_loop import DIRECTORY

SCOPE = "kv-cache-explanation-only"
BOUNDARY_SCOPE = "kv-cache-explanation-boundary-revision"
OUTPUT_CAP = 4096
BUNDLES = ROOT / ".local/agent_p2/kv-metadata"
SAVED = ROOT / DIRECTORY / "89614eb8-2ab2-4626-8766-f0c2c163e2f5"
SAVED_RUN = "0810165a-779c-49b9-b2b2-8246d84a8555"
ORIGINAL_IDS = [
    "hf-transformers-cache-4.57.0:50131d48d593:c2433-4394",
    "hf-transformers-cache-4.57.0:50131d48d593:c4136-6760",
]


def inputs():
    paths = [SAVED / "live-plan.json", SAVED / "packet.json",
             ROOT / "results/reports/live_study" / f"task-loop-{SAVED_RUN}.json",
             *(SAVED / f"run-{SAVED_RUN}" / f"trial1-kv_probe_{part}_generation-raw.txt"
               for part in ("nodes", "edges"))]
    original_plan, packet, receipt = (json.loads(path.read_text(encoding="utf-8")) for path in paths[:3])
    if (receipt["plan_binding_sha256"] != file_hash(paths[0])
            or original_plan["bindings"][paths[1].relative_to(ROOT).as_posix()] != file_hash(paths[1])
            or receipt["status"] != "pending_AI_source_review"
            or not receipt["trials"][0]["structural_pass"]):
        raise ValueError("saved_probe_binding_changed")
    case = selected_cases(packet, ["cache-conditions"])[0]
    if case["original_source_ids"] != ORIGINAL_IDS:
        raise ValueError("kv_public_sources_changed")
    material = generation_input(packet, case)
    graph = parse_json(paths[3].read_text(encoding="utf-8")) | parse_json(paths[4].read_text(encoding="utf-8"))
    if set(graph) != {"nodes", "edges"}:
        raise ValueError("saved_graph_section_changed")
    return paths, material, graph


def documented_inputs(bundle_id, trial_id):
    directory = ROOT / DIRECTORY / str(UUID(bundle_id))
    trial_id = str(UUID(trial_id))
    run = directory / ("run-" + trial_id)
    paths = [directory / "live-plan.json", directory / "packet.json",
             ROOT / "results/reports/live_study" / f"task-loop-{trial_id}.json",
             run / "trial1-diagram_attempt1-documented-call-chain.json", run / "trial1-diagram_attempt1-candidate.json"]
    plan, packet, receipt, graph = [json.loads(path.read_bytes()) for path in paths[:-1]]
    spec = MechanismSpec.model_validate_json(paths[-1].read_bytes())
    material = generation_input(packet, selected_cases(packet, ["cache-conditions"])[0])
    if (receipt["plan_binding_sha256"] != file_hash(paths[0]) or receipt["mode"] != "LIVE"
            or receipt["authorization_id"] != trial_id or not receipt["trials"][0]["passed"]
            or plan["bindings"][paths[1].relative_to(ROOT).as_posix()] != file_hash(paths[1])
            or plan["payload"]["original_source_ids"] != ORIGINAL_IDS
            or plan["payload"]["wiki_bodies"] is not False or plan["payload"]["authored_answers"] is not False
            or [item["chunk_id"] for item in material["original_sources"]] != ORIGINAL_IDS
            or material["original_goal"] != plan["payload"]["public_question"]
            or fingerprint(graph) != plan["documented_calls_sha256"]
            or source_call_chain(material["original_sources"]) != graph
            or not any(artifact["kind"] == "diagram" and artifact["bindings"]["spec_sha256"] == spec.digest()
                       for artifact in receipt["trials"][0]["artifacts"])):
        raise ValueError("kv_documented_graph_binding_changed")
    return paths, material, graph, spec


def load_condition_revision(path, previous):
    if previous is None or not path.resolve().is_relative_to(BUNDLES.resolve()):
        raise ValueError("kv_revision_requires_bound_saved_diagram_and_local_candidate")
    spec = MechanismSpec.model_validate_json(path.read_bytes())
    if spec.model_dump(exclude={"conditions"}) != previous.model_dump(exclude={"conditions"}) or spec == previous:
        raise ValueError("kv_revision_must_change_conditions_only")
    return spec


def prepare(graph_bundle=None, graph_trial=None, revised_conditions=None):
    paths, material, _, previous = (documented_inputs(graph_bundle, graph_trial) if graph_bundle else (*inputs(), None))
    if revised_conditions:
        revised_conditions = revised_conditions.resolve()
        load_condition_revision(revised_conditions, previous)
        paths.append(revised_conditions)
    directory = BUNDLES / str(uuid4())
    names = (".local/chat-llm.yaml", "configs/transformer.yaml", "frontend/task_diagram_workflow.py", "frontend/answering.py",
             "src/jev_rag/llm/adapter.py", "src/jev_rag/task_agent/generation.py",
             "src/jev_rag/task_agent/mechanisms.py")
    files = [Path(__file__), *paths, *(ROOT / name for name in names)]
    plan = {"scope": BOUNDARY_SCOPE if previous else SCOPE, "destination": DESTINATION,
            "case_material_sha256": fingerprint(material),
            "public_source_ids": ORIGINAL_IDS, "max_calls": 2 if previous and not revised_conditions else 1,
            "max_output_tokens": OUTPUT_CAP,
            "transport_retries": 0, "reasoning_effort": "low",
            "bindings": {path.relative_to(ROOT).as_posix(): file_hash(path) for path in files}}
    if previous:
        plan.update(graph_bundle=graph_bundle, graph_trial=graph_trial, previous_spec_sha256=previous.digest())
    if revised_conditions:
        plan["condition_revision"] = revised_conditions.relative_to(ROOT).as_posix()
    path = directory / "live-plan.json"
    write_json(path, plan)
    return path


def run(path, identifier):
    with authorization_lock(ROOT, identifier):
        plan = json.loads(path.read_bytes())
        _, material, graph, previous = (documented_inputs(plan["graph_bundle"], plan["graph_trial"])
                                        if "graph_bundle" in plan else (*inputs(), None))
        revision_path = plan.get("condition_revision")
        maximum = 2 if previous and not revision_path else 1
        permit = validate_candidate_grant(root=ROOT, plan_path=path, authorization_id=identifier,
            expected_scope=BOUNDARY_SCOPE if previous else SCOPE, expected_max_calls=maximum,
            expected_max_output_tokens=OUTPUT_CAP)
        config = apply_chat_model_config(ROOT, load_config(ROOT / "configs/transformer.yaml"))
        if (plan["destination"] != DESTINATION or plan["case_material_sha256"] != fingerprint(material)
                or plan["public_source_ids"] != ORIGINAL_IDS or plan["reasoning_effort"] != "low"
                or config.llm.model_dump(include=set(DESTINATION)) != DESTINATION
                or config.structured_output.responses_format != "json_object"
                or previous and plan["previous_spec_sha256"] != previous.digest()
                or revision_path and revision_path not in plan["bindings"]):
            raise ValueError("kv_explanation_scope_mismatch")
        receipt = ROOT / "results/reports/live_study" / f"kv-metadata-{identifier}.json"
        record = {"type": "KV_METADATA_ONLY", "mode": "LIVE", "status": "started",
                  "authorization_id": identifier, "authorization_sha256": permit.authorization_sha256,
                  "plan_binding_sha256": permit.plan_sha256, "run_cap": maximum, "used_provider_calls": 0,
                  "estimated_cost_usd": None, "human_attested": False, "ground_truth_release": False}
        write_json(receipt, record)

        def reserve(remaining):
            require_live_enabled(ROOT, provider=permit.provider)
            record["used_provider_calls"] = maximum - remaining
            write_json(receipt, record)

        gate = LiveGate(entrypoint="benchmark-live", max_calls=maximum, on_consume=reserve)
        adapter = None
        out = path.parent
        try:
            llm = config.llm.model_copy(update={"max_output_tokens": OUTPUT_CAP, "fast_reasoning_effort": "low",
                                               "timeout_seconds": 60})
            adapter = CompatibleAdapter(llm, gate=gate, structured_policy=config.structured_output,
                api_key=load_credentials(ROOT, os.environ, llm.provider).get_secret_value())
            originals = material["original_sources"]
            goal = material["original_goal"]

            def complete(name, instructions, payload, schema):
                raw = adapter.complete(model=llm.model, tier="fast", task=name, instructions=instructions,
                    prompt=json.dumps(payload, ensure_ascii=False), output_schema=schema,
                    policy_hash=hashlib.sha256(instructions.encode()).hexdigest())
                filename = "boundary-review-raw.txt" if name.endswith("boundary_review") else "metadata-raw.txt"
                (out / filename).write_text(raw, encoding="utf-8")
                return raw

            if revision_path:
                spec = load_condition_revision(ROOT / revision_path, previous)
                record["revision_origin"] = "local_source_review_of_conditions"
            else:
                metadata_schema = dict(structure_sections("cache", originals, edge_kinds=("data",),
                                                         compact_layout=True, split_graph=True))["metadata"]
                metadata, _ = generate_section(complete, originals,
                    {"original_goal": goal, "source_aliases": source_aliases(originals)}, {},
                    "metadata", metadata_schema, "kv_qualified_explanation")
                spec = expand_indexed_structure(json.dumps(metadata | graph), kind="cache", originals=originals,
                    original_goal=goal, edge_kinds=("data",), compact_layout=True)
            require_wired_nodes(spec)
            report = check_integrity(spec, chunks={item["chunk_id"]: SimpleNamespace(**item)
                for item in originals}, source_binding=plan["case_material_sha256"])
            write_json(out / "candidate.json", spec.model_dump())
            if not report.passed:
                raise ValueError("kv_explanation_integrity_failed " + str(report.errors))
            record.update(status="pending_AI_source_review", spec_sha256=spec.digest(),
                          reused_graph_locally=True)
            if previous:
                if spec.nodes != previous.nodes or spec.edges != previous.edges:
                    raise ValueError("kv_metadata_revision_changed_nodes_or_edges")
                audit_explanation(complete, spec, previous, originals, goal, record)
        except Exception as error:
            record.update(status="failed", error_type=type(error).__name__, error_code=str(error)[:500])
        finally:
            record.update(calls=adapter.records if adapter else [], closed_unused=gate.remaining)
            write_json(receipt, record)
        return record


def audit_explanation(complete, spec, previous, originals, goal, record):
    def explanation(candidate):
        return {"topic": candidate.topic.text, "variant": candidate.variant.text,
                "summary": [item.text for item in candidate.summary],
                "conditions": [item.text for item in candidate.conditions]}

    targets = ["explanation_a", "explanation_b"]
    schema = SemanticPrediction.model_json_schema()
    schema["$defs"]["TargetVerdict"]["properties"]["target"] = {"type": "string", "enum": targets}
    raw = complete("kv_metadata_boundary_review",
        "Independently assess each explanation for caller arguments, internal values, and the exact scope of "
        "conditions. Reject any overbroad shape claim. Use one short evidence-based reason per target. "
        "The two verdicts are independent and may be the same. Return JSON directly." + CALL_BOUNDARY_AUDIT,
        {"original_goal": goal, "original_sources": originals,
         "explanations": {targets[0]: explanation(spec), targets[1]: explanation(previous)}}, schema)
    prediction = parse_review(raw, targets)
    checks = {check.target: check for check in prediction.checks}
    revised, prior = (checks[key] for key in targets)
    passed = (revised.verdict == "supported" and revised.confidence >= .75
              and prior.verdict in {"not_supported", "contradicted"} and prior.confidence >= .75)
    record.update(status="boundary_comparison_pass_pending_AI_review" if passed else "boundary_comparison_not_accepted",
                  boundary_review=prediction.model_dump(), previous_spec_sha256=previous.digest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--confirm-live", action="store_true")
    parser.add_argument("--bundle-id", type=UUID)
    parser.add_argument("--authorization-id", type=UUID)
    parser.add_argument("--graph-bundle", type=UUID)
    parser.add_argument("--graph-trial", type=UUID)
    parser.add_argument("--revised-conditions", type=Path)
    args = parser.parse_args()
    if args.prepare:
        if bool(args.graph_bundle) != bool(args.graph_trial):
            parser.error("documented graph revision requires both the bundle and trial")
        path = prepare(str(args.graph_bundle) if args.graph_bundle else None,
                       str(args.graph_trial) if args.graph_trial else None, args.revised_conditions)
        print(json.dumps({"bundle_id": path.parent.name, "plan_sha256": file_hash(path)}))
        return 0
    if not args.bundle_id or not args.authorization_id:
        parser.error("the exact frozen bundle and authorization are required")
    result = run(BUNDLES / str(args.bundle_id) / "live-plan.json", str(args.authorization_id))
    print(json.dumps({key: result.get(key) for key in ("status", "used_provider_calls", "error_code")}))
    return int(result["status"] == "failed")


if __name__ == "__main__":
    raise SystemExit(main())

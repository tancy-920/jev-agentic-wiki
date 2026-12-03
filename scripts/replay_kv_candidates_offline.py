"""Reassemble two saved KV responses and measure review request capacity offline."""
# ruff: noqa: E402

import argparse
import hashlib
import json
import socket
import sys
from math import ceil
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from jev_rag.llm.structured import parse_json
from jev_rag.task_agent.generation import (
    endpoint_choices,
    expand_indexed_structure,
    structure_sections,
)
from jev_rag.task_agent.mechanisms import (
    GLOBAL_TARGETS,
    MechanismSpec,
    compact_review_payload,
    review_payload,
    review_unit_references,
    verification_units,
)
from jev_rag.task_agent.review_budget import MAX_BATCH, plan_review

SAVED_RUNS = (
    ("88be1af4-b25c-448c-8c83-18989994834f", "adf63125-9783-42f1-9c8e-010a129ff3f5"),
    ("b0e88edb-7a13-4740-ada2-76da4520c29d", "beb33d68-26cf-41df-8197-25f17a26f5c3"),
)
TASK_CAP, PLANNING, AUDITS, FORMAT = 17, 2, 3, 1


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replay(bundle_id, run_id):
    bundle = ROOT / ".local/agent_p2/task-loop" / bundle_id
    receipt = ROOT / "results/reports/live_study" / f"task-loop-{run_id}.json"
    plan_file = bundle / "live-plan.json"
    packet_file = bundle / "packet.json"
    plan = json.loads(plan_file.read_text(encoding="utf-8"))
    recorded = json.loads(receipt.read_text(encoding="utf-8"))
    packet_key = packet_file.relative_to(ROOT).as_posix()
    if digest(plan_file) != recorded["plan_binding_sha256"] or digest(packet_file) != plan["bindings"][packet_key]:
        raise ValueError("historical_plan_or_packet_binding_changed")
    inputs = json.loads(packet_file.read_text(encoding="utf-8"))["model_inputs"]
    case = next(case for case in inputs["cases"] if case["id"] == plan["case_id"] == "cache-conditions")
    goal = case["original_goal"]
    originals = [inputs["original_sources"][key] for key in case["original_source_ids"]]

    run = bundle / f"run-{run_id}"
    metadata, graph, candidate = [run / f"trial1-diagram_attempt1{suffix}" for suffix in (
        "_metadata_generation-raw.txt", "_graph_generation-raw.txt", "-candidate.json")]
    saved_metadata = parse_json(metadata.read_text(encoding="utf-8"))
    saved_graph = parse_json(graph.read_text(encoding="utf-8"))
    if set(saved_metadata) & set(saved_graph):
        raise ValueError("historical_wire_sections_overlap")
    wire = saved_metadata | saved_graph
    sections = structure_sections("cache", originals, edge_kinds=("data",), compact_layout=True, split_graph=True)
    if set(wire) != {key for _, schema in sections for key in schema["properties"]}:
        raise ValueError("historical_wire_fields_changed")
    parts = {name: {key: wire[key] for key in schema["properties"]} for name, schema in sections}
    endpoints = endpoint_choices(parts["nodes"]["nodes"], originals)
    for edge in parts["edges"]["edges"]:
        for end, choices in endpoints.items():
            if {"node": edge[f"{end}_node"], "port": edge[f"{end}_port"]} not in choices:
                raise ValueError("historical_endpoint_outside_node_ports")
    assembled = parts["metadata"] | parts["nodes"] | parts["edges"]
    spec = expand_indexed_structure(json.dumps(assembled), kind="cache", originals=originals,
                                   original_goal=goal, edge_kinds=("data",), compact_layout=True)
    if spec != MechanismSpec.model_validate_json(candidate.read_text(encoding="utf-8")):
        raise ValueError("historical_candidate_round_trip_changed")

    review = review_payload(spec, original_goal=goal, chunks={item["chunk_id"]: SimpleNamespace(**item)
                            for item in originals}, source_binding=digest(packet_file))
    units = verification_units(spec)
    targets = list(units)
    remaining = TASK_CAP - PLANNING - len(parts)
    batch = plan_review(len(targets), remaining_calls=remaining, audit_calls=AUDITS, format_available=True)
    batches = []
    for start in range(0, len(targets), batch):
        selected = targets[start:start + batch]
        base = review | {"targets": selected, "review_part": f"targets{len(batches) + 1}"}
        before = compact_review_payload(base | {"review_units": [units[target] for target in selected]})
        after = compact_review_payload(base | {"review_units": review_unit_references(units, selected)})
        for unit in after["review_units"]:
            parent = after["mechanism"]
            for component in unit["parent"].split("/")[1:]:
                parent = parent[int(component)] if isinstance(parent, list) else parent[component]
            citations = [after["source_spans"][ref["source_span"]] for ref in parent["sources"]]
            saved = units[unit["target"]]
            if (unit["text"], parent["text"], citations) != (saved["text"], saved["context"], saved["sources"]):
                raise ValueError("review_context_or_citations_changed")
        batches.append(dict(targets=selected, before_chars=len(json.dumps(before, ensure_ascii=False)),
                            after_chars=len(json.dumps(after, ensure_ascii=False))))

    # A rejection in the first fact batch uses one call before full regeneration.
    repair_remaining = remaining - 1 - len(parts)
    try:
        plan_review(len(targets), remaining_calls=repair_remaining, audit_calls=AUDITS, format_available=True)
    except ValueError as error:
        repair_result = str(error)
    else:
        repair_result = "fits"
    return dict(run_id=run_id, spec_sha256=spec.digest(), section_fields={k: list(v) for k, v in parts.items()},
        nodes=len(spec.nodes), edges=len(spec.edges), conditions=[condition.text for condition in spec.conditions],
        source_targets=len(targets), whole_targets=sorted(GLOBAL_TARGETS), batches=batches,
        estimated_first_attempt=dict(planning=PLANNING, metadata=1, nodes=1, edges=1,
            sentence_review=len(batches), whole=1, counterexample_audits=AUDITS, format_reserve=FORMAT, final=0,
            total=PLANNING + len(parts) + len(batches) + 1 + AUDITS + FORMAT),
        same_size_early_repair=dict(result=repair_result, minimum_total=TASK_CAP - repair_remaining +
                                   ceil(len(targets) / MAX_BATCH) + 1 + AUDITS + FORMAT),
        input_sha256={p.relative_to(ROOT).as_posix(): digest(p) for p in
                      [receipt, plan_file, packet_file, metadata, graph, candidate]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / ".local/agent_p2/offline-repair/kv-replay.json")
    args = parser.parse_args()
    with patch.object(socket.socket, "connect", side_effect=AssertionError("Offline replay forbids network")), \
         patch.object(socket.socket, "connect_ex", side_effect=AssertionError("Offline replay forbids network")):
        report = dict(mode="OFFLINE_HISTORICAL_REPLAY", real_provider_calls=0, live_validation="pending",
                      cases=[replay(*identity) for identity in SAVED_RUNS])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Replayed {len(report['cases'])} historical candidates with zero provider calls: {args.output}")


if __name__ == "__main__":
    main()

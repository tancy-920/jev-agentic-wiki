"""Prepare a local P5 review packet without opening a model transport."""
# ruff: noqa: E402

import json
import sys
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from jev_rag.io import sha256_file, write_json
from jev_rag.knowledge import KnowledgeStore
from jev_rag.task_agent.mechanisms import GLOBAL_TARGETS, MechanismSpec, review_payload
from jev_rag.task_agent.repository import fingerprint
from scripts.task_product_cases import cases

CORPUS = "data/processed/transformer_wiki_v13"
AUTONOMOUS_CASES = {"norm-comparison", "cache-conditions", "mask-matrix"}


def original_inputs(sources, evidence_ids):
    originals = {}
    for key in evidence_ids:
        chunk = sources.chunks[key]
        source = sources.sources[chunk.identity]
        # Scope is the already-used public paper/docs excerpts only.
        if not chunk.identity.startswith(("paper-", "depth-", "hf-transformers-")):
            raise ValueError("autonomous_review_requires_public_originals")
        originals[key] = {"chunk_id": key, "source_sha256": chunk.source_sha256, "text": chunk.text,
                          "title": chunk.title, "locator": chunk.locator,
                          "source_version": source.version}
    return originals


def packet(sources):
    suite = cases(sources)
    selected = [c for c in suite if c["id"] in AUTONOMOUS_CASES]
    evidence_ids = sorted({key for case in selected for key in case["sources"]})
    originals = original_inputs(sources, evidence_ids)
    schema = MechanismSpec.model_json_schema()
    model_inputs = {
        "generation_contract": "Build one versioned source-mapped mechanism for the original goal. "
            "Use only the case's original evidence. Return uncertainty when evidence is insufficient.",
        "cases": [{"id": c["id"], "original_goal": c["question"],
                   "original_source_ids": c["sources"]} for c in selected],
        "original_sources": originals, "candidate_schema": schema,
    }
    host_review = {
        "cases": [{"id": c["id"], "checks": c["criteria"]} for c in selected],
        "bound_fields": ["original_goal", "candidate_sha256", "original_source_sha256", "case_id"],
        "target_coverage": ["every factual target", "relations_and_variants",
                            "conditions_and_coverage", "whole_answer"],
        "minimum_confidence": .75,
        "adjudication": "Preserve contradictions, uncertainty and missing targets. Perform independent "
            "AI source review before presenting concrete proposed verdicts for human confirmation.",
    }
    return {"type": "P5_AUTONOMOUS_REVIEW_INPUTS", "status": "PREPARED_OFFLINE",
            "live_authorized": False, "source_binding": sources.binding(),
            "model_inputs": model_inputs, "model_inputs_sha256": fingerprint(model_inputs),
            "host_review": host_review, "host_review_sha256": fingerprint(host_review),
            "provider_calls": 0, "human_attested": False, "ground_truth_release": False}


def stage_for_review(prepared, case_id, candidate, sources):
    """Bind an actual submitted structure and prepare independently reviewable parts."""
    if prepared != packet(sources):
        raise ValueError("product_review_packet_changed")
    model_inputs = prepared["model_inputs"]
    case = next((item for item in model_inputs["cases"] if item["id"] == case_id), None)
    if case is None:
        raise ValueError("unknown_product_review_case")
    case_sources = {key: sources.chunks[key] for key in case["original_source_ids"]}
    spec = MechanismSpec.model_validate_json(candidate)
    expected_kind = {"norm-comparison": "comparison", "cache-conditions": "cache",
                     "mask-matrix": "matrix"}[case_id]
    if spec.kind != expected_kind or spec.revision != 1:
        raise ValueError("product_candidate_kind_or_revision_invalid")
    review = review_payload(spec, original_goal=case["original_goal"], chunks=case_sources,
                            source_binding=fingerprint({"case": case, "sources": sources.binding()}))
    target_names = sorted(set(review["targets"]) - GLOBAL_TARGETS)
    parts = [
        {"name": f"targets-{i // 12 + 1}", "targets": target_names[i:i + 12]}
        for i in range(0, len(target_names), 12)
    ] + [{"name": "whole", "targets": sorted(GLOBAL_TARGETS)}]
    return {"type": "P5_CANDIDATE_REVIEW", "status": "NEEDS_INDEPENDENT_SEMANTIC_REVIEW",
            "case_id": case_id, "model_inputs_sha256": prepared["model_inputs_sha256"],
            "host_review_sha256": prepared["host_review_sha256"], "review": review, "parts": parts,
            "provider_calls": 0, "live_authorized": False, "semantic_accepted": False,
            "human_attested": False, "ground_truth_release": False}


def main():
    result = packet(KnowledgeStore(ROOT / CORPUS))
    path = ROOT / ".local/agent_p5" / ("review-inputs-" + str(uuid4()) + ".json")
    write_json(path, result)
    print(json.dumps({"path": str(path), "sha256": sha256_file(path),
                      "cases": len(result["model_inputs"]["cases"]), "real_provider_calls": 0}))


if __name__ == "__main__":
    main()

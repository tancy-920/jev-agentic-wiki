"""MOCK finite semantic audit consistency, never model accuracy evidence."""
import json
from itertools import product

import httpx
import pytest

from frontend.answering import application_judge_payload
from frontend.arithmetic_witnesses import arithmetic_witnesses
from frontend.backend import ApplicationLLMDecisions
from frontend.semantic_scope import (
    CHECKS,
    FOCUS_REVIEW,
    compact_whole_answer_payload,
    validate_checks,
)
from jev_rag.agent.contracts import AnswerCoverageRequest, Claim, DecisionRequest, ProviderError
from jev_rag.config import LLMConfig
from jev_rag.llm.adapter import CompatibleAdapter
from jev_rag.llm.policy import ModelPolicy
from jev_rag.schema import Chunk


@pytest.mark.parametrize("wire", ["ordinary", "compact", "premise_spans"])
def test_whole_answer_focus_checks_assertions_inside_one_unit(wire):
    evidence = Chunk(paper_id="MOCK", chunk_id="MOCK-scope", title="MOCK", authors=[], year=2024,
                     text="Enabling the fuse prevents an overload but adds weight.", token_count=10, source_url="")
    claim = Claim(text="The fuse prevents an overload, but it adds weight.", citations=[evidence.chunk_id])
    common = dict(task="citation", query="Only describe the effect on overload.", claim=claim, evidence=[evidence],
                  candidates=["SUPPORTED", "NOT_SUPPORTED", "CONTRADICTED"])
    whole = AnswerCoverageRequest(**common, answer_claims=[claim])
    if wire == "premise_spans":
        config = LLMConfig()
        judge = ApplicationLLMDecisions(CompatibleAdapter(config), ModelPolicy(config), strong_completion=True,
            verification_feedback_enabled=True, verification_evidence_audit=True, verification_premise_spans=True)
        payload = judge.payload_builder([whole])
    else:
        payload = application_judge_payload([whole])
        if wire == "compact":
            payload = compact_whole_answer_payload(payload)
    instructions = payload["questions"]["q0"]["instructions"]
    assert "clauses individually" in FOCUS_REVIEW
    assert FOCUS_REVIEW in instructions["policy"]
    assert payload["state"]["requests"]["q0"]["answer_claims"][0]["text"] == claim.text
    source_only = application_judge_payload([DecisionRequest(**common)])
    assert FOCUS_REVIEW not in source_only["questions"]["q0"]["instructions"]["policy"]


def test_local_arithmetic_witnesses_really_preserve_target_and_aggregate():
    from types import SimpleNamespace

    assert arithmetic_witnesses([SimpleNamespace(text="MOCK definition only")]) == []
    witnesses = arithmetic_witnesses([SimpleNamespace(text="MOCK softmax and total=A*B")])
    assert len(witnesses) == 2
    softmax, product_case = witnesses
    assert softmax["before"][0] == softmax["after"][0]
    assert softmax["before"][1:] != softmax["after"][1:]
    assert softmax["target_weights_equal"]
    assert softmax["target_weight_before"] == pytest.approx(.2)
    assert softmax["target_weight_after"] == pytest.approx(.2)
    assert product_case["before"] != product_case["after"]
    assert product_case["products_equal"]
    assert all(w["provider_calls"] == 0 and not w["acceptance_certified"] for w in witnesses)


@pytest.mark.parametrize("values", list(product([False, True], repeat=3)))
@pytest.mark.parametrize("choice", ["SUPPORTED", "NOT_SUPPORTED", "CONTRADICTED"])
def test_mock_all_finite_combinations(values, choice):
    checks = dict(zip(CHECKS, values, strict=True))
    if choice == "SUPPORTED" and not all(values):
        with pytest.raises(ValueError, match="invalid_semantic"):
            validate_checks(checks, choice)
    else:
        assert validate_checks(checks, choice) == checks


@pytest.mark.parametrize("bad", [None, {}, {**dict.fromkeys(CHECKS, True), "extra": True},
                                   dict.fromkeys(CHECKS, 1), dict.fromkeys(CHECKS, "true")])
def test_mock_missing_or_coerced_checks_rejected(bad):
    with pytest.raises(ValueError):
        validate_checks(bad, "SUPPORTED")


@pytest.mark.parametrize("choice,checks,valid", [
    ("SUPPORTED", dict.fromkeys(CHECKS, True), True),
    ("SUPPORTED", {**dict.fromkeys(CHECKS, True), "change_is_justified": False}, False),
    ("NOT_SUPPORTED", {**dict.fromkeys(CHECKS, True), "aggregation_scope_matches": False}, True),
    ("SUPPORTED", None, False),
])
@pytest.mark.parametrize("whole", [False, True])
def test_mock_real_judge_wire_cannot_accept_inconsistent_checks(choice, checks, valid, whole):
    wires = []

    def handler(request):
        wires.append(json.loads(request.content))
        item = dict(type="choice", choice=choice, confidence=.9,
                    probabilities={k: .9 if k == choice else .05 for k in
                                   ("SUPPORTED", "NOT_SUPPORTED", "CONTRADICTED")},
                    feedback=dict(kind="NONE", answer_quote="", source_quote="", source_chunk_id="", note=""))
        if checks is not None:
            item["semantic_scope_checks"] = checks
        if whole:
            item["requirement_matches"] = {"r0": {"addressed": True, "answer_unit_ids": ["A01"]}}
        return httpx.Response(200, json={"status": "completed", "output": [{
            "type": "message", "content": [{"type": "output_text", "text": json.dumps({"answers": {"q0": item}})}]}]})

    config = LLMConfig(api_format="responses")
    adapter = CompatibleAdapter(config, transport=httpx.MockTransport(handler))
    judge = ApplicationLLMDecisions(adapter, ModelPolicy(config), strong_completion=True,
                                   verification_feedback_enabled=True, semantic_scope_audit=True)
    source = Chunk(paper_id="MOCK", chunk_id="MOCK-c", title="MOCK", authors=[], year=2024,
                   section="MOCK", text="MOCK formula total=A*B", token_count=10, source_url="")
    request = DecisionRequest(task="citation", query="MOCK scope?", claim=Claim(
        text="MOCK per-item value=A*B", citations=[source.chunk_id]), evidence=[source],
        candidates=["SUPPORTED", "NOT_SUPPORTED", "CONTRADICTED"])
    if whole:
        request = AnswerCoverageRequest(task="citation", query=request.query,
            claim=request.claim, answer_claims=[request.claim], evidence=request.evidence, candidates=request.candidates)
    if valid:
        assert judge.decide(request).choice == choice
    else:
        with pytest.raises(ProviderError):
            judge.decide(request)
    assert len(wires) == 1  # no transport retry or additional judge
    props = wires[0]["text"]["format"]["schema"]["properties"]["answers"]["properties"]["q0"]["properties"]
    assert list(props).index("semantic_scope_checks") < list(props).index("choice")
    assert "Several changed operands may compensate" in wires[0]["instructions"]
    assert adapter.records[-1]["semantic_scope_checks"][0]["ground_truth"] is False
    assert adapter.records[-1]["semantic_scope_checks"][0]["validation_passed"] is valid


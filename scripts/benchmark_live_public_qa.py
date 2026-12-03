"""Run one bounded product-graph question on public or synthetic evidence."""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from time import monotonic
from unittest.mock import patch
from uuid import UUID, uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from frontend import backend  # noqa: E402
from frontend.answering import ProductBudgetAdapter  # noqa: E402
from frontend.backend import ChatRequest  # noqa: E402
from jev_rag.config import apply_chat_model_config, load_config  # noqa: E402
from jev_rag.evaluation.live_authorization import authorization_lock  # noqa: E402
from jev_rag.io import write_json  # noqa: E402
from jev_rag.knowledge import KnowledgeStore  # noqa: E402
from jev_rag.llm.adapter import LiveGate  # noqa: E402
from jev_rag.schema import Chunk  # noqa: E402
from jev_rag.task_agent.live_candidate import file_hash, validate_candidate_grant  # noqa: E402
from jev_rag.task_agent.repository import fingerprint  # noqa: E402

SCOPE = "public-source-qa-smoke"
PAIR_SCOPE = "public-diagram-text-pair"
CONDITION_CONTROL_SCOPE = "public-kv-call-condition-control"
CONDITION_CONTROL_WIRE = "shared-question-rules-v1"
SOURCE_ID = "paper-1706.03762:eee8b5a0bcc2:c8934-11426"
SOURCE_PATH = ROOT / "data/processed/transformer_wiki_v13"
QUESTION = "根据 Vaswani 等人 2017 年的 Transformer 论文第 3.2.1 节，缩放点积注意力如何计算分数并得到输出？"
QUESTIONS = {
    "supported": QUESTION,
    "missing": "请根据给定资料给出批量 32 时 A100 单层注意力的实测毫秒数。资料没有该数值就说明无法确定。",
    "conflict": "根据两段同等效力的虚构测量记录，说明试验 S 的延迟能否确定。如果两份记录冲突，请指出冲突，不要选边或取平均。",
}
CALL_CAP = 8
OUTPUT_CAP = 2048
DESTINATION = {"provider": "sub2api-domestic", "base_url": "https://sub2api.example.invalid",
               "api_format": "responses", "model": "deepseek-v4-flash"}


class PublicEvidence:
    def __init__(self, case="supported", *, source_ids=None):
        if source_ids:
            from scripts.prepare_sub2api_public_diagrams import (
                KV_CACHE_PUBLIC_SOURCE,
                KV_CACHE_SOURCE_IDS,
            )

            store = KnowledgeStore(SOURCE_PATH)
            self.chunks = [store.chunks[key] for key in source_ids]
            approved_cache = tuple(source_ids) == KV_CACHE_SOURCE_IDS and all(
                chunk.source_url == KV_CACHE_PUBLIC_SOURCE for chunk in self.chunks)
            public_papers = all(chunk.source_url.startswith(("https://arxiv.org/", "https://proceedings.mlr.press/"))
                                for chunk in self.chunks)
            if not (approved_cache or public_papers):
                raise ValueError("public_pair_requires_registered_public_sources")
            return
        if case == "conflict":
            self.chunks = []
            for report, value in (("A", 10), ("B", 20)):
                text = f"Synthetic record {report}. The same fictional trial S took {value} ms. Protocol, conditions and authority are identical in both records."
                self.chunks.append(Chunk(chunk_id=f"synthetic-trial-{report}", source_id=f"synthetic-trial-{report}",
                    source_kind="synthetic_test", source_sha256=hashlib.sha256(text.encode()).hexdigest(),
                    title=f"Synthetic trial S report {report}", authors=[], year=2026, section="Synthetic measurement",
                    source_url="", locator=f"synthetic-report-{report}", text=text, token_count=len(text.split())))
            return
        chunk = KnowledgeStore(SOURCE_PATH).chunks[SOURCE_ID]
        if chunk.source_url != "https://arxiv.org/abs/1706.03762v7":
            raise ValueError("public_paper_source_changed")
        self.chunks = [chunk]

    def search_plan(self, _queries, original_query, *, top_k):
        return self.search(original_query)[:top_k]

    def search(self, _query):
        return [{"chunk": chunk.model_dump(), "score": 1.0} for chunk in self.chunks]


def paired_inputs(bundle):
    from scripts.benchmark_live_task_generation import generation_input, selected_cases
    from scripts.benchmark_live_task_loop import PAIRED_TRANSPORT, validate_plan
    from scripts.prepare_sub2api_public_diagrams import public_question

    directory, path, task_plan = validate_plan(ROOT, bundle)
    question = task_plan["payload"].get("public_question")
    source_ids = task_plan["payload"]["original_source_ids"]
    profile = task_plan.get("paired_transport")
    if (question != public_question(task_plan["case_id"])
            or task_plan["max_output_tokens"] != (profile or {}).get("max_output_tokens", OUTPUT_CAP)
            or profile not in (None, PAIRED_TRANSPORT)
            or any(task_plan["destination"].get(key) != value for key, value in DESTINATION.items())
            or not 1 <= len(source_ids) <= 3):
        raise ValueError("public_pair_diagram_protocol_mismatch")
    packet_path = directory / "packet.json"
    packet = json.loads(packet_path.read_text(encoding="utf-8"))
    case = selected_cases(packet, [task_plan["case_id"]])[0]
    material = generation_input(packet, case)
    local = PublicEvidence("paired", source_ids=source_ids)
    if (case["original_source_ids"] != source_ids or material["original_goal"] != question
            or any((chunk.chunk_id, chunk.source_sha256, chunk.text) !=
                   (original["chunk_id"], original["source_sha256"], original["text"])
                   for chunk, original in zip(local.chunks, material["original_sources"], strict=True))):
        raise ValueError("public_pair_original_excerpts_changed")
    return question, source_ids, task_plan["max_calls_per_task"], path, packet_path, profile, fingerprint(material)


class PairedTextAdapter(ProductBudgetAdapter):
    """Benchmark-only cap with the normal text graph and adapter behavior."""

    def _output_budget(self, native):
        if native or self.config.provider != DESTINATION["provider"]:
            raise ValueError("paired_text_requires_sub2api_responses")
        return self.config.max_output_tokens, "paired-text-frozen-output-v1"


class CallConditionControlAdapter(PairedTextAdapter):
    """Allow diagnostic transport settings only in the scope-bound control runner."""

    _allowed_request_timeouts = PairedTextAdapter._allowed_request_timeouts | {90}
    _allowed_sub2api_reasoning_efforts = PairedTextAdapter._allowed_sub2api_reasoning_efforts | {"none"}


def run_text(workspace, config, request, gate, retriever, environment, *, profile=None, transport=None,
             call_conditions=False):
    if profile is None:
        if call_conditions:
            raise ValueError("call-condition pilot requires a frozen paired transport profile")
        return backend.run_question(workspace, config, request, gate, retriever, environment)

    from scripts.benchmark_live_task_loop import PAIRED_TRANSPORT

    if profile != PAIRED_TRANSPORT or config.llm.model_dump(include=set(DESTINATION)) != DESTINATION:
        raise ValueError("paired_text_transport_profile_changed")
    config = config.model_copy(deep=True)
    config.llm.fast_reasoning_effort = config.llm.strong_reasoning_effort = profile["reasoning_effort"]
    config.llm.timeout_seconds = profile["request_timeout_seconds"]

    def adapter(shared_config, **kwargs):
        if kwargs.get("gate") is not gate:
            raise ValueError("paired_text_requires_bound_gate")
        shared_config.max_output_tokens = profile["max_output_tokens"]
        return PairedTextAdapter(shared_config, transport=transport, **kwargs)

    with patch.object(backend, "ProductBudgetAdapter", side_effect=adapter):
        return backend.run_question(workspace, config, request, gate, retriever, environment,
                                    product_request_timeout_seconds=profile["request_timeout_seconds"],
                                    **({"verification_call_conditions": True} if call_conditions else {}))


def prepare(case="supported", *, compare_bundle=None, call_conditions=False):
    identifier = str(uuid4())
    path = ROOT / ".local/sub2api-public-qa" / identifier / "live-plan.json"
    config = ROOT / "configs/transformer.yaml"
    bindings = [Path(__file__), ROOT / "frontend/backend.py", ROOT / "frontend/answering.py",
                ROOT / "src/jev_rag/config.py", ROOT / "src/jev_rag/llm/adapter.py", config,
                ROOT / ".local/chat-llm.yaml",
                *(SOURCE_PATH / name for name in ("sources.jsonl", "chunks.jsonl", "wiki.json", "index.json"))]
    if compare_bundle:
        question, source_ids, call_cap, task_plan, packet_path, profile, material_hash = paired_inputs(compare_bundle)
        bindings.extend((task_plan, packet_path, ROOT / "scripts/benchmark_live_task_loop.py",
                         ROOT / "scripts/prepare_sub2api_public_diagrams.py"))
        details = {"scope": PAIR_SCOPE, "case": "paired", "question": question,
                   "source_ids": source_ids, "diagram_bundle": compare_bundle,
                   "diagram_plan_sha256": file_hash(task_plan), "max_calls": call_cap,
                   "paired_transport": profile, "material_sha256": material_hash}
    else:
        details = {"scope": SCOPE, "case": case, "question": QUESTIONS[case], "max_calls": CALL_CAP,
                   "public_source": None if case == "conflict" else SOURCE_ID}
    if call_conditions:
        from scripts.prepare_sub2api_public_diagrams import KV_CACHE_SOURCE_IDS

        if not compare_bundle or not profile or tuple(source_ids) != KV_CACHE_SOURCE_IDS:
            raise ValueError("call-condition pilot requires the frozen public KV case")
        details.update(call_condition_checks=True, max_calls=min(call_cap, 8))
        bindings.append(ROOT / "frontend/semantic_scope.py")
    write_json(path, details | {
        "destination": DESTINATION,
        "max_output_tokens": (details.get("paired_transport") or {}).get("max_output_tokens", OUTPUT_CAP),
        "transport_retries": 0, "bindings": {p.relative_to(ROOT).as_posix(): file_hash(p) for p in bindings}})
    return path


def run(path, identifier):
    with authorization_lock(ROOT, identifier):
        plan = json.loads(path.read_text(encoding="utf-8"))
        config = apply_chat_model_config(ROOT, load_config(ROOT / "configs/transformer.yaml"))
        case = plan["case"]
        profile = None
        call_conditions = plan.get("call_condition_checks", False)
        if case == "paired":
            question, source_ids, call_cap, task_plan, _, profile, material_hash = paired_inputs(plan["diagram_bundle"])
            if (plan["source_ids"] != source_ids or plan["diagram_plan_sha256"] != file_hash(task_plan)
                    or plan.get("paired_transport") != profile or plan.get("material_sha256") != material_hash):
                raise ValueError("public_pair_source_binding_changed")
            scope = PAIR_SCOPE
        else:
            question, source_ids, call_cap, scope = QUESTIONS[case], None, CALL_CAP, SCOPE
            if plan["public_source"] != (None if case == "conflict" else SOURCE_ID):
                raise ValueError("public_paper_scope_changed")
        if call_conditions:
            from scripts.prepare_sub2api_public_diagrams import KV_CACHE_SOURCE_IDS

            if call_conditions is not True or not profile or tuple(source_ids) != KV_CACHE_SOURCE_IDS:
                raise ValueError("call-condition pilot scope mismatch")
            call_cap = min(call_cap, 8)
        permit = validate_candidate_grant(root=ROOT, plan_path=path, authorization_id=identifier,
            expected_scope=scope, expected_max_calls=call_cap,
            expected_max_output_tokens=(profile or {}).get("max_output_tokens", OUTPUT_CAP))
        if (plan["question"] != question
                or plan["destination"] != DESTINATION
                or config.llm.model_dump(include=set(DESTINATION)) != DESTINATION
                or config.structured_output.responses_format != "json_object"
                or config.llm.max_output_tokens != OUTPUT_CAP):
            raise ValueError("public_only_gateway_scope_mismatch")
        retriever = PublicEvidence(case, source_ids=source_ids)
        record = {"type": "PUBLIC_SOURCE_QA_SMOKE", "mode": "LIVE", "status": "started",
                  "authorization_id": permit.authorization_id, "authorization_sha256": permit.authorization_sha256,
                  "plan_binding_sha256": permit.plan_sha256, "used_provider_calls": 0,
                  "run_cap": call_cap, "estimated_cost_usd": None, "human_attested": False}
        if case == "paired":
            record.update(diagram_plan_sha256=plan["diagram_plan_sha256"], paired_transport=profile,
                          material_sha256=plan["material_sha256"])
        if call_conditions:
            record["call_condition_checks"] = True
        receipt = ROOT / "results/reports/live_study" / f"public-qa-{identifier}.json"
        write_json(receipt, record)

        def reserve(remaining):
            from jev_rag.task_agent.execution_policy import require_live_enabled

            require_live_enabled(ROOT, provider=permit.provider)
            record["used_provider_calls"] = call_cap - remaining
            write_json(receipt, record)

        gate = LiveGate(entrypoint="benchmark-live", max_calls=call_cap, on_consume=reserve)
        request = ChatRequest(request_id=UUID(identifier), variant="A", question=question,
                              knowledge_mode="source", temporary=True, hard_conflicting_evidence=case == "conflict")
        started = monotonic()
        try:
            result = run_text(ROOT, config, request, gate, retriever, os.environ, profile=profile,
                              call_conditions=call_conditions)
            write_json(path.parent / "result.json", result)
            record.update(status="closed", product_status=result["status"], calls=result["llm_calls"])
        except Exception as error:
            failure_file = ROOT / "results/live/application/failures" / f"{identifier}.json"
            record.update(status="failed", error_type=type(error).__name__, error_code=str(error)[:500])
            if failure_file.is_file():
                record["calls"] = json.loads(failure_file.read_text(encoding="utf-8"))["llm_calls"]
        finally:
            record["closed_unused"] = gate.remaining
            record["elapsed_seconds"] = monotonic() - started
            write_json(receipt, record)
        return record


def condition_control_inputs(bundle_id, trial_id):
    """Bind one previously observed scope error and its minimal source correction."""
    from scripts.prepare_sub2api_public_diagrams import KV_CACHE_QUESTION, KV_CACHE_SOURCE_IDS

    directory = ROOT / ".local/sub2api-public-qa" / str(UUID(bundle_id))
    plan_path, result_path = directory / "live-plan.json", directory / "result.json"
    receipt_path = ROOT / "results/reports/live_study" / f"public-qa-{UUID(trial_id)}.json"
    plan, result, receipt = [json.loads(p.read_bytes()) for p in (plan_path, result_path, receipt_path)]
    if (plan["scope"] != PAIR_SCOPE or plan["question"] != KV_CACHE_QUESTION or plan["destination"] != DESTINATION
            or tuple(plan["source_ids"]) != KV_CACHE_SOURCE_IDS or receipt["mode"] != "LIVE"
            or receipt["product_status"] != "answered" or receipt["plan_binding_sha256"] != file_hash(plan_path)
            or result["agent"]["query"] != plan["question"]):
        raise ValueError("call_condition_control_requires_original_public_kv_answer")
    before, after = "复用预填充缓存并调用 forward 时", "在自建生成循环中迭代调用 forward 时"
    original, = [claim for claim in result["agent"]["draft_answer"]["claims"]
                 if claim["text"].startswith(before) and "past_kv_length + new_tokens_length" in claim["text"]]
    if set(original["citations"]) != set(KV_CACHE_SOURCE_IDS):
        raise ValueError("call_condition_control_source_citations_changed")
    revised = original | {"text": original["text"].replace(before, after, 1)}
    question = "根据这两段公开缓存文档，解释调用方提供的 attention mask 形状及其适用的调用情形。"
    return (plan_path, result_path, receipt_path), list(KV_CACHE_SOURCE_IDS), question, [original, revised]


def prepare_condition_controls(bundle_id, trial_id, *, after_bundle=None, after_trial=None, disable_thinking=False):
    files, sources, question, cases = condition_control_inputs(bundle_id, trial_id)
    path = ROOT / ".local/sub2api-public-qa" / str(uuid4()) / "live-plan.json"
    extras = ("frontend/backend.py", "frontend/answering.py", "frontend/semantic_scope.py",
              "src/jev_rag/llm/adapter.py", "src/jev_rag/llm/decisions.py", "configs/transformer.yaml", ".local/chat-llm.yaml")
    files = (*files, Path(__file__), *(ROOT / name for name in extras),
             *(SOURCE_PATH / name for name in ("sources.jsonl", "chunks.jsonl", "wiki.json", "index.json")))
    plan = {"scope": CONDITION_CONTROL_SCOPE, "source_ids": sources, "question": question,
        "prior_bundle": bundle_id, "prior_trial": trial_id, "control_sha256": fingerprint(cases),
        "max_calls": 2, "max_output_tokens": 4096, "transport_retries": 0, "destination": DESTINATION,
        "bindings": {p.relative_to(ROOT).as_posix(): file_hash(p) for p in files}}
    if bool(after_bundle) != bool(after_trial) or (disable_thinking and not after_bundle):
        raise ValueError("compact control requires both the truncated bundle and trial")
    if after_bundle:
        prior_plan_path = ROOT / ".local/sub2api-public-qa" / str(UUID(after_bundle)) / "live-plan.json"
        prior_receipt_path = ROOT / "results/reports/live_study" / f"public-qa-{UUID(after_trial)}.json"
        prior_plan, prior_receipt = (json.loads(p.read_bytes()) for p in (prior_plan_path, prior_receipt_path))
        prior_profile = CONDITION_CONTROL_WIRE if disable_thinking else None
        if (any(prior_plan.get(key) != plan[key] for key in ("scope", "source_ids", "question", "control_sha256",
                                                           "destination", "prior_bundle", "prior_trial"))
                or prior_plan.get("wire_profile") != prior_profile
                or (not disable_thinking and not prior_plan.get("timeout_receipt"))
                or prior_plan.get("reasoning_effort", "low") != "low"
                or prior_receipt["mode"] != "LIVE" or prior_receipt["status"] != "failed"
                or prior_receipt["plan_binding_sha256"] != file_hash(prior_plan_path)
                or prior_plan["max_calls"] != 1 or prior_receipt["used_provider_calls"] != 1
                or len(prior_receipt["calls"]) != 1):
            raise ValueError("compact_control_requires_matching_prior_group")
        call = prior_receipt["calls"][0]
        if (call["http_status"] != 200 or call["failure_category"] != "output_limit"
                or call["incomplete_reason"] != "max_output_tokens"
                or call["reasoning_effort"] != "low"
                or call["reasoning_tokens"] != call["output_tokens"]
                or call["output_tokens"] != plan["max_output_tokens"]
                or call["request_timeout_seconds"] != 90):
            raise ValueError("compact_control_requires_prior_reasoning_truncation")
        plan.update(max_calls=1, wire_profile=CONDITION_CONTROL_WIRE,
                    reasoning_effort="none" if disable_thinking else "low",
                    prior_group_receipt=prior_receipt_path.relative_to(ROOT).as_posix())
        plan["bindings"].update({p.relative_to(ROOT).as_posix(): file_hash(p) for p in (prior_plan_path, prior_receipt_path)})
    write_json(path, plan)
    return path


def run_condition_controls(path, identifier):
    from jev_rag.agent.contracts import AnswerCoverageRequest, Claim
    from jev_rag.jev.provider import validate_request
    from jev_rag.llm.credentials import load_credentials
    from jev_rag.llm.policy import ModelPolicy
    from jev_rag.task_agent.execution_policy import require_live_enabled

    with authorization_lock(ROOT, identifier):
        plan = json.loads(path.read_bytes())
        profile = plan.get("wire_profile")
        effort = plan.get("reasoning_effort", "low")
        grouped = profile == CONDITION_CONTROL_WIRE
        if (profile not in (None, CONDITION_CONTROL_WIRE) or plan.get("timeout_receipt")
                or effort not in ({"low", "none"} if grouped else {"low"})):
            raise ValueError("current_call_condition_wire_profile_required")
        maximum, timeout = (1, 90) if grouped else (2, 60)
        if grouped and plan.get("prior_group_receipt") not in plan["bindings"]:
            raise ValueError("prior_group_receipt_not_bound")
        permit = validate_candidate_grant(root=ROOT, plan_path=path, authorization_id=identifier,
            expected_scope=CONDITION_CONTROL_SCOPE, expected_max_calls=maximum, expected_max_output_tokens=4096)
        _, sources, question, cases = condition_control_inputs(plan["prior_bundle"], plan["prior_trial"])
        config = apply_chat_model_config(ROOT, load_config(ROOT / "configs/transformer.yaml"))
        if (plan["source_ids"] != sources or plan["question"] != question or plan["control_sha256"] != fingerprint(cases)
                or plan["destination"] != DESTINATION or config.llm.model_dump(include=set(DESTINATION)) != DESTINATION
                or config.structured_output.responses_format != "json_object"):
            raise ValueError("call_condition_control_binding_changed")
        evidence = PublicEvidence("paired", source_ids=sources).chunks
        receipt = ROOT / "results/reports/live_study" / f"public-qa-{identifier}.json"
        record = {"type": "PUBLIC_KV_CALL_CONDITION_CONTROL", "mode": "LIVE", "status": "started",
                  "authorization_id": identifier, "plan_binding_sha256": permit.plan_sha256,
                  "run_cap": maximum, "used_provider_calls": 0, "checks": [], "estimated_cost_usd": None,
                  "request_timeout_seconds": timeout, "wire_profile": profile, "reasoning_effort": effort,
                  "ground_truth_release": False, "human_attested": False}
        write_json(receipt, record)

        def reserve(remaining):
            require_live_enabled(ROOT, provider=permit.provider)
            record["used_provider_calls"] = maximum - remaining
            write_json(receipt, record)

        gate = LiveGate(entrypoint="benchmark-live", max_calls=maximum, on_consume=reserve)
        adapter = None
        try:
            llm = config.llm.model_copy(update={"max_output_tokens": 4096, "fast_reasoning_effort": effort,
                                               "strong_reasoning_effort": effort, "timeout_seconds": timeout})
            adapter = CallConditionControlAdapter(llm, gate=gate, structured_policy=config.structured_output,
                api_key=load_credentials(ROOT, os.environ, llm.provider).get_secret_value(),
                product_request_timeout_seconds=timeout)
            decisions = backend.ApplicationLLMDecisions(adapter, ModelPolicy(llm), strong_completion=True,
                                                        verification_call_conditions=True)
            claims = [Claim.model_validate(item) for item in cases]
            requests = [AnswerCoverageRequest(query=question, claim=claim, answer_claims=[claim], evidence=evidence,
                                             candidates=["SUPPORTED", "NOT_SUPPORTED", "CONTRADICTED"])
                        for claim in claims]
            batches = [requests] if grouped else [[request] for request in requests]
            for batch in batches:
                predictions = decisions._send([validate_request(request) for request in batch])
                observations = adapter.records[-1]["call_condition_checks"]
                for prediction, item in zip(predictions, observations, strict=True):
                    record["checks"].append({"choice": prediction.choice, "confidence": prediction.confidence,
                                             "findings": item["findings"]})
            negative, positive = record["checks"]
            passed = (negative["choice"] in {"NOT_SUPPORTED", "CONTRADICTED"}
                      and positive["choice"] == "SUPPORTED"
                      and all(row["confidence"] >= .75 and row["findings"] for row in (negative, positive))
                      and any(f["assessment"] != "preserved" for f in negative["findings"]))
            record["status"] = "controls_pass" if passed else "controls_not_accepted"
        except Exception as error:
            record.update(status="failed", error_type=type(error).__name__, error_code=str(error)[:500])
        finally:
            record.update(calls=adapter.records if adapter else [], closed_unused=gate.remaining)
            write_json(receipt, record)
        return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--confirm-live", action="store_true")
    mode.add_argument("--prepare-condition-controls", action="store_true")
    parser.add_argument("--case", choices=QUESTIONS, default="supported")
    parser.add_argument("--compare-bundle", type=UUID)
    parser.add_argument("--call-conditions", action="store_true")
    parser.add_argument("--bundle-id", type=UUID)
    parser.add_argument("--authorization-id", type=UUID)
    parser.add_argument("--prior-text-trial", type=UUID)
    parser.add_argument("--condition-after-bundle", type=UUID)
    parser.add_argument("--condition-after-trial", type=UUID)
    parser.add_argument("--disable-control-thinking", action="store_true")
    args = parser.parse_args()
    if args.prepare_condition_controls:
        if not args.bundle_id or not args.prior_text_trial:
            parser.error("condition controls require the prior text bundle and trial")
        if (bool(args.condition_after_bundle) != bool(args.condition_after_trial)
                or (args.disable_control_thinking and not args.condition_after_bundle)):
            parser.error("control diagnostics require both the truncated bundle and trial")
        path = prepare_condition_controls(str(args.bundle_id), str(args.prior_text_trial),
            after_bundle=str(args.condition_after_bundle) if args.condition_after_bundle else None,
            after_trial=str(args.condition_after_trial) if args.condition_after_trial else None,
            disable_thinking=args.disable_control_thinking)
        print(json.dumps({"bundle_id": path.parent.name, "plan_sha256": file_hash(path)}))
        return 0
    if args.prepare:
        path = prepare(args.case, compare_bundle=str(args.compare_bundle) if args.compare_bundle else None,
                       call_conditions=args.call_conditions)
        print(json.dumps({"bundle_id": path.parent.name, "plan_sha256": file_hash(path)}))
        return 0
    if not args.bundle_id or not args.authorization_id:
        parser.error("the exact frozen bundle and authorization are required")
    path = ROOT / ".local/sub2api-public-qa" / str(args.bundle_id) / "live-plan.json"
    if json.loads(path.read_bytes())["scope"] == CONDITION_CONTROL_SCOPE:
        result = run_condition_controls(path, str(args.authorization_id))
        print(json.dumps({key: result.get(key) for key in ("status", "used_provider_calls", "closed_unused", "error_code")}))
        return int(result["status"] != "controls_pass")
    result = run(path, str(args.authorization_id))
    print(json.dumps({key: result.get(key) for key in
        ("status", "product_status", "used_provider_calls", "closed_unused", "error_code")}))
    return int(result["status"] != "closed")


if __name__ == "__main__":
    raise SystemExit(main())

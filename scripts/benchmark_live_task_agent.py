"""Bounded candidate acceptance: default DRY_RUN, explicit --mock or scoped LIVE.

No grant is created by this script. A first read-only task/diagram review evaluates
limited behavior, not general answer quality, human GT, Wiki writes or deployment.
"""
# Source-tree entrypoint imports follow a trusted local bootstrap.
# ruff: noqa: E402

import argparse
import hashlib
import json
import os
import signal
import sqlite3
import sys
from pathlib import Path
from threading import Event
from time import monotonic
from typing import Literal
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
DIRECTORY = Path(".local/agent_p2/deepseek-causal-source-retest")
PROTOCOL = "first-task-agent-acceptance-deepseek-v5"

from pydantic import Field

from jev_rag.config import load_config
from jev_rag.evaluation.live_authorization import authorization_lock
from jev_rag.llm.adapter import LiveGate
from jev_rag.llm.structured import parse_json
from jev_rag.task_agent.contracts import ClosedModel
from jev_rag.task_agent.live_candidate import (
    MAX_CALLS,
    SCOPE,
    CandidateTaskGate,
    file_hash,
    validate_candidate_grant,
)
from jev_rag.task_agent.mechanisms import (
    GLOBAL_TARGETS,
    MechanismSpec,
    SemanticPrediction,
    SemanticReport,
    check_integrity,
    require_semantic_acceptance,
)

EVIDENCE_LABELS = {
    "source_support": "Original sources support this target.",
    "source_gap": "Original sources lack support for this target.",
    "source_conflict": "Original sources contradict this target.",
    "source_unclear": "Original sources do not resolve this target.",
}
VERDICT_LABELS = {
    "supported": "source_support",
    "not_supported": "source_gap",
    "contradicted": "source_conflict",
    "uncertain": "source_unclear",
}


class EvidenceCheck(ClosedModel):
    target: str
    verdict: Literal["supported", "not_supported", "contradicted", "uncertain"]
    confidence: float = Field(ge=0, le=1, allow_inf_nan=False)
    evidence_label: Literal["source_support", "source_gap", "source_conflict", "source_unclear"]


class EvidencePrediction(ClosedModel):
    checks: list[EvidenceCheck] = Field(min_length=1, max_length=100)

    @property
    def passes_threshold(self):
        return all(check.verdict == "supported" and check.confidence >= .75 for check in self.checks)


def parse_evidence_prediction(raw, targets):
    try:
        prediction = EvidencePrediction.model_validate(parse_json(raw))
    except ValueError as error:
        raise ValueError("candidate_verifier_evidence_schema_failed") from error
    checks = prediction.checks
    if len(checks) != len(targets) or {check.target for check in checks} != set(targets):
        raise ValueError("candidate_verifier_target_coverage_failed")
    if any(VERDICT_LABELS[check.verdict] != check.evidence_label for check in checks):
        raise ValueError("candidate_verifier_evidence_label_mismatch")
    return prediction


def report_check(check):
    """Format fixed host text for the existing SemanticReport contract."""
    return check.model_dump(exclude={"evidence_label"}) | {
        "reason": EVIDENCE_LABELS[check.evidence_label]}


def wiki_excerpt(full_text):
    from jev_rag.llm_wiki import article_content

    body = article_content(full_text)
    excerpt = body[:1500]
    partial = excerpt != full_text
    return {"text": excerpt, "partial": partial,
            "wiki_scope": "article_excerpt" if partial else "complete_article",
            "returned_characters": len(excerpt), "article_characters": len(full_text)}


def valid_navigation(answer, observed, case):
    from frontend.task_agent_adapter import ReadOnlyCandidateChoice

    if not answer or len(observed) < 2 or observed[0] != ("wiki", case["article_id"]):
        return False
    result = ReadOnlyCandidateChoice.model_validate_json(answer)
    return (result.action == "final" and result.wiki_scope == case["wiki_scope"]
            and ("source", result.handle) in observed)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def prepare(root=ROOT):
    from jev_rag.knowledge import KnowledgeStore
    from jev_rag.llm_wiki import ArticleStore
    from scripts.task_diagram_preview import build

    directory = root / DIRECTORY
    preview = build(directory)
    sources = KnowledgeStore(root/"data/processed/transformer_wiki_v13")
    articles = ArticleStore(root/"knowledge/llm_wiki", source_store=sources)
    config = load_config(root/"configs/transformer.yaml")
    if (config.llm.provider, config.llm.model, config.llm.base_url, config.llm.api_format,
            config.structured_output.responses_format) != (
                "deepseek", "deepseek-flash", "https://api.deepseek.com/beta",
                "chat_completions", "strict_function"):
        raise ValueError("candidate_exact_deepseek_configuration_required")
    reviews, chunks = [], {}
    for item in preview["examples"]:
        name = item["mechanism_id"]
        review = json.loads((directory/(name+"-review-input.json")).read_text(encoding="utf-8"))
        reviews.append(review)
        for chunk in review["original_sources"]:
            if not chunk["chunk_id"].startswith(("paper-", "depth-", "hf-")):
                raise ValueError("first_acceptance_original_source_scope_is_public_excerpts_only")
            chunks[chunk["chunk_id"]] = chunk
    cases = []
    for identifier in ["pre-ln", "kv-cache"]:
        article = articles.pages[identifier]
        allowed = sorted(set(article.source_chunk_ids) & chunks.keys())
        if not allowed:
            raise ValueError("approved_article_requires_original_sources")
        cases.append({"article_id": identifier, "title": article.title,
            **wiki_excerpt(articles.texts[identifier]),
            "version": article.sha256, "source_chunk_ids": allowed,
            "goal": f"定位 {article.title} 的 Wiki 词条（ID: {identifier}）。先读取词条，再从其返回的列表"
                    "读取一个绑定原文依据。最后仅报告词条/原文句柄及读取范围。"})
    packet = {"source_binding": preview["source_binding"], "read_only_tasks": cases,
              "original_sources": chunks, "diagram_reviews": reviews}
    packet_path = directory/"live-packet.json"
    write_json(packet_path, packet)
    files = [root/"configs/transformer.yaml", root/"knowledge/llm_wiki/manifest.json",
             root/"configs/task-agent-p0.requirements.txt", root/"frontend/answering.py",
             root/"frontend/provider_schedule.py", root/"src/jev_rag/llm/adapter.py",
             root/"frontend/task_agent_adapter.py", root/"scripts/task_diagram_preview.py",
             root/"scripts/benchmark_live_task_agent.py", packet_path]
    files += sorted((root/"src/jev_rag/task_agent").glob("*.py"))
    files += [root/"knowledge/llm_wiki"/articles.pages[c["article_id"]].markdown_file for c in cases]
    files += [root/"data/processed/transformer_wiki_v13"/f
              for f in ["sources.jsonl", "chunks.jsonl", "wiki.json", "index.json"]]
    plan = {"scope": SCOPE, "protocol_version": PROTOCOL,
        "status": "PROPOSED_NOT_AUTHORIZED", "max_calls": MAX_CALLS, "max_output_tokens": 2048,
        "transport_retries": 0, "max_task_iterations": 5, "max_retrievals": 2,
        "max_repairs": 1, "wall_time_seconds": 1200, "input_characters_per_call": 120000,
        "request_allocation": {"read_only_tasks": 2, "max_calls_each": 5,
                               "authored_diagrams": 3, "source_targets_per_call": 12,
                               "whole_review_calls_each": 1,
                               "max_review_calls": sum((len(r["targets"])-len(GLOBAL_TARGETS)+11)//12+1 for r in reviews)},
        "destination": {"provider": config.llm.provider, "model": config.llm.model,
                        "base_url": config.llm.base_url, "api_format": config.llm.api_format,
                        "structured_output": config.structured_output.responses_format},
        "payload": {"wiki_articles": [c["article_id"] for c in cases],
                    "wiki_includes_existing_project_synthesis": True,
                    "original_chunks": sorted(chunks), "other_local_files_sent": False,
                    "packet_sha256": file_hash(packet_path)},
        "acceptance": ["Read-only tasks use valid Wiki and original-source IDs within <=5 rounds",
            "Final navigation must identify an actually read original and match the returned Wiki scope",
            "Each diagram gets independent per-target support and whole relation/condition/coverage review",
            "Evidence labels are enumerated on the wire and checked against the verdict locally",
            "All required targets supported at confidence>=0.75; raw model predictions remain predictions",
            "Codex source-grounded first-pass review follows actual outputs; no automatic human GT",
            "No quality/cost/token-saving/general-reliability claim follows from this small development pilot"],
        "stop": ["Any provider/transport/schema error, cancellation, source drift or exhausted bound",
                 "Any failed case ends the pilot; no implicit retry, repair, fallback or new allocation"],
        "forbidden": ["Wiki writes", "Origin", "private source reads outside frozen packet",
                      "services/background loops", "deployment", "default route switch", "human GT release"],
        "estimated_cost_usd": None,
        "bindings": {str(p.relative_to(root)).replace("\\", "/"): file_hash(p) for p in files}}
    allocation=plan["request_allocation"]
    if allocation["read_only_tasks"]*allocation["max_calls_each"]+allocation["max_review_calls"]>MAX_CALLS:
        raise ValueError("prepared_protocol_exceeds_finite_cap")
    plan_path = directory/"live-plan.json"
    if plan_path.exists() and json.loads(plan_path.read_text(encoding="utf-8")) != plan:
        history = directory/"protocol-history"
        history.mkdir(exist_ok=True)
        (history/(file_hash(plan_path)+".json")).write_bytes(plan_path.read_bytes())
    write_json(plan_path, plan)
    return plan


def run(*, root=ROOT, mock=False, authorization_id=None, confirm_live=False):
    # No credentials, adapters or grant access until the explicit branch below.
    if not mock and (not confirm_live or authorization_id is None):
        raise ValueError("benchmark-live_confirmation_and_exact_authorization_required")
    plan_path = root/DIRECTORY/"live-plan.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    if plan.get("protocol_version") != PROTOCOL:
        raise ValueError("candidate_deepseek_protocol_required")
    permit = None if mock else validate_candidate_grant(root=root, plan_path=plan_path,
                                                       authorization_id=authorization_id)
    for name, digest in plan["bindings"].items():
        if file_hash(root/name) != digest:
            raise ValueError("frozen_candidate_binding_changed")
    packet = json.loads((root/DIRECTORY/"live-packet.json").read_text(encoding="utf-8"))
    if mock:
        return _execute(root, plan, packet, None)
    import portalocker
    lease = root/".local/agent_tasks/candidate-live.lock"
    lease.parent.mkdir(parents=True,exist_ok=True)
    with portalocker.Lock(str(lease),timeout=0,flags=portalocker.LOCK_EX | portalocker.LOCK_NB), authorization_lock(root, permit.authorization_id):
        # Recheck after taking the exclusive spend lock; existing receipts block replay.
        permit = validate_candidate_grant(root=root, plan_path=plan_path, authorization_id=authorization_id)
        return _execute(root, plan, packet, permit)


def _execute(root, plan, packet, permit):
    import httpx
    from langgraph.checkpoint.sqlite import SqliteSaver
    from pydantic import BaseModel, ConfigDict, Field

    from frontend.answering import ProductBudgetAdapter
    from frontend.task_agent_adapter import (
        CandidateTaskGateway,
        ControlledTaskTool,
        ReadOnlyCandidateChatModel,
        controlled_tools,
        mock_json_response,
    )
    from jev_rag.task_agent.contracts import TaskLimits, ToolObservation
    from jev_rag.task_agent.ledger import TaskLedger
    from jev_rag.task_agent.runtime import CandidateRuntime, ProbeRuntime

    mode = "LIVE" if permit else "MOCK"
    run_id = (permit.authorization_id if permit else "MOCK-"+str(uuid4()))
    output = root/DIRECTORY/("run-"+run_id)
    output.mkdir(exist_ok=False)
    receipt_path = (root/"results/reports/live_study"/("task-agent-"+run_id+".json")
                    if permit else output/"receipt.json")
    receipt = {"type": "FIRST_TASK_AGENT_CANDIDATE_ACCEPTANCE", "mode": mode,
        "status": "started", "run_cap": MAX_CALLS, "used_provider_calls": 0, "mock_transport_calls": 0,
        "estimated_cost_usd": None, "plan_binding_sha256": file_hash(root/DIRECTORY/"live-plan.json"),
        "authorization_id": permit.authorization_id if permit else None,
        "authorization_sha256": permit.authorization_sha256 if permit else None,
        "cases": [], "calls": [], "human_attested": False, "ground_truth_release": False}
    write_json(receipt_path, receipt)
    cancel, started = Event(), monotonic()

    def persist(remaining):
        receipt["used_provider_calls" if permit else "mock_transport_calls"] = MAX_CALLS-remaining
        write_json(receipt_path, receipt)
    parent = LiveGate(entrypoint="benchmark-live", max_calls=MAX_CALLS, on_consume=persist)
    parent._session_closed_event = cancel
    ledger = TaskLedger(output/"tasks.sqlite3")
    config = load_config(root/"configs/transformer.yaml")
    config.llm.max_output_tokens = 2048
    key = ""

    def binding_check():
        if cancel.is_set() or monotonic()-started >= 1200:
            raise ValueError("candidate_cancelled_or_time_exhausted")
        for name, digest in plan["bindings"].items():
            if file_hash(root/name) != digest:
                raise ValueError("frozen_candidate_binding_changed")

    def adapter_for(task, handler):
        if permit:
            gate = CandidateTaskGate(permit=permit, parent=parent, ledger=ledger, task=task,
                source_check=binding_check, cancel_event=cancel, deadline=started+1200)
            return ProductBudgetAdapter(config.llm, api_key=key, gate=gate,
                                         structured_policy=config.structured_output)
        def fixture(request):
            binding_check()
            parent.consume()
            return handler(request)
        return ProductBudgetAdapter(config.llm, transport=httpx.MockTransport(fixture),
                                     structured_policy=config.structured_output)

    def interrupt(_signum, _frame):
        cancel.set()  # Collect in-flight HTTP; the gate forbids any subsequent send.
    previous_signal = None

    class ArticleArgs(BaseModel):
        model_config = ConfigDict(extra="forbid", strict=True)
        article_id: str

    class SourceArgs(BaseModel):
        model_config = ConfigDict(extra="forbid", strict=True)
        chunk_id: str = Field(min_length=1, max_length=200)

    adapters = []

    stage = "credentials"
    try:
        if permit:
            from jev_rag.llm.credentials import load_credentials
            key = load_credentials(root, os.environ, config.llm.provider).get_secret_value()
            previous_signal = signal.signal(signal.SIGINT, interrupt)
        for case in packet["read_only_tasks"]:
            stage = "read_only:"+case["article_id"]
            binding_check()
            task = ledger.create(owner_id="candidate-benchmark", goal=case["goal"],
                source_binding=packet["source_binding"], limits=TaskLimits(model_calls=5), mode=mode)
            observed, fixture_calls = [], []

            def read_wiki(article_id):
                binding_check()
                if article_id != case["article_id"]:
                    raise ValueError("candidate_article_not_authorized")
                observed.append(("wiki", article_id))
                return ToolObservation(status="ok", result={"article_id":article_id,
                    "kind":"wiki_synthesis_not_original_evidence", "text":case["text"],
                    "partial":case["partial"], "wiki_scope":case["wiki_scope"],
                    "returned_characters":case["returned_characters"],
                    "article_characters":case["article_characters"],
                    "source_chunk_ids":case["source_chunk_ids"]},
                    source_refs=case["source_chunk_ids"])

            def read_source(chunk_id):
                binding_check()
                if chunk_id not in case["source_chunk_ids"] or ("wiki", case["article_id"]) not in observed:
                    raise ValueError("candidate_source_not_authorized")
                observed.append(("source", chunk_id))
                return ToolObservation(status="ok", result=packet["original_sources"][chunk_id], source_refs=[chunk_id])

            def handler(request):
                fixture_calls.append(True)
                action = (dict(action="read_wiki", handle=case["article_id"], wiki_scope="not_applicable")
                    if len(fixture_calls)==1 else dict(action="read_source", handle=case["source_chunk_ids"][0],
                        wiki_scope="not_applicable")
                    if len(fixture_calls)==2 else dict(action="final", handle=case["source_chunk_ids"][0],
                        wiki_scope=case["wiki_scope"]))
                return mock_json_response(request, action)

            tools = [ControlledTaskTool("read_wiki", "Read the requested approved Wiki by ID, with source IDs.", ArticleArgs, read_wiki, "retrievals"),
                     ControlledTaskTool("read_source", "Read one approved original-source ID returned by Wiki.", SourceArgs, read_source)]
            adapter = adapter_for(task, handler)
            adapters.append(adapter)
            if permit:
                gateway = CandidateTaskGateway(adapter=adapter, ledger=ledger, task=task)
                model = ReadOnlyCandidateChatModel(adapter=adapter, ledger=ledger, task=task, tools=tools, candidate_gateway=gateway)
            else:
                # Use the actual same product bridge/transport, not a fabricated result.
                model = ReadOnlyCandidateChatModel(adapter=adapter, ledger=ledger, task=task, tools=tools)
            with sqlite3.connect(output/"checkpoints.sqlite3", check_same_thread=False) as db:
                runtime_type = CandidateRuntime if permit else ProbeRuntime
                runtime = runtime_type(model=model, tools=controlled_tools(model), checkpointer=SqliteSaver(db))
                result = runtime.run(source_binding=packet["source_binding"])
            passed = result.status == "completed" and valid_navigation(result.answer, observed, case)
            receipt["cases"].append({"kind":"read_only_task", "article_id":case["article_id"],
                "structural_pass":passed, "observed":observed, "task":result.model_dump(),
                "content_review":"pending_source_grounded_AI_review" if permit else "MOCK_NOT_CONTENT_ACCEPTANCE"})
            if not passed:
                raise ValueError("candidate_read_only_task_failed")
        from types import SimpleNamespace
        chunks = {key:SimpleNamespace(**value) for key,value in packet["original_sources"].items()}
        for candidate in packet["diagram_reviews"]:
            spec = MechanismSpec.model_validate(candidate["mechanism"])
            targets = list(spec.targets())
            parts = [("source-"+str(i//12+1),targets[i:i+12]) for i in range(0,len(targets),12)]
            parts.append(("whole",sorted(GLOBAL_TARGETS)))
            task = ledger.create(owner_id="candidate-benchmark", goal=candidate["original_goal"],
                source_binding=packet["source_binding"], limits=TaskLimits(model_calls=len(parts)), mode=mode)
            ledger.start(task.task_id, task.owner_id, task.source_binding)
            checks = []
            for part, targets in parts:
                stage = spec.mechanism_id+":"+part
                binding_check()
                def handler(request):
                    prediction={"checks":[dict(target=t,verdict="supported",confidence=.9,
                        evidence_label="source_support") for t in targets]}
                    fields = json.loads(request.content)["tools"][0]["function"]["parameters"][
                        "properties"]["checks"]["items"]["properties"]
                    if set(fields["evidence_label"]["enum"]) != set(EVIDENCE_LABELS) or "reason" in fields:
                        raise AssertionError("MOCK verifier wire evidence labels missing")
                    return mock_json_response(request, prediction)
                adapter = adapter_for(task, handler)
                adapters.append(adapter)
                if permit:
                    gateway = CandidateTaskGateway(adapter=adapter, ledger=ledger, task=task)
                else:
                    from frontend.task_agent_adapter import MockTaskGateway
                    gateway = MockTaskGateway(adapter=adapter, ledger=ledger, task=task)
                payload = candidate | {"targets": targets, "review_part":part}
                instructions = (candidate["review_policy"] +
                    " Judge first, then return only the verdict, confidence, target, and matching "
                    "evidence_label. Labels by verdict: " + json.dumps(VERDICT_LABELS) +
                    ". No free-text rationale. If the evidence is unclear, use uncertain.")
                text = gateway.complete(model=config.llm.model,tier="fast",task="mechanism_"+part+"_verification",
                    instructions=instructions,
                    prompt=json.dumps(payload,ensure_ascii=False),
                    output_schema=EvidencePrediction.model_json_schema(),
                    policy_hash=hashlib.sha256(instructions.encode()).hexdigest())
                (output/(spec.mechanism_id+"-"+part+"-raw.txt")).write_text(text,encoding="utf-8")
                prediction = parse_evidence_prediction(text, targets)
                checks.extend(report_check(check) for check in prediction.checks)
                write_json(output/(spec.mechanism_id+"-"+part+"-prediction.json"), {"mode":mode,"prediction":prediction.model_dump()})
                if not prediction.passes_threshold:
                    raise ValueError("candidate_semantic_target_failed")
            report = SemanticReport(mode=mode,spec_sha256=spec.digest(),source_binding=packet["source_binding"],
                goal_sha256=candidate["goal_sha256"],prediction=SemanticPrediction.model_validate({"checks": checks}),
                call_receipt_refs=[run_id+":"+spec.mechanism_id+":"+p for p,t in parts])
            if permit:
                integrity=check_integrity(spec,chunks=chunks,source_binding=packet["source_binding"])
                require_semantic_acceptance(spec,integrity,report,original_goal=task.goal)
            write_json(output/(spec.mechanism_id+"-report.json"),report.model_dump())
            ledger.finish(task.task_id,task.owner_id,status="completed",answer="MOCK contract only" if not permit else "Prediction awaits independent source review")
            receipt["cases"].append({"kind":"authored_diagram_review","mechanism_id":spec.mechanism_id,
                "prediction_threshold_pass":all(c.verdict=="supported" and c.confidence>=.75
                                                for c in report.prediction.checks),
                "accepted_as_ground_truth":False})
        binding_check()
        receipt["status"] = "model_predictions_pending_AI_source_review" if permit else "MOCK_CONTRACT_PASS_NOT_LIVE"
    except Exception as error:
        reason = str(error)
        safe = reason if reason.startswith(("candidate_", "frozen_candidate_", "mechanism_", "semantic_")) else None
        receipt.update(status="failed",error_type=type(error).__name__,failure_stage=stage,failure_code=safe)
        ledger.interrupt_running()
    finally:
        if previous_signal is not None:
            signal.signal(signal.SIGINT, previous_signal)
        cancel.set()
        receipt["calls"] = [record for adapter in adapters for record in adapter.records]
        receipt.update(closed_unused=parent.remaining,elapsed_seconds=monotonic()-started,
                       real_provider_calls=MAX_CALLS-parent.remaining if permit else 0)
        receipt["used_provider_calls"] = MAX_CALLS-parent.remaining if permit else 0
        write_json(receipt_path,receipt)
    return receipt


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare",action="store_true")
    parser.add_argument("--dry-run",action="store_true")
    parser.add_argument("--mock",action="store_true")
    parser.add_argument("--confirm-live",action="store_true")
    parser.add_argument("--authorization-id")
    args=parser.parse_args()
    if args.prepare:
        prepare()
    if args.mock and (args.confirm_live or args.authorization_id):
        raise ValueError("MOCK_and_LIVE_cannot_be_mixed")
    if args.mock or args.confirm_live:
        result=run(mock=args.mock,authorization_id=args.authorization_id,confirm_live=args.confirm_live)
        print(json.dumps({k:result[k] for k in ["mode","status","used_provider_calls","mock_transport_calls","closed_unused"]}))
        return 1 if result["status"]=="failed" else 0
    plan_path=ROOT/DIRECTORY/"live-plan.json"
    if not plan_path.exists():
        raise ValueError("prepare_the_exact_reviewable_protocol_first")
    print(json.dumps({"mode":"DRY_RUN","real_provider_calls":0,"plan":str(plan_path),
                      "plan_sha256":file_hash(plan_path),"max_calls":MAX_CALLS,"authorization_checked":False}))
    return 0


if __name__=="__main__":
    raise SystemExit(main())

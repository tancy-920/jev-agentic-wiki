"""Run the scripted, network-denied P3 Wiki sandbox replay."""
# ruff: noqa: E402

import json
import socket
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import httpx
from langgraph.checkpoint.sqlite import SqliteSaver

from frontend.task_agent_adapter import controlled_tools, make_mock_model, mock_json_response
from frontend.task_wiki_maintenance import wiki_maintenance_tools
from jev_rag.config import load_config
from jev_rag.knowledge import KnowledgeStore
from jev_rag.task_agent.contracts import TaskLimits
from jev_rag.task_agent.repository import TaskRepository
from jev_rag.task_agent.runtime import ProbeRuntime
from jev_rag.task_agent.wiki_changes import WikiReview
from jev_rag.task_agent.wiki_sandbox import WikiSandbox
from scripts.task_diagram_preview import examples

BEFORE = "在方形训练序列中，位置i通常只允许j≤i。"
AFTER = "在按序列位置排列的方形 decoder 自注意力中，位置 i 可以读取自身和之前的位置，未来位置不可见。"


def demo_change(snapshot, sources):
    spec = examples(sources)[2]
    previous = snapshot["mechanisms"].get("causal-mask")
    spec = spec.model_copy(update={"revision": previous["revision"] + 1 if previous else 1})
    row = next(r for r in snapshot["manifest"]["articles"] if r["article_id"] == "causal-mask")
    return {"issue": "clarity", "reason": "明确 decoder 自注意力范围和包含当前位置的边界。",
            "articles": [{"article_id": "causal-mask", "base_sha256": row["sha256"],
                          "edits": [{"before": BEFORE, "after": AFTER,
                                     "sources": [r.model_dump() for r in spec.summary[0].sources]}],
                          "mechanism": spec.model_dump()}]}


def mock_review(candidate, *, overrides=None):
    overrides = overrides or {}
    return WikiReview.model_validate({
        "mode": "MOCK", "candidate_sha256": candidate["candidate_sha256"],
        "checks": [{"target": target, "verdict": overrides.get(target, "supported"),
                    "confidence": 1.0, "reason": "MOCK protocol fixture"}
                   for target in candidate["targets"]],
    })


def replay(output):
    sources = KnowledgeStore(ROOT / "data/processed/transformer_wiki_v13")
    repo = TaskRepository(output / "sandbox.sqlite3")
    sandbox = WikiSandbox(repo, sources=sources, seed=ROOT / "knowledge/llm_wiki")
    base, snapshot = sandbox.snapshot()
    task = repo.create(owner_id="MOCK-p3", goal="MOCK replay: clarify causal mask boundaries",
                       source_binding=base["binding"], limits=TaskLimits(model_calls=4))
    sandbox.scope_task(task.task_id, task.owner_id, article_id="causal-mask")
    change = demo_change(snapshot, sources)
    source_id = change["articles"][0]["edits"][0]["sources"][0]["chunk_id"]
    steps = [
        {"kind": "tool", "tool": {"name": "read_wiki", "arguments": {"article_id": "causal-mask"}},
         "answer": None},
        {"kind": "tool", "tool": {"name": "read_source", "arguments": {"chunk_id": source_id}},
         "answer": None},
        {"kind": "tool", "tool": {"name": "stage_wiki_change", "arguments": change}, "answer": None},
        {"kind": "final", "tool": None, "answer": "MOCK candidate staged for review."},
    ]
    transmissions = []

    def fixture(request):
        step = steps[len(transmissions)]
        transmissions.append(True)
        return mock_json_response(request, step)

    config = load_config(ROOT / "configs/transformer.yaml")
    model = make_mock_model(config=config.llm, transport=httpx.MockTransport(fixture),
                            ledger=repo, task=task, tools=wiki_maintenance_tools(sandbox=sandbox, task=task))
    with closing(sqlite3.connect(output / "checkpoints.sqlite3", check_same_thread=False)) as db:
        runtime = ProbeRuntime(model=model, tools=controlled_tools(model), checkpointer=SqliteSaver(db))
        result = runtime.run(source_binding=sandbox.binding())
        if result.status != "completed":
            raise ValueError(result.stop_reason)
        messages = runtime.checkpoint().values["messages"]
    staged = next(json.loads(m.content)["result"] for m in messages
                  if getattr(m, "name", None) == "stage_wiki_change")
    identifier = staged["candidate_id"]
    candidate = sandbox.inspect(task.task_id, task.owner_id, identifier)
    outcome = sandbox.decide(task.task_id, task.owner_id, identifier, review=mock_review(candidate))
    if outcome["status"] != "committed":
        raise ValueError(outcome["reason"])
    head, committed = sandbox.snapshot()
    assert AFTER in committed["bodies"]["causal-mask.md"] and "causal-mask" in committed["mechanisms"]
    restored = sandbox.rollback(expected_version=head["version"], reason="MOCK rollback replay")
    assert sandbox.snapshot()[1] == snapshot and restored["binding"] != base["binding"]
    return {"mode": "MOCK", "real_provider_calls": 0, "mock_transport_calls": len(transmissions),
            "estimated_cost_usd": None, "candidate": candidate, "outcome": outcome,
            "rollback": restored, "history": sandbox.history()}


def main():
    output = ROOT / ".local/agent_p3" / ("run-MOCK-" + str(uuid4()))
    output.mkdir(parents=True)
    try:
        with patch.object(socket.socket, "connect", side_effect=AssertionError("P3 is offline")), \
             patch.object(socket.socket, "connect_ex", side_effect=AssertionError("P3 is offline")):
            receipt = replay(output)
    except Exception as error:
        (output / "failure.json").write_text(json.dumps({
            "mode": "MOCK", "error_type": type(error).__name__, "reason": str(error),
            "real_provider_calls": 0}, ensure_ascii=False), encoding="utf8")
        raise
    path = output / "receipt.json"
    path.write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding="utf8")
    print(json.dumps({"mode": "MOCK", "receipt": str(path), "real_provider_calls": 0,
                      "mock_transport_calls": receipt["mock_transport_calls"]}))


if __name__ == "__main__":
    main()

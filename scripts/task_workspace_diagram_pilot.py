"""Compose the task workspace with the real diagram workflow and an offline model fixture."""

import json
import sqlite3
from contextlib import closing, contextmanager

import httpx
from langgraph.checkpoint.sqlite import SqliteSaver

from frontend.answering import ProductBudgetAdapter
from frontend.task_agent_adapter import MockTaskGateway, controlled_tools, mock_json_response
from frontend.task_diagram_workflow import DiagramTaskChatModel, DiagramWorkflow
from frontend.task_service import MockTaskService
from jev_rag.agent.contracts import ProviderError
from jev_rag.config import apply_chat_model_config, load_config
from jev_rag.io import write_json
from jev_rag.knowledge import KnowledgeStore
from jev_rag.task_agent.artifacts import ArtifactStore
from jev_rag.task_agent.contracts import TaskLimits
from jev_rag.task_agent.repository import TaskRepository, fingerprint
from jev_rag.task_agent.runtime import ProbeRuntime
from scripts.benchmark_live_task_generation import generation_input
from scripts.benchmark_live_task_loop import indexed_fixture, section_fixture
from scripts.prepare_task_product_review import CORPUS, original_inputs, packet
from scripts.task_diagram_preview import BERT_GOAL, bert_nsp_example
from scripts.task_product_cases import cases

PRESETS = {
    "mask-matrix": "因果遮罩矩阵",
    "norm-comparison": "Pre-LN / Post-LN 对照表",
    "cache-conditions": "KV Cache 数据流",
}
BERT_PRESET = "BERT 下一句预测样本抽取"


class DiagramWorkspaceRuntime(ProbeRuntime):
    @property
    def config(self):
        config = super().config
        config["configurable"]["thread_id"] += f":{self.model._task.revision}"
        return config

    def _terminal(self, choice):
        workflow = self.model._workflow
        result = workflow.last_result
        if (choice.kind != "final" or result is None or result.status != "ok"
                or len(workflow.artifact_ids) != 2 or len(workflow.reviews) != 1):
            return {"status": "failed", "reason": result.error_code if result and result.error_code
                    else "diagram_not_accepted"}
        return {"status": "completed", "answer": result.result["description"]}


def diagram_pilot_service(root, output, token):
    sources = KnowledgeStore(root / CORPUS)
    prepared = packet(sources)
    specs = {case["id"]: case["spec"] for case in cases(sources) if case["id"] in PRESETS}
    chosen = {case["original_goal"]: case for case in prepared["model_inputs"]["cases"]}
    by_id = {case["id"]: goal for goal, case in chosen.items()}
    goals = {title: by_id[key] for key, title in PRESETS.items()}
    inputs = {goal: (specs[case["id"]], generation_input(prepared, case)["original_sources"])
              for goal, case in chosen.items()}
    bert = bert_nsp_example(sources)
    bert_originals = original_inputs(sources, [bert.topic.sources[0].chunk_id])
    goals[BERT_PRESET] = BERT_GOAL
    inputs[BERT_GOAL] = (bert, list(bert_originals.values()))
    # The existing cases use the same corpus and fixture packet as saved tasks.
    # The added preset is sourced from that checked corpus as well.
    binding = fingerprint({"profile": "diagram-workspace-MOCK-v1", "source": prepared["source_binding"],
                           "cases": prepared["model_inputs_sha256"]})
    config = apply_chat_model_config(root, load_config(root / "configs/transformer.yaml"))
    repository = TaskRepository(output / "tasks.sqlite3")
    artifacts = ArtifactStore(output / "artifacts", repository)

    def source_binding():
        try:
            sources.verify_sources()
            if sources.binding() != prepared["source_binding"]:
                raise ValueError("diagram_workspace_source_drift")
        except (OSError, ValueError) as error:
            raise ProviderError("task_source_binding_changed") from error
        return binding

    @contextmanager
    def runtime(task, ledger):
        template, originals = inputs[task.goal]
        spec = template.model_copy(update={"revision": task.revision})
        indexed = indexed_fixture(spec, originals, compact_layout=True)
        audit = output / "reviews" / task.task_id / str(task.revision)

        def record(name, value):
            write_json(audit / (name + ".json"), value)

        def fixture(request):
            if source_binding() != task.source_binding:
                raise ProviderError("task_source_binding_changed")
            wire = json.loads(request.content)
            raw = (wire["input"].removeprefix("Return JSON.\n") if "input" in wire
                   else wire["messages"][-1]["content"])
            prompt = json.loads(raw)
            if "tools" in prompt:
                action = "build_diagram" if workflow.evidence_read else "read_evidence"
                value = {"action": action, "artifact_ids": []}
            elif "review_part" in prompt:
                value = {"checks": [{"target": target, "verdict": "supported", "confidence": .9,
                                     "reason": "MOCK transport fixture"} for target in prompt["targets"]]}
            else:
                value = section_fixture(indexed, prompt)
            return mock_json_response(request, value)

        adapter = ProductBudgetAdapter(config.llm, transport=httpx.MockTransport(fixture),
                                       structured_policy=config.structured_output)
        gateway = MockTaskGateway(adapter=adapter, ledger=ledger, task=task)
        workflow = DiagramWorkflow(repository=ledger, task=task, artifacts=artifacts, originals=originals,
            kind=spec.kind, complete=gateway.complete, source_binding=source_binding, record=record,
            model=config.llm.model, allow_verification_format_repair=False)
        model = DiagramTaskChatModel(adapter=adapter, ledger=ledger, task=task,
                                     tools=workflow.tools(), workflow=workflow)
        with closing(sqlite3.connect(output / "checkpoints.sqlite3", check_same_thread=False)) as db:
            yield DiagramWorkspaceRuntime(model=model, tools=controlled_tools(model), checkpointer=SqliteSaver(db))

    return MockTaskService(repository=repository, runtime_factory=runtime, source_binding=source_binding,
                           tokens={token: "MOCK-workspace"}, limits=TaskLimits(model_calls=34),
                           artifacts=artifacts, diagram_goals=goals)

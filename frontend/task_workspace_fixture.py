"""Scripted P4 runtime using the same local source and diagram tools as P2."""

import sqlite3
from contextlib import closing, contextmanager
from dataclasses import replace

import httpx
from langgraph.checkpoint.sqlite import SqliteSaver

from frontend.task_agent_adapter import controlled_tools, make_mock_model, mock_json_response
from frontend.task_mechanism_tools import mechanism_tools
from jev_rag.agent.contracts import ProviderError
from jev_rag.task_agent.runtime import ProbeRuntime


def fixture_runtime(*, config, sources, artifacts, spec, binding, checkpoint_path):
    @contextmanager
    def factory(task, repository):
        def ensure_binding():
            current = binding()
            if current != task.source_binding:
                raise ProviderError("task_source_binding_changed")
            return current

        def render_stage(original):
            def run(**kwargs):
                with repository._transaction() as db:
                    row = repository._read(db, task.task_id, task.owner_id)
                    repository._check(row)
                    repository._save(db, row, "render_started", {"revision": row.revision})
                return original(**kwargs)
            return run

        tools = mechanism_tools(ledger=repository, task=task, artifacts=artifacts,
                                chunks=sources.chunks, source_binding=ensure_binding, allow_drafts=True)
        tools[1] = replace(tools[1], execute=render_stage(tools[1].execute))

        def fixture(request):
            ensure_binding()
            row = repository.read(task.task_id, task.owner_id)
            events = [e["data"] for e in repository.events(task.task_id, task.owner_id)
                      if e["kind"] == "tool_observation" and e["data"]["revision"] == row.revision]
            staged = next((e for e in events if e["name"] == "stage_mechanism"), None)
            rendered = next((e for e in events if e["name"] == "render_mechanism"), None)
            kind, tool, answer = "tool", None, None
            if staged is None:
                tool = {"name": "stage_mechanism", "arguments": {"spec": spec.model_dump()}}
            elif staged["status"] != "ok":
                kind, answer = "final", "候选未通过来源检查。"
            elif row.pending_approval is None:
                kind, answer = "waiting_approval", "生成因果自注意力示例的桌面和窄屏 SVG 草稿。"
            elif rendered is None:
                tool = {"name": "render_mechanism", "arguments": {"candidate_id": staged["artifact_refs"][0]}}
            else:
                kind = "final"
                answer = ("因果自注意力示例的 SVG 草稿已生成。" if rendered["status"] == "ok"
                          else "图解未能生成。请查看任务进度。")
            action = {"kind": kind, "tool": tool, "answer": answer}
            return mock_json_response(request, action)

        model = make_mock_model(config=config, transport=httpx.MockTransport(fixture),
                                ledger=repository, task=task, tools=tools)
        # Each revision has separate graph history. Approval keeps the original
        # revision and only resumes after a terminal wait, with no pending tool.
        class WorkspaceRuntime(ProbeRuntime):
            @property
            def config(self):
                config = super().config
                config["configurable"]["thread_id"] += f":{task.revision}"
                return config

        with closing(sqlite3.connect(checkpoint_path, check_same_thread=False)) as db:
            yield WorkspaceRuntime(model=model, tools=controlled_tools(model), checkpointer=SqliteSaver(db))
    return factory

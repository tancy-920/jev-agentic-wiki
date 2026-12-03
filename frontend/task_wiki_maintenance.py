"""Opt-in staging tool for the local MOCK Wiki sandbox."""

from frontend.task_agent_adapter import ControlledTaskTool
from frontend.task_agent_knowledge import ReadSourceArgs, ReadWikiArgs
from jev_rag.task_agent.contracts import ToolObservation
from jev_rag.task_agent.wiki_changes import WikiChange


def wiki_maintenance_tools(*, sandbox, task):
    if task.mode != "MOCK":
        raise ValueError("wiki_maintenance_tool_requires_mock_task")

    def stage(**change):
        try:
            result = sandbox.stage(task.task_id, task.owner_id, change)
        except ValueError as error:
            return ToolObservation(status="error", result={}, error_code=str(error)[:240])
        return ToolObservation(status="ok", result={
            "candidate_id": result["candidate_id"], "base_version": result["base_version"],
            "candidate_sha256": result["candidate_sha256"], "mode": "MOCK",
            "status": "staged_for_independent_review"})

    def read(article_id, offset=0, characters=1500):
        result = sandbox.read_article(
            task.task_id, task.owner_id, article_id, offset=offset, characters=characters)
        if result is None:
            return ToolObservation(status="empty", result={}, error_code="article_not_found")
        return ToolObservation(status="ok", result={
            **result, "mode": "MOCK", "kind": "isolated_wiki_synthesis"},
            source_refs=result["source_chunk_ids"][:20])

    def source(chunk_id):
        result = sandbox.read_source(task.task_id, task.owner_id, chunk_id)
        if result is None:
            return ToolObservation(status="empty", result={}, error_code="source_chunk_not_found")
        if len(result["text"]) > 3000:
            result.update(text=result["text"][:3000], partial=True)
        return ToolObservation(status="ok", result={
            **result, "kind": "original_source_excerpt"}, source_refs=[chunk_id])

    return [
        ControlledTaskTool("read_wiki", "Read a bounded article from this MOCK Wiki revision.",
                           ReadWikiArgs, read),
        ControlledTaskTool("read_source", "Read a bounded original-source excerpt by chunk ID.",
                           ReadSourceArgs, source),
        ControlledTaskTool(
            "stage_wiki_change", "Stage bounded edits to this task's isolated MOCK Wiki articles.",
            WikiChange, stage, effect="task_artifact"),
    ]

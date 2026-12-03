"""Read-only ID-based adapters for existing Wiki/source stores; no arbitrary paths."""

from pydantic import BaseModel, ConfigDict, Field

from frontend.task_agent_adapter import ReadOnlyTaskTool
from jev_rag.agent.contracts import ProviderError
from jev_rag.task_agent.contracts import ToolObservation


class SearchWikiArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    query: str = Field(min_length=1, max_length=6000)
    limit: int = Field(default=4, ge=1, le=8)


class ReadWikiArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    article_id: str = Field(pattern=r"^[a-z0-9-]{1,80}$")
    offset: int = Field(default=0, ge=0, le=18000)
    characters: int = Field(default=1500, ge=1, le=2000)


class ReadSourceArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    chunk_id: str = Field(min_length=1, max_length=200)


def knowledge_tools(*, articles, sources):
    """Stores must already be loaded and source-bound by the trusted host."""
    if articles.manifest["source_binding"] != sources.binding():
        raise ValueError("article_source_binding_changed")
    article_binding, source_binding = articles.binding(), sources.binding()

    def check_binding():
        if articles.binding() != article_binding or sources.binding() != source_binding:
            raise ProviderError("task_source_binding_changed")

    def search_wiki(query, limit=4):
        check_binding()
        rows = articles.search(query, limit=limit)
        # Search returns article IDs, not reconstructed factual answers.
        return ToolObservation(status="ok" if rows else "empty", result={
            "kind": "wiki_navigation_not_original_evidence",
            "articles": [{"article_id": r.article_id, "title": r.title, "version": r.sha256}
                         for r in rows],
        }, next_actions=["read_wiki"] if rows else [])

    def read_wiki(article_id, offset=0, characters=1500):
        check_binding()
        row = articles.pages.get(article_id)
        if row is None:
            return ToolObservation(status="empty", result={}, error_code="article_not_found")
        text = articles.texts[article_id]
        end = min(offset + characters, len(text))
        return ToolObservation(status="ok", result={
            "kind": "ai_wiki_synthesis_not_original_evidence", "article_id": article_id,
            "version": row.sha256, "text": text[offset:end], "offset": offset,
            "end": end, "total_characters": len(text), "partial": offset > 0 or end < len(text),
            "source_chunk_ids": row.source_chunk_ids,
        }, source_refs=row.source_chunk_ids[:20], next_actions=["read_source"])

    def read_source(chunk_id):
        check_binding()
        chunk = sources.chunks.get(chunk_id)
        if chunk is None:
            return ToolObservation(status="empty", result={}, error_code="source_chunk_not_found")
        return ToolObservation(status="ok", result={
            "kind": "original_source_excerpt", "chunk_id": chunk_id, "text": chunk.text,
            "source_id": chunk.source_id, "version": chunk.source_sha256,
            "locator": chunk.locator, "section": chunk.section,
        }, source_refs=[chunk_id])

    return [
        ReadOnlyTaskTool("search_wiki", "Search complete Wiki article catalog; returns IDs.",
                         SearchWikiArgs, search_wiki, counter="retrievals"),
        ReadOnlyTaskTool("read_wiki", "Read a bounded part of a known AI Wiki article by ID.",
                         ReadWikiArgs, read_wiki),
        ReadOnlyTaskTool("read_source", "Read a known original-source chunk by ID.",
                         ReadSourceArgs, read_source),
    ]

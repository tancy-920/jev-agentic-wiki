"""Select verified public originals for model answers in the workspace."""

import re
from itertools import zip_longest

from frontend.workspace_briefs import available_briefs
from jev_rag.knowledge import KnowledgeStore
from jev_rag.llm_wiki import tokens
from scripts.open_diagram_evidence import ARXIV_PAPER

CORPUS = "data/processed/transformer_wiki_v13"
USENIX_PAPER = re.compile(r"https://www\.usenix\.org/system/files/[a-zA-Z0-9_.-]+\.pdf")
MAX_EXCERPTS = 5
MAX_CHARS = 2300


class WorkspaceEvidence:
    def __init__(self, root):
        self.store = KnowledgeStore(root / CORPUS)
        self.binding = self.store.binding()
        self.public = {}
        for identifier, chunk in self.store.chunks.items():
            source = self.store.sources[chunk.identity]
            if any(pattern.fullmatch(source.origin) and pattern.fullmatch(chunk.source_url)
                   for pattern in (ARXIV_PAPER, USENIX_PAPER)):
                self.public[identifier] = chunk
        self.topics = {page.page_id: page.title for page in self.store.pages.values()
                       if any(identifier in self.public for identifier in page.evidence_ids)}
        self.briefs = available_briefs(self)

    def verify(self):
        if self.binding != self.store.binding():
            raise ValueError("public_workspace_evidence_changed")
        self.store.verify_sources()

    def select(self, prompt, decision):
        ids = list(decision.topics)
        query = " ".join((prompt, *decision.queries))
        if not ids:
            ids = [page.page_id for page in self.store.search(query, limit=5) if page.page_id in self.topics]
        if any(identifier not in self.topics for identifier in ids):
            raise ValueError("workspace_unknown_public_topic")
        terms = tokens(query)
        groups = []
        for identifier in ids:
            candidates = [self.public[k] for k in self.store.pages[identifier].evidence_ids if k in self.public]
            groups.append(sorted(candidates, key=lambda chunk: -len(terms & tokens(chunk.text))))
        selected = {}
        # Give each selected topic one excerpt before spending a slot on additional context.
        for group in zip_longest(*groups):
            for chunk in group:
                if chunk is not None:
                    selected.setdefault(chunk.chunk_id, chunk)
                if len(selected) == MAX_EXCERPTS:
                    break
            if len(selected) == MAX_EXCERPTS:
                break
        return [{"id": f"S{index}", "chunk_id": chunk.chunk_id, "title": chunk.title,
                 "url": chunk.source_url, "locator": chunk.locator, "text": chunk.text[:MAX_CHARS]}
                for index, chunk in enumerate(selected.values(), 1)]

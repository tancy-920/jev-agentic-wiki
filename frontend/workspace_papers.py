"""Read the local public-paper archive beyond the curated Wiki."""

import re
from collections import defaultdict
from functools import cached_property
from unicodedata import normalize

from jev_rag.io import read_jsonl
from jev_rag.llm_wiki import alias_match
from jev_rag.schema import Chunk, Paper

ARXIV = re.compile(r"https://arxiv\.org/abs/\d{4}\.\d{4,5}(?:v\d+)?")
TOPIC_ALIASES = {
    "检索增强生成": "retrieval augmented generation",
    "密集段落检索": "dense passage retrieval",
    "对比学习": "contrastive learning",
}
TITLE_WORD = re.compile(r"[a-z0-9]+")
COMMON = {"a", "an", "and", "are", "as", "do", "does", "explain", "for", "how", "in", "is",
          "learning", "model", "models", "of", "on", "or", "pipeline", "the", "to", "what", "why", "with", "works"}
OVERVIEW = re.compile(r"全链路|全过程|完整流程|处理流程|分步骤|各阶段|怎么运作|怎么工作|工作原理|pipeline|workflow", re.I)
METHOD_SECTION = re.compile(
    r"(?:\d+(?:\.\d+)*\s+)?(?:methods?|models?|approach|system|architecture|overview|framework|"
    r"retriev\w*|generat\w*)\b", re.I)
COMPONENT_SECTION = re.compile(r"\b(?:retriev\w*|generat\w*)\b", re.I)
WORKFLOW_SECTION = re.compile(
    r"(?:\d+(?:\.\d+)*\s+)?(?:algorithm|training|inference|encod\w*|decod\w*|"
    r"index\w*|data processing|preprocessing|implementation|limitations|discussion)\b", re.I)


def words(text):
    return TITLE_WORD.findall(normalize("NFKC", text).lower())


class WorkspacePapers:
    def __init__(self, root):
        self.root = root

    @cached_property
    def papers(self):
        path = self.root / "data/papers.jsonl"
        return [paper for row in read_jsonl(path) if ARXIV.fullmatch((paper := Paper.model_validate(row)).source_url)]

    @cached_property
    def passages(self):
        groups = defaultdict(list)
        for row in read_jsonl(self.root / "data/processed/chunks.jsonl"):
            chunk = Chunk.model_validate(row)
            if chunk.page and chunk.source_url and chunk.section.casefold() not in {"unknown", "references"}:
                groups[chunk.paper_id].append(chunk)
        return groups

    def search(self, query, *, overview=False, detailed=False, strict_title=False):
        query = normalize("NFKC", query).lower()
        for name, translated in TOPIC_ALIASES.items():
            query = query.replace(name, f" {translated} ")
        terms = set(words(query)) - COMMON
        joined = " ".join(words(query))
        ranked = []
        for paper in self.papers:
            title = words(paper.title)
            unique_terms = terms & set(title)
            phrase = alias_match(" ".join(title), joined)
            stem = words(paper.title.split(":", 1)[0])
            head = paper.title.split(":", 1)[0].strip()
            named = head != paper.title and alias_match(head.lower(), query)
            if strict_title and len(title) > 3 and len(set(title[:3]) - COMMON) == 3:
                named = named or alias_match(" ".join(title[:3]), joined)
            initials = {"".join(word[0] for word in stem[:size]) for size in range(3, min(6, len(stem)) + 1)}
            acronym = any(
                alias_match(word, query) and not re.search(rf"[a-z0-9]-{word}\b|\b{word}-[a-z0-9]", query)
                for word in initials if word in terms
            )
            if not (phrase or named or acronym or alias_match(paper.paper_id, query)
                    or not strict_title and len(unique_terms) >= 2):
                continue
            ranked.append((-(phrase or named), -acronym, -len(unique_terms), paper.paper_id, paper))
        ranked.sort(key=lambda row: row[:-1])
        results = []
        seen = set()
        for *_, paper in ranked:
            paper_id = paper.paper_id.split("v", 1)[0]
            if paper_id in seen:
                continue
            entries = self.select_passages(paper, terms, overview=overview or detailed, detailed=detailed)
            if entries:
                results.append({"paper_id": paper.paper_id, "title": paper.title,
                                "url": paper.source_url, "passages": entries, "detailed": detailed})
                seen.add(paper_id)
            if len(results) == (1 if overview and not detailed else 2):
                break
        return results

    def select_passages(self, paper, terms, *, overview, detailed=False):
        chunks = [c for c in self.passages.get(paper.paper_id, ()) if c.source_url == paper.source_url]
        if overview:
            abstract = next((chunk for chunk in chunks if chunk.section.casefold() == "abstract"), None)
            methods = [chunk for chunk in chunks if METHOD_SECTION.match(chunk.section)
                       or detailed and WORKFLOW_SECTION.match(chunk.section)]
            methods.sort(key=lambda chunk: (
                not bool(terms & set(words(chunk.section))) if detailed else False,
                not COMPONENT_SECTION.search(chunk.section),
            ))
            chosen = [abstract] if abstract else []
            sections = set()
            for chunk in methods:
                if chunk.section not in sections:
                    chosen.append(chunk)
                    sections.add(chunk.section)
                if len(chosen) == (6 if detailed else 4):
                    break
            if not chosen:
                chosen = chunks[:2]
            chosen.sort(key=chunks.index)
        else:
            relevant = sorted(chunks, key=lambda c: (-len(terms & set(words(c.text))), c.page))
            by_section = {}
            for chunk in relevant:
                by_section.setdefault(chunk.section.casefold(), chunk)
                if len(by_section) == 2:
                    break
            chosen = list(by_section.values())
        return [{"section": c.section, "page": c.page,
                 "text": c.text if len(c.text) <= 1000 else c.text[:1000].rsplit(" ", 1)[0] + "…"}
                for c in chosen]

"""Typed, source-bound edits for the isolated Wiki maintenance exercise."""

import copy
import hashlib
from difflib import unified_diff
from typing import Annotated, Literal

from pydantic import Field, model_validator

from jev_rag.llm_wiki import article_content

from .contracts import ClosedModel
from .mechanisms import MechanismSpec, SourceRef, TargetVerdict, check_integrity

ArticleId = Annotated[str, Field(pattern=r"^[a-z0-9-]{1,80}$")]
Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
REVIEW_TARGETS = {"$scope_and_conditions", "$cross_article_consistency", "$diagram_consistency"}


class TextEdit(ClosedModel):
    before: str = Field(min_length=1, max_length=1200)
    after: str = Field(min_length=1, max_length=1200)
    sources: list[SourceRef] = Field(min_length=1, max_length=4)

    @model_validator(mode="after")
    def bounded_plain_text(self):
        for value in (self.before, self.after):
            if (not value.strip() or "\n" in value or "\r" in value or value.startswith("#")
                    or any(ord(character) < 32 for character in value)):
                raise ValueError("edit_requires_single_line_body_text")
        if any(token in self.after for token in ("<", "](", "]:", "://")):
            raise ValueError("wiki_edit_contains_markup_or_url")
        if self.before == self.after:
            raise ValueError("wiki_edit_has_no_change")
        return self


class ArticleEdit(ClosedModel):
    article_id: ArticleId
    base_sha256: Digest
    edits: list[TextEdit] = Field(min_length=1, max_length=4)
    mechanism: MechanismSpec | None = None


class WikiChange(ClosedModel):
    schema_version: Literal["wiki-change-v1"] = "wiki-change-v1"
    issue: Literal["missing_condition", "contradiction", "variant_mix", "clarity", "source_drift"]
    reason: str = Field(min_length=1, max_length=600)
    articles: list[ArticleEdit] = Field(min_length=1, max_length=3)

    @model_validator(mode="after")
    def unique_articles(self):
        if not self.reason.strip() or len({a.article_id for a in self.articles}) != len(self.articles):
            raise ValueError("wiki_reason_and_unique_articles_required")
        return self


class WikiReview(ClosedModel):
    """Host-supplied review for an exact candidate in an isolated sandbox."""

    mode: Literal["MOCK", "LIVE"]
    candidate_sha256: Digest
    checks: list[TargetVerdict] = Field(min_length=1, max_length=320)
    human_attested: Literal[False] = False
    ground_truth_release: Literal[False] = False

    def rejection(self, candidate_sha256, targets):
        if self.candidate_sha256 != candidate_sha256:
            return "wiki_review_binding_changed"
        if len(self.checks) != len(targets) or {c.target for c in self.checks} != targets:
            return "wiki_review_coverage_incomplete_or_duplicate"
        if any(c.verdict != "supported" or c.confidence < 0.75 for c in self.checks):
            return "wiki_review_failed"
        return None


def replace_body(text, edits):
    # Locate every span in the same old body, so a later edit cannot match newly
    # generated text or silently overwrite part of another edit.
    body = article_content(text)
    spans = []
    for edit in edits:
        start = body.find(edit.before)
        if start < 0 or body.find(edit.before, start + 1) >= 0:
            raise ValueError("wiki_edit_span_missing_or_ambiguous")
        # Headings and the initial draft notice are protected.
        line_start = body.rfind("\n", 0, start) + 1
        if body[line_start:].lstrip().startswith(("#", ">")):
            raise ValueError("wiki_edit_requires_body_text")
        spans.append((start, start + len(edit.before), edit.after))
    spans.sort()
    if any(left[1] > right[0] for left, right in zip(spans, spans[1:])):
        raise ValueError("wiki_edit_spans_overlap")
    for start, end, after in reversed(spans):
        text = text[:start] + after + text[end:]
    return text


def check_original(ref, sources):
    chunk = sources.chunks.get(ref.chunk_id)
    if (chunk is None or chunk.identity not in sources.sources
            or chunk.source_kind == "wiki_article"
            or chunk.source_sha256 != ref.source_sha256
            or not ref.quote.strip() or ref.quote not in chunk.text):
        raise ValueError("wiki_original_quote_invalid")


def build_change(snapshot, change, *, primary_article, sources, binding, mode="MOCK"):
    """Return a complete candidate plus review targets and a human-readable diff."""
    candidate = copy.deepcopy(snapshot)
    rows = {row["article_id"]: row for row in candidate["manifest"]["articles"]}
    if primary_article not in rows:
        raise ValueError("wiki_task_article_unknown")
    allowed = {primary_article, *rows[primary_article]["related"]}
    targets, refs, diffs = set(REVIEW_TARGETS), set(), []
    for patch in change.articles:
        identifier = patch.article_id
        if identifier not in allowed:
            raise ValueError("wiki_article_outside_task_scope")
        row = rows[identifier]
        if row["sha256"] != patch.base_sha256:
            raise ValueError("wiki_article_version_changed")
        refs.update(row["source_chunk_ids"])
        article_refs = set()
        for index, edit in enumerate(patch.edits):
            targets.add(f"{identifier}/edit/{index}")
            for ref in edit.sources:
                check_original(ref, sources)
                article_refs.add(ref.chunk_id)
        path = row["markdown_file"]
        before = candidate["bodies"][path]
        after = replace_body(before, patch.edits)
        candidate["bodies"][path] = after
        if patch.mechanism:
            spec = patch.mechanism
            old = candidate["mechanisms"].get(identifier)
            if ((old is None and spec.revision != 1) or (old is not None and (
                    spec.mechanism_id != old["mechanism_id"] or spec.revision != old["revision"] + 1))):
                raise ValueError("wiki_mechanism_revision_invalid")
            integrity = check_integrity(spec, chunks=sources.chunks, source_binding=binding)
            if not integrity.passed:
                raise ValueError("wiki_mechanism_integrity_failed")
            for key, target in spec.targets().items():
                targets.add(f"{identifier}/mechanism{key}")
                for ref in target.sources:
                    check_original(ref, sources)
                    article_refs.add(ref.chunk_id)
            candidate["mechanisms"][identifier] = spec.model_dump()
        if identifier in candidate["mechanisms"]:
            # Existing diagrams are explicitly in scope for consistency review.
            retained = MechanismSpec.model_validate(candidate["mechanisms"][identifier])
            for target in retained.targets().values():
                article_refs.update(ref.chunk_id for ref in target.sources)
        added = sorted(article_refs - set(row["source_chunk_ids"]))
        if added:
            # Record new source IDs in both the manifest and the visible provenance.
            if "## 来源追溯" not in before:
                raise ValueError("wiki_article_provenance_section_missing")
            newline = "\r\n" if "\r\n" in before else "\n"
            candidate["bodies"][path] = after.rstrip("\r\n") + newline + "".join(
                f"- `{source_id}`{newline}" for source_id in added)
            row["source_chunk_ids"].extend(added)
        row["sha256"] = hashlib.sha256(candidate["bodies"][path].encode()).hexdigest()
        diffs.extend(unified_diff(before.splitlines(), candidate["bodies"][path].splitlines(),
                                 path, path, lineterm=""))
        row["review_status"] = mode + "_WIKI_CANDIDATE"
        refs.update(article_refs)
    candidate["manifest"].update(
        human_attested=False, ground_truth_release=False, authoring=mode + " isolated Wiki revision")
    candidate["manifest"][mode.lower() + "_mechanism_sha256"] = {
        i: MechanismSpec.model_validate(spec).digest()
        for i, spec in candidate["mechanisms"].items()}
    if len(targets) > 320:
        raise ValueError("wiki_change_requires_partitioned_review")
    return candidate, sorted(targets), sorted(refs), "\n".join(diffs)

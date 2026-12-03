"""Versioned Wiki catalogs for the operator's single-article publication pilot."""

import json
import re
from dataclasses import asdict, dataclass
from os import name as os_name
from pathlib import Path
from shutil import copyfile, rmtree
from uuid import uuid4

from jev_rag.io import sha256_file, write_json
from jev_rag.llm_wiki import ArticleStore
from jev_rag.task_agent.repository import fingerprint
from jev_rag.task_agent.wiki_changes import WikiChange, build_change

CATALOG = Path("knowledge/llm_wiki")
PUBLICATION = Path(".local/wiki_publication")
DIGEST = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class WikiVersion:
    revision: str
    manifest_sha256: str

    def __post_init__(self):
        if not DIGEST.fullmatch(self.manifest_sha256) or self.revision not in ("base", self.manifest_sha256):
            raise ValueError("invalid Wiki publication version")

    def root(self, workspace):
        parent = workspace / (CATALOG if self.revision == "base" else PUBLICATION / "catalogs")
        root = parent if self.revision == "base" else parent / self.revision
        if root.resolve() != root or sha256_file(root / "manifest.json") != self.manifest_sha256:
            raise ValueError("Wiki publication manifest changed")
        return root


@dataclass(frozen=True)
class WikiHead:
    version: WikiVersion
    event_id: str | None = None


@dataclass(frozen=True)
class WikiCandidate:
    base: WikiHead
    version: WikiVersion
    article_id: str
    diff: str
    source_ids: tuple[str, ...]


def _event(workspace, identifier):
    if not isinstance(identifier, str) or not DIGEST.fullmatch(identifier):
        raise ValueError("invalid Wiki publication event")
    event = json.loads((workspace / PUBLICATION / "history" / f"{identifier}.json").read_bytes())
    if fingerprint(event) != identifier:
        raise ValueError("Wiki publication event changed")
    return event


def active_wiki_head(workspace):
    workspace = Path(workspace).resolve()
    pointer = workspace / PUBLICATION / "active.json"
    try:
        current = json.loads(pointer.read_bytes())
    except FileNotFoundError:
        return WikiHead(WikiVersion("base", sha256_file(workspace / CATALOG / "manifest.json")))
    identifier = current["event_id"]
    event = _event(workspace, identifier)
    return WikiHead(WikiVersion(**event["version"]), identifier)


def active_wiki_root(workspace):
    workspace = Path(workspace).resolve()
    if not (workspace / PUBLICATION / "active.json").exists():
        return workspace / CATALOG
    return active_wiki_head(workspace).version.root(workspace)


class WikiPublication:
    """Host operations. The caller owns semantic review and exact approval."""

    def __init__(self, workspace, sources):
        self.workspace = Path(workspace).resolve()
        self.directory = self.workspace / PUBLICATION
        self.sources = sources

    def _store(self, version):
        return ArticleStore(version.root(self.workspace), source_store=self.sources)

    def _lock(self):
        import portalocker

        return portalocker.Lock(self.directory / "publication.lock", timeout=5)

    def prepare(self, change: WikiChange):
        change = WikiChange.model_validate(change.model_dump())
        if len(change.articles) != 1 or change.articles[0].mechanism is not None:
            raise ValueError("Wiki publication pilot requires one article body revision")
        self.sources.verify_sources()
        head = active_wiki_head(self.workspace)
        base = self._store(head.version)
        row = change.articles[0]
        if any(record.markdown_file != record.article_id + ".md" for record in base.pages.values()):
            raise ValueError("Wiki publication requires flat catalog paths")
        before = {"manifest": base.manifest, "mechanisms": {},
                  "bodies": {page.markdown_file: (base.root / page.markdown_file).read_bytes().decode("utf-8")
                             for page in base.pages.values()}}
        after, _, _, diff = build_change(before, change, primary_article=row.article_id, sources=self.sources,
                                        binding=head.version.manifest_sha256, mode="AI_SOURCE_REVIEW")
        after["manifest"]["authoring"] = "AI source review candidate"
        after["manifest"].pop("ai_source_review_mechanism_sha256", None)
        after["manifest"]["publication"] = {
            "base_manifest_sha256": head.version.manifest_sha256,
            "article_id": row.article_id,
        }
        source_ids = tuple(dict.fromkeys(ref.chunk_id for edit in row.edits for ref in edit.sources))
        catalog_dir = self.directory / "catalogs"
        catalog_dir.mkdir(parents=True, exist_ok=True)
        candidate = catalog_dir / f"preview-{uuid4().hex}"
        # Windows treats mode 0700 as an owner-only ACL that survives promotion.
        # The published snapshot needs the same inherited ACL as its catalog directory.
        candidate.mkdir(mode=0o777 if os_name == "nt" else 0o700)
        try:
            changed_file = row.article_id + ".md"
            for filename, text in after["bodies"].items():
                path = candidate / filename
                if filename == changed_file:
                    path.write_bytes(text.encode("utf-8"))
                else:
                    copyfile(base.root / filename, path)
            write_json(candidate / "manifest.json", after["manifest"])
            ArticleStore(candidate, source_store=self.sources)
            digest = sha256_file(candidate / "manifest.json")
            final = catalog_dir / digest
            # A concurrent, identical preparation can reuse the same complete catalog.
            with self._lock():
                if not final.exists():
                    candidate.rename(final)
        finally:
            if candidate.exists():
                rmtree(candidate)
        version = WikiVersion(digest, digest)
        self._store(version)
        return WikiCandidate(head, version, row.article_id, diff, source_ids)

    def _switch(self, current, version, *, action, article_id, reason):
        record = {
            "previous": asdict(current), "version": asdict(version),
            "action": action, "article_id": article_id, "reason": reason,
        }
        identifier = fingerprint(record)
        write_json(self.directory / "history" / f"{identifier}.json", record)
        # The active pointer is the only write visible to readers.
        write_json(self.directory / "active.json", {"event_id": identifier})
        return WikiHead(version, identifier)

    def activate(self, candidate, *, expected_manifest_sha256):
        if candidate.version.revision == "base" or candidate.version.manifest_sha256 != expected_manifest_sha256:
            raise ValueError("Wiki candidate manifest must match the reviewed revision")
        with self._lock():
            current = active_wiki_head(self.workspace)
            if current != candidate.base:
                raise ValueError("active Wiki changed since review")
            self.sources.verify_sources()
            before = self._store(current.version)
            after = self._store(candidate.version)
            if (after.manifest.get("publication") != {
                    "base_manifest_sha256": current.version.manifest_sha256, "article_id": candidate.article_id}
                    or before.pages.keys() != after.pages.keys()
                    or {key for key in before.pages if before.pages[key] != after.pages[key]} != {candidate.article_id}):
                raise ValueError("Wiki candidate is outside the single-article scope")
            return self._switch(current, candidate.version, action="activate", article_id=candidate.article_id,
                                reason="candidate matched expected manifest digest")

    def rollback(self, expected_head, *, reason):
        if expected_head.event_id is None or not reason.strip():
            raise ValueError("Wiki rollback requires the exact active event and a reason")
        with self._lock():
            current = active_wiki_head(self.workspace)
            if current != expected_head:
                raise ValueError("active Wiki changed before rollback")
            event = _event(self.workspace, current.event_id)
            if event["action"] != "activate":
                raise ValueError("Wiki rollback needs an activation")
            self.sources.verify_sources()
            previous = WikiVersion(**event["previous"]["version"])
            self._store(previous)
            return self._switch(current, previous, action="rollback", article_id=event["article_id"], reason=reason)

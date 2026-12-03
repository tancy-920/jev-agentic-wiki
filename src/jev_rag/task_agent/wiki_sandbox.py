"""SQLite revisions for the isolated Wiki. The source Wiki is read once.

Each revision holds a complete manifest, bodies and mechanism sidecars. The
revision, head and audit entry commit together. Readers never open staged data.
SQLite's rollback journal recovers an interrupted transaction on the next open.
"""

import json
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import UUID, uuid4

from jev_rag.agent.contracts import ProviderError
from jev_rag.llm_wiki import ArticleStore

from .contracts import TaskRecord
from .live_candidate import CandidatePermit
from .repository import fingerprint
from .wiki_changes import WikiChange, WikiReview, build_change

LIVE_WIKI_SCOPE = "wiki-sandbox-public-source"
LIVE_WIKI_DIR = Path(".local/agent_p3/wiki-live")


class WikiSandbox:
    def __init__(self, repository, *, sources, seed=None, permit=None):
        self.mode = "MOCK"
        if permit is not None:
            if not isinstance(permit, CandidatePermit) or not permit.project_root or permit.scope != LIVE_WIKI_SCOPE:
                raise ValueError("wiki_requires_live_sandbox_permit")
            directory = (Path(permit.project_root) / LIVE_WIKI_DIR / str(UUID(permit.authorization_id))).resolve()
            if (Path(repository.path).resolve() != directory / "sandbox.sqlite3"
                    or seed is not None and Path(seed).resolve() != directory / "seed"):
                raise ValueError("wiki_live_paths_must_be_isolated")
            self.mode = "LIVE"
        self.repository = repository
        self.sources = sources
        with self._transaction() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS wiki_versions (
                version INTEGER PRIMARY KEY, parent INTEGER, snapshot TEXT NOT NULL,
                digest TEXT NOT NULL, audit TEXT NOT NULL)""")
            db.execute("""CREATE TABLE IF NOT EXISTS wiki_scopes (
                task_id TEXT PRIMARY KEY, task_revision INTEGER, article_id TEXT NOT NULL)""")
            db.execute("""CREATE TABLE IF NOT EXISTS wiki_candidates (
                candidate_id TEXT PRIMARY KEY, task_id TEXT NOT NULL, packet TEXT NOT NULL,
                outcome TEXT)""")
            row = db.execute("SELECT COUNT(*) FROM wiki_versions").fetchone()
            if row[0] == 0:
                if seed is None:
                    raise ValueError("wiki_seed_required")
                articles = ArticleStore(seed, source_store=sources)
                bodies = {}
                for page in articles.pages.values():
                    # Flat, catalog-owned paths only. No model-supplied filenames.
                    if page.markdown_file != f"{page.article_id}.md":
                        raise ValueError("wiki_seed_requires_flat_article_paths")
                    bodies[page.markdown_file] = (articles.root / page.markdown_file).read_bytes().decode()
                snapshot = {"manifest": articles.manifest, "bodies": bodies, "mechanisms": {}}
                self._check_sources(snapshot, verify=True)
                self._validate_catalog(snapshot)
                self._append(db, None, snapshot, {"mode": self.mode, "operation": "seed"})
            elif seed is not None:
                raise ValueError("wiki_sandbox_already_seeded")
            _, snapshot = self._read(db)
            self._check_sources(snapshot)
            if self._history_mode(db) != self.mode:
                raise ValueError("wiki_sandbox_mode_mismatch")

    def _transaction(self):
        return self.repository._transaction()

    @staticmethod
    def _history_mode(db):
        row = db.execute("SELECT audit FROM wiki_versions ORDER BY version LIMIT 1").fetchone()
        return json.loads(row[0])["mode"]

    @staticmethod
    def _binding(version, digest):
        return fingerprint({"wiki_version": version, "snapshot_sha256": digest})

    def _read(self, db, version=None):
        if version is None:
            row = db.execute("SELECT version,snapshot,digest FROM wiki_versions "
                             "ORDER BY version DESC LIMIT 1").fetchone()
        else:
            row = db.execute("SELECT version,snapshot,digest FROM wiki_versions "
                             "WHERE version=?", (version,)).fetchone()
        if row is None:
            raise KeyError("wiki_version_not_found")
        number, data, digest = row
        snapshot = json.loads(data)
        if fingerprint(snapshot) != digest:
            raise ValueError("wiki_snapshot_integrity_failed")
        return {"version": number, "sha256": digest,
                "binding": self._binding(number, digest)}, snapshot

    @staticmethod
    def _append(db, parent, snapshot, audit):
        digest = fingerprint(snapshot)
        with closing(db.execute(
                "INSERT INTO wiki_versions(parent,snapshot,digest,audit) VALUES (?,?,?,?)",
                (parent, json.dumps(snapshot, ensure_ascii=False), digest,
                 json.dumps(audit, ensure_ascii=False)))) as cursor:
            version = cursor.lastrowid
        return {"version": version, "sha256": digest, "binding": WikiSandbox._binding(version, digest)}

    def _check_sources(self, snapshot, *, verify=False):
        try:
            if snapshot["manifest"]["source_binding"] != self.sources.binding():
                raise ValueError("wiki_original_catalog_changed")
            if verify:
                self.sources.verify_sources()
        except (ValueError, OSError) as error:
            raise ProviderError("task_source_binding_changed") from error

    def snapshot(self):
        with self._transaction() as db:
            version, snapshot = self._read(db)
            self._check_sources(snapshot)
            return version, snapshot

    def binding(self):
        return self.snapshot()[0]["binding"]

    def _read_for_task(self, db, task_id, owner_id):
        task, primary = self._task(db, task_id, owner_id)
        self.repository._check(task)
        head, snapshot = self._read(db)
        if task.source_binding != head["binding"]:
            raise ProviderError("task_source_binding_changed")
        self._check_sources(snapshot, verify=True)
        return task, primary, head, snapshot

    def read_article(self, task_id, owner_id, article_id, *, offset=0, characters=2000):
        with self._transaction() as db:
            _, _, head, snapshot = self._read_for_task(db, task_id, owner_id)
            for row in snapshot["manifest"]["articles"]:
                if row["article_id"] == article_id:
                    text = snapshot["bodies"][row["markdown_file"]]
                    end = min(offset + characters, len(text))
                    return {"article_id": article_id, "version": row["sha256"],
                            "wiki_version": head["version"], "text": text[offset:end],
                            "partial": offset > 0 or end < len(text),
                            "source_chunk_ids": row["source_chunk_ids"]}
            return None

    def read_source(self, task_id, owner_id, chunk_id):
        with self._transaction() as db:
            self._read_for_task(db, task_id, owner_id)
            chunk = self.sources.chunks.get(chunk_id)
            if chunk is None:
                return None
            return {"chunk_id": chunk.chunk_id, "text": chunk.text, "source_id": chunk.source_id,
                    "version": chunk.source_sha256, "locator": chunk.locator, "section": chunk.section}

    def _validate_catalog(self, snapshot):
        # Use the same validator as ordinary Wiki reads. This directory is
        # disposable and never served; a crash cannot make it the active Wiki.
        with TemporaryDirectory(prefix="wiki-catalog-", dir=self.repository.path.parent) as directory:
            root = Path(directory)
            for filename, text in snapshot["bodies"].items():
                if Path(filename).name != filename or not filename.endswith(".md"):
                    raise ValueError("wiki_catalog_path_invalid")
                (root / filename).write_bytes(text.encode())
            (root / "manifest.json").write_text(
                json.dumps(snapshot["manifest"], ensure_ascii=False), encoding="utf8")
            ArticleStore(root, source_store=self.sources)

    def scope_task(self, task_id, owner_id, *, article_id):
        """The host selects a primary article from the task's existing context."""
        with self._transaction() as db:
            task = self.repository._read(db, task_id, owner_id)
            head, snapshot = self._read(db)
            self._check_sources(snapshot)
            if task.mode != self.mode or task.status != "queued" or task.source_binding != head["binding"]:
                raise ValueError("wiki_requires_queued_sandbox_task")
            if article_id not in {row["article_id"] for row in snapshot["manifest"]["articles"]}:
                raise ValueError("wiki_task_article_unknown")
            db.execute("INSERT INTO wiki_scopes VALUES (?,?,?)", (task_id, task.revision, article_id))

    def _task(self, db, task_id, owner_id):
        task = self.repository._read(db, task_id, owner_id)
        if task.mode != self.mode:
            raise ValueError("wiki_requires_matching_task_mode")
        scope = db.execute("SELECT article_id,task_revision FROM wiki_scopes WHERE task_id=?",
                           (task_id,)).fetchone()
        if scope is None or task.revision != scope[1]:
            raise ValueError("wiki_task_scope_missing_or_stale")
        return task, scope[0]

    def stage(self, task_id, owner_id, change):
        change = WikiChange.model_validate(change.model_dump() if isinstance(change, WikiChange) else change)
        with self._transaction() as db:
            task, primary, head, snapshot = self._read_for_task(db, task_id, owner_id)
            candidate, targets, refs, diff = build_change(
                snapshot, change, primary_article=primary, sources=self.sources, binding=head["binding"],
                mode=self.mode)
            self._validate_catalog(candidate)
            context_ids = {primary, *(a.article_id for a in change.articles)}
            rows = {r["article_id"]: r for r in snapshot["manifest"]["articles"]}
            context_ids.update(related for i in tuple(context_ids) for related in rows[i]["related"])
            changed = {a.article_id for a in change.articles}
            review = {"mode": self.mode, "task_id": task_id, "revision": task.revision,
                      "original_goal": task.original_goal or task.goal, "base": head,
                      "change": change.model_dump(), "targets": targets, "diff": diff,
                      "context": {i: {"body": snapshot["bodies"][rows[i]["markdown_file"]],
                                      "mechanism": snapshot["mechanisms"].get(i)}
                                  for i in sorted(context_ids)},
                      "proposed": {i: {"body": candidate["bodies"][rows[i]["markdown_file"]],
                                       "mechanism": candidate["mechanisms"].get(i)}
                                   for i in sorted(changed)},
                      "source_refs": refs, "candidate_snapshot_sha256": fingerprint(candidate)}
            identifier = str(uuid4())
            packet = {"review": review, "candidate": candidate}
            db.execute("INSERT INTO wiki_candidates VALUES (?,?,?,NULL)",
                       (identifier, task_id, json.dumps(packet, ensure_ascii=False)))
            return {"candidate_id": identifier, "candidate_sha256": fingerprint(review),
                    "base_version": head["version"], "targets": targets, "mode": self.mode}

    @staticmethod
    def _candidate(db, task, candidate_id):
        row = db.execute("SELECT packet,outcome FROM wiki_candidates WHERE candidate_id=? AND task_id=?",
                         (candidate_id, task.task_id)).fetchone()
        if row is None:
            raise KeyError("wiki_candidate_not_found")
        packet = json.loads(row[0])
        if packet["review"]["revision"] != task.revision:
            raise ValueError("wiki_candidate_revision_changed")
        if fingerprint(packet["candidate"]) != packet["review"]["candidate_snapshot_sha256"]:
            raise ValueError("wiki_candidate_integrity_failed")
        return packet, json.loads(row[1]) if row[1] else None

    @staticmethod
    def _require_idle(db, head):
        # The existing runtime can finalize without a fresh read. Avoid
        # switching the head under a running reader of this exact sandbox.
        for (data,) in db.execute("SELECT data FROM tasks"):
            task = TaskRecord.model_validate_json(data)
            if task.status == "running" and task.source_binding == head["binding"]:
                raise ProviderError("wiki_sandbox_has_running_reader")

    def inspect(self, task_id, owner_id, candidate_id):
        """Host review material includes original excerpts, old context and full diff."""
        with self._transaction() as db:
            task, _ = self._task(db, task_id, owner_id)
            packet, outcome = self._candidate(db, task, candidate_id)
            review = packet["review"]
            _, snapshot = self._read(db)
            self._check_sources(snapshot, verify=True)
            return review | {"candidate_sha256": fingerprint(review), "outcome": outcome,
                             "sources": [self.sources.chunks[i].model_dump()
                                         for i in review["source_refs"]]}

    def decide(self, task_id, owner_id, candidate_id, *, review):
        """Host only. Persist the exact review and result with the version switch."""
        if not isinstance(review, WikiReview) or review.mode != self.mode:
            raise ValueError("wiki_host_review_required")
        review = WikiReview.model_validate(review.model_dump())
        with self._transaction() as db:
            task, _ = self._task(db, task_id, owner_id)
            packet, prior = self._candidate(db, task, candidate_id)
            if prior is not None:
                if prior["review"] != review.model_dump():
                    raise ValueError("wiki_candidate_already_decided")
                return prior
            if task.status != "completed":
                raise ValueError("wiki_candidate_requires_completed_task")
            head, snapshot = self._read(db)
            bound = packet["review"]
            result = {"mode": self.mode, "candidate_id": candidate_id, "review": review.model_dump(),
                      "base_version": bound["base"]["version"], "version": None}
            reason = review.rejection(fingerprint(bound), set(bound["targets"]))
            if reason is None and bound["base"] != head:
                reason = "task_source_binding_changed"
            if reason is None and bound["original_goal"] != (task.original_goal or task.goal):
                reason = "wiki_task_goal_changed"
            try:
                self._check_sources(snapshot, verify=True)
            except ProviderError as error:
                reason = str(error)
            if reason:
                result.update(status="rejected", reason=reason)
            else:
                self._require_idle(db, head)
                version = self._append(db, head["version"], packet["candidate"], {
                    "mode": self.mode, "operation": "commit", "candidate_id": candidate_id,
                    "task_id": task_id})
                result.update(status="committed", version=version)
            db.execute("UPDATE wiki_candidates SET outcome=? WHERE candidate_id=?",
                       (json.dumps(result, ensure_ascii=False), candidate_id))
            return result

    def rollback(self, *, expected_version, reason):
        """Restore the parent snapshot as a new version, preventing stale replays."""
        if not isinstance(reason, str) or not reason.strip() or len(reason) > 600:
            raise ValueError("wiki_rollback_reason_required")
        with self._transaction() as db:
            head, snapshot = self._read(db)
            if head["version"] != expected_version:
                raise ProviderError("task_source_binding_changed")
            parent, = db.execute("SELECT parent FROM wiki_versions WHERE version=?",
                                 (expected_version,)).fetchone()
            if parent is None:
                raise ValueError("wiki_version_has_no_parent")
            self._require_idle(db, head)
            _, prior = self._read(db, parent)
            self._check_sources(snapshot, verify=True)
            self._check_sources(prior)
            return self._append(db, expected_version, prior, {
                "mode": self.mode, "operation": "rollback", "restored_version": parent, "reason": reason})

    def history(self):
        with self._transaction() as db:
            return [{"version": v, "parent": parent, "sha256": digest, **json.loads(audit)}
                    for v, parent, digest, audit in db.execute(
                        "SELECT version,parent,digest,audit FROM wiki_versions ORDER BY version")]

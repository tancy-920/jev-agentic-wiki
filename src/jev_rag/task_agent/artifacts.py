"""Local artifact IDs, ownership and content bindings. Models never select paths."""

import hashlib
import json
from pathlib import Path
from uuid import uuid4


class ArtifactStore:
    MEDIA = {"image/svg+xml": ".svg", "application/json": ".json", "text/plain": ".txt"}

    def __init__(self, root, repository):
        self.root, self.repository = Path(root).resolve(), repository
        self.root.mkdir(parents=True, exist_ok=True)
        with repository._transaction() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS task_artifacts (
                id TEXT PRIMARY KEY, task_id TEXT NOT NULL, revision INTEGER NOT NULL,
                data TEXT NOT NULL)""")

    def _path(self, relative):
        path = (self.root / relative).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError("artifact_path_invalid")
        return path

    def put(self, task_id, owner_id, *, content: bytes, media_type, kind, source_refs=(), bindings=None):
        if (type(content) is not bytes or not 0 < len(content) <= 2_000_000
                or media_type not in self.MEDIA or kind not in {"diagram", "table", "matrix", "text", "json"}):
            raise ValueError("bounded_trusted_artifact_required")
        if bindings is not None:
            allowed = {"spec_sha256", "template_sha256", "cache_key", "goal_sha256", "delivery"}
            if (not isinstance(bindings, dict) or set(bindings) - allowed
                    or any(type(v) is not str or len(v) > 256 for v in bindings.values())):
                raise ValueError("artifact_bindings_invalid")
        identifier = str(uuid4())
        with self.repository._transaction() as db:
            task = self.repository._read(db, task_id, owner_id)
            self.repository._check(task)
            relative = f"{task.task_id}/{task.revision}/{identifier}{self.MEDIA[media_type]}"
            path = self._path(relative)
            path.parent.mkdir(parents=True, exist_ok=True)
            # Recheck after mkdir as a defense against pre-existing path aliases.
            path = self._path(relative)
            temp = path.with_suffix(".tmp")
            temp.write_bytes(content)
            temp.replace(path)
            record = {"artifact_id": identifier, "task_id": task.task_id, "revision": task.revision,
                      "source_binding": task.source_binding, "source_refs": list(source_refs),
                      "sha256": hashlib.sha256(content).hexdigest(), "media_type": media_type,
                      "kind": kind, "path": relative, "mode": task.mode}
            if bindings is not None:
                record["bindings"] = bindings
            db.execute("INSERT INTO task_artifacts VALUES (?,?,?,?)",
                       (identifier, task.task_id, task.revision, json.dumps(record)))
            self.repository._save(db, task, "artifact_created", {"artifact_id": identifier})
        return self.public(record, task)

    @staticmethod
    def public(record, task):
        return {key: value for key, value in record.items() if key != "path"} | {
            "stale": record["revision"] != task.revision or record["source_binding"] != task.source_binding}

    def list(self, task_id, owner_id, session_id):
        task = self.repository.get(task_id, owner_id, session_id)
        with self.repository._transaction() as db:
            return [self.public(json.loads(row[0]), task) for row in db.execute(
                "SELECT data FROM task_artifacts WHERE task_id=? ORDER BY rowid", (task_id,))]

    def read(self, artifact_id, task_id, owner_id, session_id):
        task = self.repository.get(task_id, owner_id, session_id)
        with self.repository._transaction() as db:
            row = db.execute("SELECT data FROM task_artifacts WHERE id=? AND task_id=?",
                             (artifact_id, task_id)).fetchone()
        if row is None:
            raise KeyError("artifact_not_found")
        record = json.loads(row[0])
        try:
            with self._path(record["path"]).open("rb") as stream:
                content = stream.read(2_000_001)
        except OSError:
            raise ValueError("artifact_unavailable") from None
        if hashlib.sha256(content).hexdigest() != record["sha256"]:
            raise ValueError("artifact_content_changed")
        return self.public(record, task), content

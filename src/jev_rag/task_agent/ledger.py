"""Local, transactional shared counters. Restoring state never sends requests.

Ordinary service tasks are MOCK-only; the explicit candidate entrypoint owns LIVE.
A durable pre-send reservation is never refunded on
crash: interrupted/ambiguous operations need explicit reconciliation, not replay.
It is not a live grant or a replacement for the existing LiveGate/receipt.
"""

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from threading import RLock
from uuid import uuid4

from jev_rag.agent.contracts import ProviderError

from .contracts import TaskLimits, TaskRecord


class TaskLedger:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = RLock()
        with self._transaction() as db:
            db.execute("CREATE TABLE IF NOT EXISTS tasks (id TEXT PRIMARY KEY, data TEXT NOT NULL)")
            db.execute("""CREATE TABLE IF NOT EXISTS events (
                seq INTEGER PRIMARY KEY, task_id TEXT NOT NULL, kind TEXT NOT NULL,
                data TEXT NOT NULL)""")

    @contextmanager
    def _transaction(self):
        with self.lock, sqlite3.connect(self.path, timeout=10) as db:
            db.execute("BEGIN IMMEDIATE")
            yield db

    @staticmethod
    def _read(db, task_id, owner_id):
        row = db.execute("SELECT data FROM tasks WHERE id=?", (task_id,)).fetchone()
        if row is None:
            raise KeyError("task_not_found")
        task = TaskRecord.model_validate_json(row[0])
        if task.owner_id != owner_id:
            raise KeyError("task_not_found")
        return task

    @staticmethod
    def _save(db, task, kind, data=None):
        db.execute("UPDATE tasks SET data=? WHERE id=?", (task.model_dump_json(), task.task_id))
        db.execute("INSERT INTO events(task_id,kind,data) VALUES (?,?,?)",
                   (task.task_id, kind, json.dumps(data or {})))

    def create(self, *, owner_id, goal, source_binding, limits: TaskLimits, mode="MOCK"):
        if not isinstance(owner_id, str) or not owner_id.strip():
            raise ValueError("owner required")
        task = TaskRecord(task_id=str(uuid4()), owner_id=owner_id, goal=goal,
                          source_binding=source_binding, limits=limits, mode=mode)
        with self._transaction() as db:
            db.execute("INSERT INTO tasks VALUES (?,?)", (task.task_id, task.model_dump_json()))
            self._save(db, task, "created", {"mode": mode})
        return task

    def read(self, task_id, owner_id):
        with self._transaction() as db:
            return self._read(db, task_id, owner_id)

    def start(self, task_id, owner_id, source_binding):
        with self._transaction() as db:
            task = self._read(db, task_id, owner_id)
            if task.status != "queued":
                raise ProviderError("task_not_queued_explicit_resume_required")
            if task.source_binding != source_binding:
                raise ProviderError("task_source_binding_changed")
            self._save(db, task.model_copy(update={"status": "running"}), "started")

    @staticmethod
    def _check(task):
        if task.status != "running" or task.stop_reason:
            raise ProviderError(task.stop_reason or "task_not_running")

    def check(self, task_id, owner_id):
        self._check(self.read(task_id, owner_id))

    def consume(self, task_id, owner_id, kind):
        """Every specialist shares these counters; no tool gets fresh allowances."""
        if kind not in {"iterations", "retrievals", "repairs", "model_calls"}:
            raise ValueError("unknown shared counter")
        with self._transaction() as db:
            task = self._read(db, task_id, owner_id)
            self._check(task)
            value = getattr(task, kind)
            if value >= getattr(task.limits, kind):
                raise ProviderError("task_" + kind + "_exhausted")
            task = task.model_copy(update={kind: value + 1})
            self._save(db, task, "reserved_" + kind, {"used": value + 1})

    def finish(self, task_id, owner_id, *, status, reason=None, answer=None):
        with self._transaction() as db:
            task = self._read(db, task_id, owner_id)
            # Safely collected in-flight results cannot overwrite cancellation.
            if task.status == "cancelled":
                return
            if task.status != "running":
                raise ProviderError("task_not_running")
            task = TaskRecord.model_validate(task.model_dump() | {
                "status": status, "stop_reason": reason, "answer": answer})
            self._save(db, task, "finished", {"status": status, "reason": reason, "revision": task.revision})

    def cancel(self, task_id, owner_id):
        with self._transaction() as db:
            task = self._read(db, task_id, owner_id)
            if task.status not in {"completed", "failed", "cancelled"}:
                self._save(db, task.model_copy(update={
                    "status": "cancelled", "stop_reason": "user_cancelled"}), "cancelled")

    def interrupt_running(self, *, include_queued=False):
        """Call once at process startup, before workers; does not replay anything."""
        with self._transaction() as db:
            for (data,) in db.execute("SELECT data FROM tasks").fetchall():
                task = TaskRecord.model_validate_json(data)
                if task.status == "running" or (include_queued and task.status == "queued"):
                    self._save(db, task.model_copy(update={"status": "interrupted"}),
                               "interrupted")

    def resume(self, task_id, owner_id, *, explicit=False, source_binding):
        with self._transaction() as db:
            task = self._read(db, task_id, owner_id)
            if explicit is not True:
                raise ProviderError("explicit_task_resume_required")
            if task.status not in {"interrupted", "waiting_user", "waiting_approval"}:
                raise ProviderError("task_not_resumable")
            if task.source_binding != source_binding:
                raise ProviderError("task_source_binding_changed")
            if (task.model_calls >= task.limits.model_calls
                    or task.iterations >= task.limits.iterations):
                raise ProviderError("task_budget_exhausted")
            self._save(db, task.model_copy(update={"status": "queued"}), "resume_authorized")

    def record_call(self, task_id, owner_id, record):
        with self._transaction() as db:
            task = self._read(db, task_id, owner_id)
            self._save(db, task, "model_receipt", record)

    def reserve_verification_format_repair(self, task_id, owner_id):
        """One grammar correction per task revision, separate from content repair."""
        with self._transaction() as db:
            task = self._read(db, task_id, owner_id)
            self._check(task)
            existing = db.execute("SELECT data FROM events WHERE task_id=? AND kind=?",
                                  (task_id, "verification_format_repair_reserved")).fetchall()
            if any(json.loads(row[0]).get("revision") == task.revision for row in existing):
                return False
            self._save(db, task, "verification_format_repair_reserved", {"revision": task.revision})
            return True

    def record_observation(self, task_id, owner_id, *, name, observation):
        with self._transaction() as db:
            task = self._read(db, task_id, owner_id)
            self._save(db, task, "tool_observation", {
                "name": name, "status": observation.status, "error_code": observation.error_code,
                "source_refs": observation.source_refs, "artifact_refs": observation.artifact_refs,
                "revision": task.revision})

    def events(self, task_id, owner_id):
        with self._transaction() as db:
            self._read(db, task_id, owner_id)
            return [{"kind": kind, "data": json.loads(data)} for kind, data in db.execute(
                "SELECT kind,data FROM events WHERE task_id=? ORDER BY seq", (task_id,))]

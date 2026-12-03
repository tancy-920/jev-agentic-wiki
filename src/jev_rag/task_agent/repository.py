"""Transactional task commands, idempotency and version-bound MOCK continuation.

Approval here only resumes the finite offline task. It is never a live grant,
ground-truth attestation, scientific experiment authorization or Wiki-write permit.
"""

import hashlib
import json
from uuid import uuid4

from jev_rag.agent.contracts import ProviderError

from .contracts import TaskRecord
from .ledger import TaskLedger


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


class TaskRepository(TaskLedger):
    def __init__(self, path):
        super().__init__(path)
        with self._transaction() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS commands (
                owner TEXT NOT NULL, session TEXT NOT NULL, request TEXT NOT NULL,
                fingerprint TEXT NOT NULL, task_id TEXT NOT NULL,
                PRIMARY KEY(owner,session,request))""")
            db.execute("CREATE TABLE IF NOT EXISTS task_control (key TEXT PRIMARY KEY, data TEXT)")

    def all_records(self):
        """Host-only recovery inventory; never exposed as an unscoped API."""
        with self._transaction() as db:
            return [TaskRecord.model_validate_json(row[0])
                    for row in db.execute("SELECT data FROM tasks")]

    def control(self, key, *, value=None, write=False):
        with self._transaction() as db:
            if write:
                db.execute("INSERT OR REPLACE INTO task_control VALUES (?,?)",
                           (key, json.dumps(value)))
            row = db.execute("SELECT data FROM task_control WHERE key=?", (key,)).fetchone()
            return json.loads(row[0]) if row else None

    def block_queued(self, task_id, owner_id, reason):
        with self._transaction() as db:
            task = self._read(db, task_id, owner_id)
            if task.status == "queued":
                self._save(db, task.model_copy(update={"status": "blocked", "stop_reason": reason}),
                           "blocked_before_execution", {"reason": reason})

    def _replay(self, db, owner_id, session_id, request_id, payload):
        existing = db.execute("""SELECT fingerprint,task_id FROM commands
            WHERE owner=? AND session=? AND request=?""", (owner_id, session_id, request_id)).fetchone()
        if existing:
            if existing[0] != fingerprint(payload):
                raise ValueError("request_id_payload_conflict")
            return self._read(db, existing[1], owner_id)
        return None

    @staticmethod
    def _command(db, task, request_id, payload):
        db.execute("INSERT INTO commands VALUES (?,?,?,?,?)",
                   (task.owner_id, task.session_id, request_id, fingerprint(payload), task.task_id))

    @staticmethod
    def _session(task, session_id):
        if task.session_id != session_id:
            raise KeyError("task_not_found")

    def submit(self, *, owner_id, session_id, request_id, goal, source_binding, limits):
        payload = {"action": "submit", "goal": goal, "source_binding": source_binding,
                   "limits": limits.model_dump()}
        with self._transaction() as db:
            replay = self._replay(db, owner_id, session_id, request_id, payload)
            if replay:
                return replay, False
            task = TaskRecord(task_id=str(uuid4()), owner_id=owner_id, session_id=session_id,
                original_goal=goal, goal=goal, source_binding=source_binding, limits=limits)
            db.execute("INSERT INTO tasks VALUES (?,?)", (task.task_id, task.model_dump_json()))
            self._save(db, task, "created", {"mode": "MOCK", "revision": 1})
            self._command(db, task, request_id, payload)
            return task, True

    def get(self, task_id, owner_id, session_id):
        task = self.read(task_id, owner_id)
        self._session(task, session_id)
        return task

    def cancel_command(self, task_id, owner_id, session_id, request_id):
        payload = {"action": "cancel", "task_id": task_id}
        with self._transaction() as db:
            replay = self._replay(db, owner_id, session_id, request_id, payload)
            if replay:
                return replay
            task = self._read(db, task_id, owner_id)
            self._session(task, session_id)
            if task.status not in {"completed", "failed", "cancelled"}:
                task = task.model_copy(update={"status": "cancelled", "stop_reason": "user_cancelled"})
                self._save(db, task, "cancelled")
            self._command(db, task, request_id, payload)
            return task

    def wait_proposal(self, task_id, owner_id):
        with self._transaction() as db:
            task = self._read(db, task_id, owner_id)
            if task.status != "waiting_approval" or task.pending_approval:
                return task
            content = {"scope": "MOCK continuation only; no spending or knowledge writes",
                       "task_id": task.task_id, "revision": task.revision,
                       "source_binding": task.source_binding, "proposal": task.answer,
                       "remaining_calls": task.limits.model_calls - task.model_calls}
            proposal = {"version": 1, "hash": fingerprint(content), "content": content,
                        "decision": "pending"}
            task = task.model_copy(update={"pending_approval": proposal})
            self._save(db, task, "approval_proposed", {"proposal": proposal})
            return task

    def continue_command(self, task_id, owner_id, session_id, request_id, *, source_binding,
                         goal=None, proposal_hash=None, approved=None):
        payload = {"action": "continue", "task_id": task_id, "goal": goal,
                   "proposal_hash": proposal_hash, "approved": approved}
        with self._transaction() as db:
            replay = self._replay(db, owner_id, session_id, request_id, payload)
            if replay:
                return replay, False
            task = self._read(db, task_id, owner_id)
            self._session(task, session_id)
            resumable_provider = task.status == "blocked" and task.stop_reason in {
                "provider_response_failure", "task_provider_stopped"}
            if (task.status not in {"interrupted", "waiting_user", "waiting_approval", "completed"}
                    and not resumable_provider):
                raise ProviderError("task_not_resumable")
            if task.source_binding != source_binding:
                raise ProviderError("task_source_binding_changed")
            if task.status == "waiting_approval":
                proposal = task.pending_approval
                if (goal is not None or proposal is None or proposal_hash != proposal["hash"]
                        or proposal["decision"] != "pending" or type(approved) is not bool):
                    raise ValueError("exact_pending_proposal_decision_required")
                # A proposal also binds the task's current source/revision/budget.
                expected = proposal["content"]
                if (fingerprint(expected) != proposal["hash"]
                        or expected["revision"] != task.revision
                        or expected["source_binding"] != task.source_binding
                        or expected["remaining_calls"] != task.limits.model_calls-task.model_calls):
                    raise ValueError("approval_proposal_stale")
                proposal = proposal | {"decision": "approved" if approved else "denied"}
                task = task.model_copy(update={"pending_approval": proposal})
                if not approved:
                    task = task.model_copy(update={"status": "blocked", "stop_reason": "approval_denied"})
                    self._save(db, task, "approval_denied")
                    self._command(db, task, request_id, payload)
                    return task, False
            elif proposal_hash is not None or approved is not None:
                raise ValueError("no_pending_approval")
            if task.status == "completed" and goal is None:
                raise ValueError("new_goal_required_after_completion")
            if task.model_calls >= task.limits.model_calls:
                raise ProviderError("task_model_calls_exhausted")
            previous_goal = task.goal
            update = {"status": "queued", "stop_reason": None, "answer": None}
            if goal is not None:
                # A real user revision starts a bounded segment, sharing the same
                # physical call cap. Approval/resume alone never resets counters.
                update |= {"goal": goal, "revision": task.revision + 1, "iterations": 0,
                           "retrievals": 0, "repairs": 0, "pending_approval": None}
            elif task.iterations >= task.limits.iterations:
                raise ProviderError("task_iterations_exhausted")
            task = TaskRecord.model_validate(task.model_dump() | update)
            self._save(db, task, "user_revision" if goal is not None else "explicit_continue",
                       {"revision": task.revision, "proposal_hash": proposal_hash, "approved": approved,
                        "previous_goal": previous_goal, "goal": task.goal})
            self._command(db, task, request_id, payload)
            return task, True

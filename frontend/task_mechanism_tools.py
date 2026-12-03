"""Task-local candidate handles and deterministic rendering. No active Wiki writes."""

import hashlib
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict

from frontend.task_agent_adapter import ControlledTaskTool
from jev_rag.task_agent.contracts import ToolObservation
from jev_rag.task_agent.mechanisms import MechanismSpec, check_integrity
from jev_rag.task_agent.rendering import RenderError, render


class StageMechanism(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    spec: MechanismSpec


class RenderMechanism(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    candidate_id: str
    backend: Literal["svg", "origin"] = "svg"


def mechanism_tools(*, ledger, task, artifacts, chunks, source_binding, allow_drafts=False,
                    review_lookup=None):
    """Writes are confined to this task's immutable artifacts, never model paths.

    These two host-owned tools create task candidates/derived artifacts, not Wiki.
    No approval/verification result is accepted from the model's tool arguments.
    """

    def current():
        ledger.check(task.task_id, task.owner_id)
        row = ledger.read(task.task_id, task.owner_id)
        if source_binding() != row.source_binding:
            raise ValueError("task_source_binding_changed")
        return row

    def stage_mechanism(spec):
        row = current()
        if not isinstance(spec, MechanismSpec):
            spec = MechanismSpec.model_validate(spec)
        integrity = check_integrity(spec, chunks=chunks, source_binding=row.source_binding)
        if not integrity.passed:
            return ToolObservation(status="error", result={"errors": integrity.errors},
                                   error_code="mechanism_integrity_failed")
        refs = sorted({r.chunk_id for t in spec.targets().values() for r in t.sources})
        artifact = artifacts.put(task.task_id, task.owner_id, content=spec.model_dump_json().encode(),
            media_type="application/json", kind="json", source_refs=refs,
            bindings={"spec_sha256": spec.digest(), "delivery": "candidate_not_accepted"})
        return ToolObservation(status="ok", result={"candidate_id": artifact["artifact_id"],
            "spec_sha256": spec.digest(), "integrity_passed": True, "semantic_accepted": False},
            source_refs=refs[:20], artifact_refs=[artifact["artifact_id"]], next_actions=["render_mechanism"])

    def render_mechanism(candidate_id, backend="svg"):
        row = current()
        candidate_id = str(UUID(candidate_id))
        if backend != "svg":
            return ToolObservation(status="unavailable", result={}, error_code="render_backend_unavailable",
                                   next_actions=["render_mechanism"])
        metadata, content = artifacts.read(str(candidate_id), row.task_id, row.owner_id, row.session_id)
        if (metadata["stale"] or metadata["kind"] != "json"
                or metadata.get("bindings", {}).get("delivery") != "candidate_not_accepted"):
            return ToolObservation(status="error", result={}, error_code="candidate_stale_or_invalid")
        spec = MechanismSpec.model_validate_json(content)
        integrity = check_integrity(spec, chunks=chunks, source_binding=row.source_binding)
        review = review_lookup(spec.digest(), row) if review_lookup else None
        preview = allow_drafts is True and row.mode == "MOCK"
        if review is None and not preview:
            return ToolObservation(status="error", result={}, error_code="semantic_review_required",
                                   next_actions=["request_semantic_review"])
        try:
            drawings = [render(spec, integrity=integrity, original_goal=row.goal, width=width,
                               review=review, verified=not preview) for width in [860, 320]]
        except (RenderError, ValueError) as error:
            return ToolObservation(status="error", result={}, error_code=str(error))
        # Rendering may finish after cancellation or a source change.
        current()
        stored, refs = [], sorted({r.chunk_id for t in spec.targets().values() for r in t.sources})
        existing = artifacts.list(row.task_id, row.owner_id, row.session_id)
        for drawing in drawings:
            cached = next((a for a in existing if not a["stale"] and a.get("bindings", {}).get(
                "cache_key") == drawing.cache_key), None)
            if cached:
                artifacts.read(cached["artifact_id"], row.task_id, row.owner_id, row.session_id)
                stored.append(cached)
            else:
                stored.append(artifacts.put(row.task_id, row.owner_id, content=drawing.svg.encode(),
                    media_type="image/svg+xml", kind="diagram", source_refs=refs,
                    bindings={"spec_sha256": spec.digest(), "template_sha256": drawing.template_sha256,
                        "cache_key": drawing.cache_key, "goal_sha256": hashlib.sha256(row.goal.encode()).hexdigest(),
                        "delivery": "preview_draft" if preview else "semantic_checked_not_ground_truth"}))
        return ToolObservation(status="ok", result={"delivery": "preview_draft" if preview else "semantic_checked",
            "spec_sha256": spec.digest(), "description": drawings[0].description[:3000],
            "description_partial": len(drawings[0].description) > 3000,
            "artifact_count": len(stored), "additional_model_calls": 0}, source_refs=refs[:20],
            artifact_refs=[a["artifact_id"] for a in stored])

    return [ControlledTaskTool("stage_mechanism", "Store a source-mapped mechanism candidate in this task.",
                              StageMechanism, stage_mechanism, effect="task_artifact"),
            ControlledTaskTool("render_mechanism", "Render a known candidate; Origin may be unavailable.",
                              RenderMechanism, render_mechanism, effect="task_artifact")]

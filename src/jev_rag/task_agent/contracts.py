"""Host-owned limits and closed model choices for the task-agent prototype."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

TaskStatus = Literal[
    "queued", "running", "waiting_user", "waiting_approval", "blocked",
    "completed", "failed", "cancelled", "interrupted",
]


class ClosedModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class TaskLimits(ClosedModel):
    iterations: int = Field(default=5, ge=1, le=5)
    retrievals: int = Field(default=2, ge=0, le=2)
    repairs: int = Field(default=1, ge=0, le=1)
    model_calls: int = Field(ge=1, le=100)


class TaskRecord(ClosedModel):
    task_id: str
    owner_id: str
    session_id: str = "MOCK-default"
    revision: int = Field(default=1, ge=1)
    original_goal: str | None = None
    pending_approval: dict | None = None
    goal: str = Field(min_length=1, max_length=6000)
    source_binding: str = Field(min_length=1, max_length=256)
    mode: Literal["MOCK", "LIVE"] = "MOCK"
    status: TaskStatus = "queued"
    limits: TaskLimits
    iterations: int = 0
    retrievals: int = 0
    repairs: int = 0
    model_calls: int = 0
    stop_reason: str | None = None
    answer: str | None = None


class ToolChoice(ClosedModel):
    name: str = Field(pattern=r"^[a-z][a-z0-9_]{0,63}$")
    arguments: dict


class AgentChoice(ClosedModel):
    """A JSON action envelope, not a native provider tool-call claim."""

    kind: Literal["tool", "final", "waiting_user", "waiting_approval"]
    tool: ToolChoice | None
    answer: str | None = Field(max_length=12000)

    @model_validator(mode="after")
    def consistent_choice(self):
        if self.kind == "tool":
            if self.tool is None or self.answer is not None:
                raise ValueError("one tool choice without answer required")
        elif self.tool is not None or not self.answer or not self.answer.strip():
            raise ValueError("final/wait choice requires text and no tool")
        return self


class ToolObservation(ClosedModel):
    status: Literal["ok", "empty", "error", "unavailable"]
    result: dict
    source_refs: list[str] = Field(default_factory=list, max_length=20)
    artifact_refs: list[str] = Field(default_factory=list, max_length=20)
    error_code: str | None = None
    next_actions: list[str] = Field(default_factory=list, max_length=8)

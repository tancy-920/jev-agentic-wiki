"""Run a scoped JEV intent decision through the normal workbench tools."""

import re
from typing import ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field

from frontend.workspace_agent import TEXT_ONLY
from frontend.workspace_planning import WorkspaceDecision

ORIGINAL_LOCATION_ONLY = re.compile(
    r"^\s*(?:请\s*)?(?:我\s*)?(?:只|仅)(?:想|需要|要)?"
    r"(?:定位|查(?:找)?|看|读|给(?:出)?).{0,60}(?:原文|段落|章节|页码)"
)


class JevDiagramChoice(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    flow_minimum_score: ClassVar[float] = .85
    comparison_minimum_score: ClassVar[float] = .85

    action: Literal["flow", "comparison", "full_plan"] | None
    action_probability: float = Field(strict=True, ge=0, le=1)
    none_probability: float | None = Field(strict=True, ge=0, le=1)

    def direct_action(self):
        minimum_score = self.flow_minimum_score if self.action == "flow" else self.comparison_minimum_score
        if (self.action in ("flow", "comparison") and self.action_probability >= minimum_score
                and self.none_probability is not None and self.none_probability < .20):
            return self.action
        return None


class JevFlowPilotChoice(JevDiagramChoice):
    """Workstation trial for the three-option prompt, selected by the host."""

    flow_minimum_score: ClassVar[float] = .73


class JevFlowChoice(JevDiagramChoice):
    action: Literal["flow", "full_plan"] | None
    action_probability: float = Field(alias="flow_probability", strict=True, ge=0, le=1)


def direct_action_for(prompt, choice):
    if choice is None or TEXT_ONLY.search(prompt) or ORIGINAL_LOCATION_ONLY.search(prompt):
        return None
    return choice.direct_action()


class ScopedJevDiagramPlanner:
    """One checked decision for an exact public question and allowed diagram action."""

    def __init__(self, question, choice, *, mode):
        self.action = direct_action_for(question, choice)
        if self.action is None:
            raise ValueError("jev_diagram_needs_full_plan")
        self.question = question
        self.mode = mode

    def plan(self, *, module, prompt, actions):
        if module != "workbench" or prompt != self.question or self.action not in actions:
            raise ValueError("jev_diagram_outside_reviewed_scope")
        return WorkspaceDecision(action=self.action)


def run_with_jev_diagram(agent, prompt, *, module, choice, full_turn, mode, report_progress=lambda *_: None):
    """A caller binds the provider result to this exact turn before dispatch."""
    if module != "workbench" or choice is None:
        return full_turn()
    action = direct_action_for(prompt, choice)
    if action is None:
        result = full_turn()
        return {**result, "actions": ["JEV 转交完整规划", *result.get("actions", [])]}
    planner = ScopedJevDiagramPlanner(prompt, choice, mode=mode)
    result = agent.model_turn(prompt, module=module, planner=planner, report_progress=report_progress)
    if result.get("selected_action") != action:
        return result
    label = "JEV 选择准备流程图" if action == "flow" else "JEV 选择准备对比图"
    return {**result, "actions": [label, *result.get("actions", [])]}

"""Hosted StartLux adapter for the opt-in answer-depth decision."""

from pydantic import BaseModel, ConfigDict, Field

from .provider import RUBRICS, JevDecisions

ENDPOINT = "https://decision.startlux.com/v1/systemone"
MODEL = "startlux-decision-27b-autothink"


class StartLuxConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    timeout_seconds: float = Field(default=30.0, gt=0, le=60)
    endpoint: str = Field(default=ENDPOINT, pattern=r"^https://decision\.startlux\.com/v1/systemone$")
    model: str = Field(default=MODEL, pattern=r"^startlux-decision-27b-autothink$")


class StartLuxAnswerBudget(JevDecisions):
    provider_name = "startlux"

    def decide_many(self, _requests):
        raise ValueError("startlux_accepts_one_answer_budget_decision")

    def request_body(self, requests):
        if len(requests) != 1 or requests[0].task != "answer_budget":
            raise ValueError("startlux_accepts_one_answer_budget_decision")
        request = requests[0]
        instruction, criteria = RUBRICS["answer_budget"]
        return {
            "model": self.config.model,
            "think_mode": "never",
            "state": {"original_question": request.query,
                      "retrieved_evidence": [chunk.text for chunk in request.evidence]},
            "questions": {"q0": {"type": "choice", "instructions": instruction,
                                 "criteria": {c: criteria[c] for c in request.candidates}}},
        }

    def validate_response(self, data):
        usage = data.get("usage")
        output = usage.get("output_tokens") if isinstance(usage, dict) else None
        if data.get("model") != self.config.model or (output is not None and output != 0):
            raise ValueError("startlux_response_model_or_thinking_changed")

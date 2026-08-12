"""Structured output contracts. Every LLM-produced structure validates here."""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator

Category = Literal["billing", "login_auth", "shipping", "bug_report", "feature_request"]
Priority = Literal["P1", "P2", "P3", "P4"]


class TriageDecision(BaseModel):
    """The agent's structured verdict on a ticket — the machine-consumable
    output the downstream ticket system would act on."""

    category: Category
    priority: Priority
    requires_escalation: bool
    escalation_team: Optional[str] = None
    suggested_response: str
    citations: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)

    @field_validator("escalation_team")
    @classmethod
    def team_required_when_escalating(cls, v, info):
        if info.data.get("requires_escalation") and not v:
            raise ValueError("escalation_team is required when requires_escalation is true")
        return v


class PlanStep(BaseModel):
    step_number: int
    description: str
    requires_tool: Optional[str] = None


class Plan(BaseModel):
    goal: str
    steps: list[PlanStep]

    @field_validator("steps")
    @classmethod
    def bounded(cls, v):
        if not v:
            raise ValueError("plan must have at least one step")
        if len(v) > 6:
            raise ValueError("plan must have at most 6 steps")
        return v


class CritiqueResult(BaseModel):
    is_complete: bool
    missing_points: list[str] = Field(default_factory=list)
    reasoning: str

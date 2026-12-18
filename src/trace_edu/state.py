"""Shared state. Each agent writes only the fields listed for it in OWNS."""
import operator
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict


class Passage(BaseModel):
    text: str
    score: float
    source: str


class Claim(BaseModel):
    text: str
    type: str
    support: float | None = None
    verifiable: bool


class Sample(BaseModel):
    mark: int
    reasons: list[str]
    feedback: str


class LogEntry(BaseModel):
    agent: str
    model: str | None = None
    prompt_hash: str | None = None
    tokens: int = 0
    latency: float = 0.0
    cached: bool = False
    note: str = ""


class State(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    question: str
    reference_answer: str | None
    student_answer: str
    max_mark: int
    mode: Literal["single-pass", "iterative"] | None = None
    evidence: list[Passage] = []
    key_points: list[str] = []
    samples: list[Sample] = []
    error: str | None = None
    claims: list[Claim] = []
    y_hat: int | None = None
    sigma: float | None = None
    interval: tuple[float, float] | None = None
    prediction_set: list[int] | None = None
    decision: Literal["release", "escalate"] | None = None
    log: Annotated[list[LogEntry], operator.add] = []


OWNS = {
    "orchestrator": {"mode"},
    "retriever": {"evidence"},
    "generator": {"key_points", "samples", "error"},
    "verifier": {"claims"},
    "grader": {"y_hat", "sigma", "interval", "prediction_set", "decision"},
    "feedback": set(),
}

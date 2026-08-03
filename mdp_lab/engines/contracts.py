from __future__ import annotations

from typing import Any
from abc import ABC, abstractmethod

from pydantic import BaseModel, ConfigDict, Field

from mdp_lab.core.scenario import ScenarioModel


class EngineResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    engine: str
    label: str
    recommendation: str
    confidence: float = Field(ge=0, le=1)
    summary: str
    metrics: dict[str, Any] = Field(default_factory=dict)
    explanation: list[str] = Field(default_factory=list)
    artifacts: dict[str, Any] = Field(default_factory=dict)


class EngineManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    label: str
    description: str
    perspective: str


class DecisionEngine(ABC):
    id: str
    label: str
    description: str
    perspective: str

    def manifest(self) -> EngineManifest:
        return EngineManifest(
            id=self.id,
            label=self.label,
            description=self.description,
            perspective=self.perspective,
        )

    @abstractmethod
    def analyze(self, scenario: ScenarioModel, context: dict | None = None) -> EngineResult:
        raise NotImplementedError

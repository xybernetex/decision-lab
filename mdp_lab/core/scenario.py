from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from mdp_lab.core.model import MDPModel


class ScenarioEntity(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    label: str = Field(min_length=1)
    kind: Literal["state", "actor", "resource", "decision", "risk", "outcome", "objective"] = "state"
    description: str = ""
    x: float = 0
    y: float = 0


class WorldItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    label: str = Field(min_length=1)
    description: str = ""
    x: float = 0
    y: float = 0


class ScenarioVariable(WorldItem):
    current: float | str | None = None
    unit: str = ""
    status: str = ""
    attributes: dict[str, Any] = Field(default_factory=dict)


class ScenarioProcess(WorldItem):
    cadence: str = ""
    attributes: dict[str, Any] = Field(default_factory=dict)


class ScenarioRelationship(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source: str = Field(min_length=1)
    target: str = Field(min_length=1)
    label: str = Field(min_length=1)
    description: str = ""
    strength: float = Field(default=0.5, ge=0, le=1)
    confidence: float = Field(default=0.5, ge=0, le=1)


class ScenarioAction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    label: str = Field(min_length=1)
    description: str = ""


class ScenarioObjective(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    label: str = Field(min_length=1)
    direction: Literal["maximize", "minimize", "balance"] = "maximize"
    weight: float = 1.0


class ScenarioUncertainty(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    label: str = Field(min_length=1)
    description: str = ""
    distribution: dict[str, Any] = Field(default_factory=dict)


class ScenarioModel(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    description: str = ""
    domain: str = "general"
    time_horizon: str = "multi-step"
    entities: list[ScenarioEntity] = Field(default_factory=list)
    actors: list[WorldItem] = Field(default_factory=list)
    resources: list[WorldItem] = Field(default_factory=list)
    processes: list[ScenarioProcess] = Field(default_factory=list)
    variables: list[ScenarioVariable] = Field(default_factory=list)
    decisions: list[WorldItem] = Field(default_factory=list)
    risks: list[WorldItem] = Field(default_factory=list)
    events: list[WorldItem] = Field(default_factory=list)
    constraints: list[WorldItem] = Field(default_factory=list)
    relationships: list[ScenarioRelationship] = Field(default_factory=list)
    actions: list[ScenarioAction] = Field(default_factory=list)
    objectives: list[ScenarioObjective] = Field(default_factory=list)
    uncertainties: list[ScenarioUncertainty] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    mdp: MDPModel | None = None
    mdp_projection: MDPModel | None = None

    @model_validator(mode="after")
    def sync_mdp_projection(self) -> "ScenarioModel":
        if self.mdp is None and self.mdp_projection is not None:
            self.mdp = self.mdp_projection
        if self.mdp_projection is None and self.mdp is not None:
            self.mdp_projection = self.mdp
        return self


def scenario_from_mdp(mdp: MDPModel, description: str = "") -> ScenarioModel:
    return ScenarioModel(
        id=mdp.id,
        title=mdp.title,
        description=description or f"Decision scenario projected from the {mdp.title} MDP.",
        entities=[
            ScenarioEntity(id=state.id, label=state.label, kind="state", x=state.x, y=state.y)
            for state in mdp.states
        ],
        decisions=[
            WorldItem(id=action.id, label=action.label, description="Decision available in the MDP projection.")
            for action in mdp.actions
        ],
        processes=[
            ScenarioProcess(
                id="decision-loop",
                label="Decision Loop",
                description="Repeatedly observes the current situation, applies a decision, and updates the future outlook.",
                cadence="per step",
            )
        ],
        variables=[
            ScenarioVariable(
                id="future-outlook",
                label="Future Outlook",
                description="Long-term modeled desirability of the current situation.",
                status="modeled",
            )
        ],
        actions=[
            ScenarioAction(id=action.id, label=action.label)
            for action in mdp.actions
        ],
        objectives=[
            ScenarioObjective(id="expected-value", label="Expected long-term value", direction="maximize")
        ],
        uncertainties=[
            ScenarioUncertainty(
                id="transition-risk",
                label="Transition uncertainty",
                description="Outcome probabilities attached to each decision/action pair.",
            )
        ],
        assumptions=[
            "This scenario currently starts from an MDP projection.",
            "Rewards encode the practical preference signal for outcomes.",
            "Transition probabilities are treated as user-editable assumptions.",
        ],
        mdp=mdp,
        mdp_projection=mdp,
    )

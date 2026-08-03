from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class State(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    label: str = Field(min_length=1)
    x: float = 0
    y: float = 0


class Action(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    label: str = Field(min_length=1)


class Transition(BaseModel):
    model_config = ConfigDict(extra="forbid")

    from_state: str = Field(alias="from", min_length=1)
    action: str = Field(min_length=1)
    to: str = Field(min_length=1)
    probability: float = Field(ge=0, le=1)
    reward: float


class MDPModel(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    discount: float = Field(ge=0, le=1)
    states: list[State] = Field(min_length=1)
    actions: list[Action] = Field(min_length=1)
    transitions: list[Transition] = Field(default_factory=list)

    def state_label(self, state_id: str) -> str:
        return next((state.label for state in self.states if state.id == state_id), state_id)

    def action_label(self, action_id: str) -> str:
        return next((action.label for action in self.actions if action.id == action_id), action_id)

from __future__ import annotations

import re
from collections import defaultdict

from pydantic import BaseModel, ConfigDict, Field

from mdp_lab.core.model import Action, MDPModel, State, Transition
from mdp_lab.core.scenario import ScenarioModel, WorldItem
from mdp_lab.core.validation import validate_mdp


class ProjectionVariable(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    label: str
    source_id: str
    source_kind: str
    role: str


class ProjectionReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    stages: list[dict] = Field(default_factory=list)
    variables: list[ProjectionVariable] = Field(default_factory=list)
    represented_world_ids: list[str] = Field(default_factory=list)
    unrepresented_world_ids: list[str] = Field(default_factory=list)
    coverage: float = 0
    projection_health: float = 0
    influence_scores: dict[str, float] = Field(default_factory=dict)
    notes: list[str] = Field(default_factory=list)


def slugify(value: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", value.lower()).strip("-")
    return slug or "item"


def world_items(scenario: ScenarioModel) -> list[tuple[str, WorldItem]]:
    return (
        [("actor", item) for item in scenario.actors]
        + [("resource", item) for item in scenario.resources]
        + [("process", item) for item in scenario.processes]
        + [("variable", item) for item in scenario.variables]
        + [("event", item) for item in scenario.events]
        + [("decision", item) for item in scenario.decisions]
        + [("risk", item) for item in scenario.risks]
        + [("objective", item) for item in scenario.objectives]
        + [("constraint", item) for item in scenario.constraints]
    )


def infer_variables(scenario: ScenarioModel) -> list[ProjectionVariable]:
    variables: list[ProjectionVariable] = []
    for item in scenario.variables:
        variables.append(
            ProjectionVariable(
                id=f"{slugify(item.id)}-variable",
                label=item.label,
                source_id=item.id,
                source_kind="variable",
                role="state-driver",
            )
        )
    for kind, item in world_items(scenario):
        if kind in {"actor", "variable"}:
            continue
        role = {
            "resource": "capacity",
            "process": "transform",
            "event": "shock",
            "decision": "control",
            "risk": "failure-mode",
            "objective": "goal",
            "constraint": "limit",
        }.get(kind, "factor")
        variables.append(
            ProjectionVariable(
                id=f"{slugify(item.id)}-variable",
                label=item.label,
                source_id=item.id,
                source_kind=kind,
                role=role,
            )
        )
    return variables


def influence_scores(scenario: ScenarioModel) -> dict[str, float]:
    variable_ids = {variable.id for variable in scenario.variables}
    if not variable_ids:
        variable_ids = {variable.source_id for variable in infer_variables(scenario)}
    raw_scores: dict[str, float] = defaultdict(float)
    for relationship in scenario.relationships:
        weight = max(0.05, relationship.strength) * max(0.05, relationship.confidence)
        if relationship.source in variable_ids:
            raw_scores[relationship.source] += weight
        if relationship.target in variable_ids:
            raw_scores[relationship.target] += weight * 1.15
    if not raw_scores:
        return {}
    peak = max(raw_scores.values()) or 1
    return {key: round((value / peak) * 100, 1) for key, value in sorted(raw_scores.items(), key=lambda item: item[1], reverse=True)}


def _relationship_map(scenario: ScenarioModel) -> dict[str, set[str]]:
    related: dict[str, set[str]] = defaultdict(set)
    for relationship in scenario.relationships:
        related[relationship.source].add(relationship.target)
        related[relationship.target].add(relationship.source)
    return related


def _transition_bias(action_label: str, risk_label: str, event_label: str) -> tuple[float, float, float]:
    action = action_label.lower()
    risk = risk_label.lower()
    event = event_label.lower()
    protective = any(word in action for word in ["repair", "dispatch", "reduce", "conservation", "pre-position", "shut", "purchase", "increase"])
    event_risk = any(word in event for word in ["storm", "heat", "failure", "cyber", "shortage", "wildfire", "blackout"])
    severe_risk = any(word in risk for word in ["blackout", "failure", "instability", "overload", "shortage"])
    if protective:
        return (0.62, 0.28, 0.10 if severe_risk else 0.06)
    if event_risk:
        return (0.34, 0.44, 0.22)
    return (0.45, 0.40, 0.15)


def _reward_for(action_label: str, state_id: str, objective_count: int) -> float:
    action = action_label.lower()
    base = 4 + objective_count
    if state_id == "resilient":
        return base + 4
    if state_id == "stressed":
        return 1 if any(word in action for word in ["repair", "dispatch", "reduce", "purchase", "pre-position"]) else -2
    if state_id == "crisis":
        return -7 if not any(word in action for word in ["repair", "dispatch", "reduce", "purchase", "pre-position"]) else -2
    return 0


def _transition(source: str, action: str, target: str, probability: float, reward: float) -> Transition:
    return Transition(**{"from": source, "action": action, "to": target, "probability": probability, "reward": reward})


def build_mdp_projection(scenario: ScenarioModel) -> tuple[MDPModel, ProjectionReport]:
    variables = infer_variables(scenario)
    scores = influence_scores(scenario)
    related = _relationship_map(scenario)
    represented = {variable.source_id for variable in variables if related.get(variable.source_id)}
    decisions = scenario.decisions[:4] or [WorldItem(id=action.id, label=action.label) for action in scenario.actions[:4]]
    risks = scenario.risks[:3]
    events = scenario.events[:3]
    central_variables = sorted(variables, key=lambda variable: scores.get(variable.source_id, 0), reverse=True)
    objectives = scenario.objectives[:4]

    states = [
        State(id="resilient", label="Resilient Operation", x=110, y=170),
        State(id="normal", label="Normal Operation", x=260, y=95),
        State(id="stressed", label=f"{central_variables[0].label if central_variables else events[0].label if events else 'Demand'} Stress", x=420, y=170),
        State(id="crisis", label=f"{risks[0].label if risks else central_variables[1].label if len(central_variables) > 1 else 'System'} Crisis", x=580, y=95),
        State(id="recovery", label="Recovery", x=610, y=240),
    ]
    actions = [
        Action(id=slugify(decision.id), label=decision.label)
        for decision in decisions[:4]
    ] or [Action(id="stabilize", label="Stabilize System")]

    transitions: list[Transition] = []
    event_label = events[0].label if events else "System Shock"
    risk_label = risks[0].label if risks else "System Risk"
    objective_count = max(1, len(objectives))
    for action in actions:
        stable, stress, crisis = _transition_bias(action.label, risk_label, event_label)
        transitions.extend(
            [
                _transition("normal", action.id, "resilient", round(stable, 3), _reward_for(action.label, "resilient", objective_count)),
                _transition("normal", action.id, "stressed", round(stress, 3), _reward_for(action.label, "stressed", objective_count)),
                _transition("normal", action.id, "crisis", round(1 - round(stable, 3) - round(stress, 3), 3), _reward_for(action.label, "crisis", objective_count)),
                _transition("resilient", action.id, "resilient", 0.72, _reward_for(action.label, "resilient", objective_count)),
                _transition("resilient", action.id, "normal", 0.28, _reward_for(action.label, "normal", objective_count)),
                _transition("stressed", action.id, "normal", round(stable * 0.8, 3), _reward_for(action.label, "normal", objective_count)),
                _transition("stressed", action.id, "stressed", round(0.52 - (stable * 0.2), 3), _reward_for(action.label, "stressed", objective_count)),
                _transition("stressed", action.id, "crisis", round(1 - round(stable * 0.8, 3) - round(0.52 - (stable * 0.2), 3), 3), _reward_for(action.label, "crisis", objective_count)),
                _transition("crisis", action.id, "recovery", round(stable * 0.7, 3), _reward_for(action.label, "stressed", objective_count)),
                _transition("crisis", action.id, "crisis", round(1 - round(stable * 0.7, 3), 3), _reward_for(action.label, "crisis", objective_count)),
                _transition("recovery", action.id, "normal", 0.64, _reward_for(action.label, "normal", objective_count)),
                _transition("recovery", action.id, "resilient", 0.36, _reward_for(action.label, "resilient", objective_count)),
            ]
        )

    mdp = MDPModel(
        id=f"{slugify(scenario.id)}-projection",
        title=f"{scenario.title} Projection",
        discount=scenario.mdp.discount if scenario.mdp else 0.9,
        states=states,
        actions=actions,
        transitions=transitions,
    )
    total_world = len(world_items(scenario))
    coverage = round(len(represented) / total_world, 2) if total_world else 0
    issues = validate_mdp(mdp)
    projection_health = max(5, min(100, round(coverage * 70 + min(len(actions), 4) * 5 + (10 if not issues else 0))))
    report = ProjectionReport(
        variables=variables,
        represented_world_ids=sorted(represented),
        unrepresented_world_ids=sorted({item.id for _, item in world_items(scenario)} - represented),
        coverage=coverage,
        projection_health=projection_health,
        influence_scores=scores,
        stages=[
            {"name": "Variable inference", "summary": f"Inferred {len(variables)} variables from explicit variables plus resources, processes, events, decisions, risks, objectives, and constraints."},
            {"name": "Influence scoring", "summary": f"Ranked {len(scores)} variables by weighted incoming and outgoing causal relationships."},
            {"name": "State generation", "summary": f"Generated {len(states)} operational states around central variables, stress, crisis, resilience, and recovery."},
            {"name": "Transition generation", "summary": f"Generated {len(transitions)} transitions from decision labels, risk severity, and event pressure."},
            {"name": "Reward generation", "summary": f"Rewards favor {', '.join(objective.label for objective in objectives[:2]) or 'scenario objectives'} and penalize crisis outcomes."},
        ],
        notes=[
            "Projection Builder v1 is deterministic and conservative.",
            "Coverage measures world objects connected by relationships, not correctness.",
        ],
    )
    return mdp, report


def apply_projection_builder(scenario: ScenarioModel) -> tuple[ScenarioModel, ProjectionReport]:
    projected, report = build_mdp_projection(scenario)
    scenario = scenario.model_copy(deep=True)
    scenario.mdp = projected
    scenario.mdp_projection = projected
    return scenario, report

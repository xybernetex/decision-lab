from __future__ import annotations

from collections import defaultdict

from mdp_lab.core.scenario import ScenarioModel
from mdp_lab.core.validation import validate_mdp
from mdp_lab.engines.contracts import DecisionEngine, EngineResult


def _classify(label: str) -> str:
    text = label.lower()
    if any(word in text for word in ["competitor", "investor", "customer", "employee", "team"]):
        return "actor"
    if any(word in text for word in ["cash", "runway", "revenue", "funding", "morale", "rate"]):
        return "resource"
    if any(word in text for word in ["launch", "quits", "recession", "press", "risk", "event"]):
        return "event"
    if any(word in text for word in ["bankrupt", "out of cash", "growth", "secured", "success", "failure"]):
        return "outcome"
    return "state"


GENERIC_RELATIONSHIP_LABELS = {"affects", "impacts", "influences", "relates to", "connected to"}


class ScenarioCriticEngine(DecisionEngine):
    id = "scenario_critic"
    label = "Scenario Critic"
    description = "Checks scenario quality, missing structure, brittle assumptions, and modeling gaps."
    perspective = "How trustworthy and complete is this model before we act on it?"

    def analyze(self, scenario: ScenarioModel, context: dict | None = None) -> EngineResult:
        if scenario.mdp is None:
            return EngineResult(
                engine=self.id,
                label=self.label,
                recommendation="Add an analyzable projection",
                confidence=0.2,
                summary="No MDP projection exists yet, so model health cannot be measured deeply.",
            )

        mdp = scenario.mdp
        issues = validate_mdp(mdp)
        missing_transition_issues = [issue for issue in issues if "has no transitions" in issue.message]
        probability_issues = [issue for issue in issues if "probabilities sum" in issue.message]
        outgoing = defaultdict(int)
        for transition in mdp.transitions:
            outgoing[transition.from_state] += 1
        dead_ends = [state.label for state in mdp.states if outgoing[state.id] == 0]
        sparse_states = [
            state.label
            for state in mdp.states
            if 0 < outgoing[state.id] < len(mdp.actions)
        ]
        inferred_types = defaultdict(int)
        for state in mdp.states:
            inferred_types[_classify(state.label)] += 1
        world_counts = {
            "actors": len(scenario.actors),
            "resources": len(scenario.resources),
            "processes": len(scenario.processes),
            "variables": len(scenario.variables),
            "decisions": len(scenario.decisions),
            "risks": len(scenario.risks),
            "events": len(scenario.events),
            "objectives": len(scenario.objectives),
            "constraints": len(scenario.constraints),
            "relationships": len(scenario.relationships),
        }
        world_nodes = (
            scenario.actors
            + scenario.resources
            + scenario.processes
            + scenario.variables
            + scenario.decisions
            + scenario.risks
            + scenario.events
            + scenario.constraints
            + scenario.objectives
        )
        world_node_ids = {node.id for node in world_nodes}
        incoming = defaultdict(int)
        outgoing_relationships = defaultdict(int)
        for relationship in scenario.relationships:
            incoming[relationship.target] += 1
            outgoing_relationships[relationship.source] += 1
        disconnected = [
            node.label
            for node in world_nodes
            if incoming[node.id] == 0 and outgoing_relationships[node.id] == 0
        ]
        events_without_effects = [
            node.label for node in scenario.events if outgoing_relationships[node.id] == 0
        ]
        decisions_without_effects = [
            node.label for node in scenario.decisions if outgoing_relationships[node.id] == 0
        ]
        objectives_without_inputs = [
            node.label for node in scenario.objectives if incoming[node.id] == 0
        ]
        variables_without_inputs = [
            node.label for node in scenario.variables if incoming[node.id] == 0
        ]
        variables_without_outputs = [
            node.label for node in scenario.variables if outgoing_relationships[node.id] == 0
        ]
        processes_without_outputs = [
            node.label for node in scenario.processes if outgoing_relationships[node.id] == 0
        ]
        dangling_relationships = [
            f"{relationship.source} -> {relationship.target}"
            for relationship in scenario.relationships
            if relationship.source not in world_node_ids or relationship.target not in world_node_ids
        ]
        generic_relationships = [
            f"{relationship.source} -> {relationship.target}: {relationship.label}"
            for relationship in scenario.relationships
            if relationship.label.strip().lower() in GENERIC_RELATIONSHIP_LABELS
        ]

        penalties = (
            len(disconnected) * 3
            + len(events_without_effects) * 4
            + len(decisions_without_effects) * 4
            + len(objectives_without_inputs) * 4
            + len(variables_without_inputs) * 3
            + len(variables_without_outputs) * 3
            + len(processes_without_outputs) * 3
            + len(dangling_relationships) * 4
            + len(generic_relationships) * 2
            + (10 if not scenario.actors else 0)
            + (10 if not scenario.resources else 0)
            + (12 if not scenario.variables else 0)
            + (8 if not scenario.processes else 0)
            + (8 if not scenario.events else 0)
            + (8 if not scenario.risks else 0)
            + (8 if not scenario.relationships else 0)
        )
        world_health = max(5, min(100, 100 - penalties))
        projection_penalties = (
            len(missing_transition_issues) * 5
            + len(probability_issues) * 10
            + len(dead_ends) * 12
            + len(sparse_states) * 4
        )
        projection_health = max(5, min(100, 100 - projection_penalties))
        quality = round((world_health * 0.55) + (projection_health * 0.45))
        recommendations = []
        if missing_transition_issues:
            recommendations.append("Fill missing transitions before trusting engine comparisons.")
        if dead_ends:
            recommendations.append("Resolve dead-end states or mark them explicitly terminal.")
        if not scenario.actors:
            recommendations.append("Add explicit actors such as competitors, investors, customers, or operators.")
        if not scenario.resources:
            recommendations.append("Represent key resources such as cash, revenue, staffing, capacity, or runway.")
        if not scenario.variables:
            recommendations.append("Add central variables such as demand, capacity, budget, stability, throughput, morale, or confidence.")
        if not scenario.processes:
            recommendations.append("Add processes that transform variables over time, such as demand forecasting, maintenance, distribution, repair, or monitoring.")
        if not scenario.events:
            recommendations.append("Add external events that can perturb the system.")
        if not scenario.risks:
            recommendations.append("Name the risks separately from state snapshots.")
        if not scenario.relationships:
            recommendations.append("Add relationships showing which actors, resources, risks, and decisions affect each other.")
        if disconnected:
            recommendations.append("Connect every world object into the causal graph before trusting causal explanations.")
        if events_without_effects:
            recommendations.append("Give every event an outgoing effect on a resource, risk, decision, or objective.")
        if decisions_without_effects:
            recommendations.append("Show how every decision changes resources, risks, constraints, or objectives.")
        if objectives_without_inputs:
            recommendations.append("Give every objective at least one modeled cause.")
        if variables_without_inputs or variables_without_outputs:
            recommendations.append("Make variables the causal middle layer: upstream objects should change variables, and variables should drive risks or objectives.")
        if processes_without_outputs:
            recommendations.append("Show how every process changes at least one variable, risk, or objective.")
        if generic_relationships:
            recommendations.append("Replace generic relationship labels with causal labels such as increases, decreases, constrains, enables, damages, or protects.")
        if not recommendations:
            recommendations.append("Scenario structure is usable; next improve assumptions and sensitivity.")

        return EngineResult(
            engine=self.id,
            label=self.label,
            recommendation=f"Scenario Health {quality}%",
            confidence=round(quality / 100, 2),
            summary=(
                f"Quality score {quality}%. Found {len(missing_transition_issues)} missing transition warnings, "
                f"{len(disconnected)} disconnected world nodes, {len(events_without_effects)} events without effects, "
                f"{len(dead_ends)} dead-end states, and {len(sparse_states)} sparse states."
            ),
            metrics={
                "quality_score": quality,
                "world_model_health": world_health,
                "projection_health": projection_health,
                "engine_confidence": round(quality / 100, 2),
                "missing_transitions": len(missing_transition_issues),
                "probability_warnings": len(probability_issues),
                "dead_end_states": len(dead_ends),
                "sparse_states": len(sparse_states),
                "disconnected_world_nodes": len(disconnected),
                "events_without_effects": len(events_without_effects),
                "decisions_without_effects": len(decisions_without_effects),
                "objectives_without_inputs": len(objectives_without_inputs),
                "variables_without_inputs": len(variables_without_inputs),
                "variables_without_outputs": len(variables_without_outputs),
                "processes_without_outputs": len(processes_without_outputs),
                "dangling_relationships": len(dangling_relationships),
                "generic_relationships": len(generic_relationships),
                "inferred_entity_types": dict(inferred_types),
                "world_model_counts": world_counts,
            },
            explanation=recommendations,
            artifacts={
                "dead_end_states": dead_ends,
                "sparse_states": sparse_states,
                "disconnected_world_nodes": disconnected,
                "events_without_effects": events_without_effects,
                "decisions_without_effects": decisions_without_effects,
                "objectives_without_inputs": objectives_without_inputs,
                "variables_without_inputs": variables_without_inputs,
                "variables_without_outputs": variables_without_outputs,
                "processes_without_outputs": processes_without_outputs,
                "dangling_relationships": dangling_relationships,
                "generic_relationships": generic_relationships,
                "warnings": [issue.message for issue in issues],
            },
        )


engine = ScenarioCriticEngine()

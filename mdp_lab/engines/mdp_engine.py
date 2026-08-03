from __future__ import annotations

from mdp_lab.core.scenario import ScenarioModel
from mdp_lab.core.solvers import value_iteration
from mdp_lab.engines.contracts import DecisionEngine, EngineResult


class MDPEngine(DecisionEngine):
    id = "mdp"
    label = "Expected Value"
    description = "Optimizes long-term expected reward through Bellman backups."
    perspective = "What action has the strongest expected future value?"

    def analyze(self, scenario: ScenarioModel, context: dict | None = None) -> EngineResult:
        if scenario.mdp is None:
            return EngineResult(
                engine=self.id,
                label=self.label,
                recommendation="No MDP projection available",
                confidence=0,
                summary="This perspective needs states, actions, transitions, and rewards.",
            )

        result = value_iteration(scenario.mdp)
        context = context or {}
        selected_state = context.get("selected_state")
        state_ids = {state.id for state in scenario.mdp.states}
        best_state = selected_state if selected_state in state_ids else scenario.mdp.states[0].id
        best_action = result.policy[best_state]
        action_label = scenario.mdp.action_label(best_action)
        state_label = scenario.mdp.state_label(best_state)
        q_values = result.q_values.get(best_state, {})
        sorted_q = sorted(q_values.values(), reverse=True)
        gap = sorted_q[0] - sorted_q[1] if len(sorted_q) > 1 else sorted_q[0] if sorted_q else 0
        confidence = min(0.95, max(0.35, 0.55 + gap / 25))

        return EngineResult(
            engine=self.id,
            label=self.label,
            recommendation=action_label,
            confidence=round(confidence, 2),
            summary=f"Optimizes expected long-term value for the selected state. In {state_label}, the strongest action is {action_label}.",
            metrics={
                "selected_state": state_label,
                "value": result.values[best_state],
                "iterations": result.iterations,
                "bellman_error": result.bellman_error,
            },
            explanation=[
                "Compares actions with Bellman backups across future states.",
                "Rewards and transition probabilities drive the recommendation.",
                "Higher confidence means the best Q-value is clearly separated from alternatives.",
            ],
            artifacts={
                "solver_result": result.model_dump(),
                "global_best_state": scenario.mdp.state_label(max(result.values, key=result.values.get)),
            },
        )


engine = MDPEngine()

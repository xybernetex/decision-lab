from __future__ import annotations

import random
from statistics import mean, pstdev

from mdp_lab.core.scenario import ScenarioModel
from mdp_lab.core.solvers import value_iteration
from mdp_lab.engines.contracts import DecisionEngine, EngineResult


def _weighted_choice(items: list[tuple[str, float]]) -> str:
    threshold = random.random()
    cumulative = 0.0
    fallback = items[-1][0]
    for item, probability in items:
        cumulative += probability
        if threshold <= cumulative:
            return item
    return fallback


def _percentile(values: list[float], percentile: float) -> float:
    if not values:
        return 0.0
    index = min(len(values) - 1, max(0, round((len(values) - 1) * percentile)))
    return sorted(values)[index]


class MonteCarloEngine(DecisionEngine):
    id = "monte_carlo"
    label = "Simulation"
    description = "Samples many futures to expose average return, downside, upside, and variance."
    perspective = "How risky are the likely futures if we follow the current policy?"

    def __init__(self, episodes: int = 400, horizon: int = 12, seed: int = 7) -> None:
        self.episodes = episodes
        self.horizon = horizon
        self.seed = seed

    def analyze(self, scenario: ScenarioModel, context: dict | None = None) -> EngineResult:
        if scenario.mdp is None:
            return EngineResult(
                engine=self.id,
                label=self.label,
                recommendation="No stochastic projection available",
                confidence=0,
                summary="This perspective needs probabilistic transitions to sample outcomes.",
            )

        random.seed(self.seed)
        mdp = scenario.mdp
        policy = value_iteration(mdp).policy
        returns: list[float] = []
        first_actions: dict[str, list[float]] = {action.id: [] for action in mdp.actions}
        context = context or {}
        selected_state = context.get("selected_state")
        state_ids = {state.id for state in mdp.states}
        start_state = selected_state if selected_state in state_ids else None

        for episode in range(self.episodes):
            state_id = start_state or mdp.states[episode % len(mdp.states)].id
            total = 0.0
            first_action = None
            discount = 1.0

            for _ in range(self.horizon):
                action_id = policy[state_id]
                if first_action is None:
                    first_action = action_id
                candidates = [
                    (transition.to, transition.probability, transition.reward)
                    for transition in mdp.transitions
                    if transition.from_state == state_id and transition.action == action_id
                ]
                if not candidates:
                    break
                next_state = _weighted_choice([(to, probability) for to, probability, _ in candidates])
                reward = next(reward for to, _, reward in candidates if to == next_state)
                total += discount * reward
                discount *= mdp.discount
                state_id = next_state

            returns.append(total)
            if first_action:
                first_actions[first_action].append(total)

        action_means = {
            mdp.action_label(action_id): round(mean(values), 3)
            for action_id, values in first_actions.items()
            if values
        }
        best_action = max(action_means, key=action_means.get) if action_means else "No action"
        downside = _percentile(returns, 0.1)
        upside = _percentile(returns, 0.9)
        spread = max(0.001, upside - downside)
        confidence = min(0.95, max(0.3, 1 - (pstdev(returns) / (abs(mean(returns)) + spread + 1))))

        return EngineResult(
            engine=self.id,
            label=self.label,
            recommendation=best_action,
            confidence=round(confidence, 2),
            summary=f"Samples likely futures under the current policy. {best_action} produced the strongest sampled return profile.",
            metrics={
                "start_state": mdp.state_label(start_state) if start_state else "rotating across states",
                "episodes": self.episodes,
                "horizon": self.horizon,
                "mean_return": round(mean(returns), 3),
                "downside_p10": round(downside, 3),
                "upside_p90": round(upside, 3),
                "volatility": round(pstdev(returns), 3),
            },
            explanation=[
                "Runs many sampled futures instead of only solving the expected Bellman equation.",
                "Downside and upside percentiles show risk spread.",
                "This view is useful when variance matters as much as the average.",
            ],
            artifacts={"action_mean_returns": action_means},
        )


engine = MonteCarloEngine()

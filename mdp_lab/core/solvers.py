from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from mdp_lab.core.model import MDPModel


class SolverResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    values: dict[str, float]
    policy: dict[str, str]
    q_values: dict[str, dict[str, float]]
    iterations: int
    bellman_error: float
    algorithm: str


class ExplanationRow(BaseModel):
    target: str
    probability: float
    reward: float
    future_value: float
    contribution: float


class StateExplanation(BaseModel):
    state: str
    action: str
    value: float
    q_values: dict[str, float]
    rows: list[ExplanationRow]


def _round(value: float, places: int = 3) -> float:
    return round(value, places)


def _q_value(mdp: MDPModel, values: dict[str, float], state_id: str, action_id: str) -> float:
    return sum(
        transition.probability * (transition.reward + mdp.discount * values.get(transition.to, 0.0))
        for transition in mdp.transitions
        if transition.from_state == state_id and transition.action == action_id
    )


def _derive_q_values(mdp: MDPModel, values: dict[str, float]) -> dict[str, dict[str, float]]:
    return {
        state.id: {
            action.id: _round(_q_value(mdp, values, state.id, action.id))
            for action in mdp.actions
        }
        for state in mdp.states
    }


def _greedy_policy(mdp: MDPModel, q_values: dict[str, dict[str, float]]) -> dict[str, str]:
    policy: dict[str, str] = {}
    for state in mdp.states:
        policy[state.id] = max(mdp.actions, key=lambda action: q_values[state.id][action.id]).id
    return policy


def value_iteration(
    mdp: MDPModel,
    tolerance: float = 0.0001,
    max_iterations: int = 500,
) -> SolverResult:
    values = {state.id: 0.0 for state in mdp.states}
    bellman_error = float("inf")
    iterations = 0

    while bellman_error > tolerance and iterations < max_iterations:
        next_values: dict[str, float] = {}
        bellman_error = 0.0

        for state in mdp.states:
            best = max(_q_value(mdp, values, state.id, action.id) for action in mdp.actions)
            next_values[state.id] = best
            bellman_error = max(bellman_error, abs(best - values[state.id]))

        values = next_values
        iterations += 1

    q_values = _derive_q_values(mdp, values)
    return SolverResult(
        values={state_id: _round(value) for state_id, value in values.items()},
        policy=_greedy_policy(mdp, q_values),
        q_values=q_values,
        iterations=iterations,
        bellman_error=round(bellman_error, 6),
        algorithm="value_iteration",
    )


def _evaluate_policy(
    mdp: MDPModel,
    policy: dict[str, str],
    tolerance: float,
    max_iterations: int,
) -> dict[str, float]:
    values = {state.id: 0.0 for state in mdp.states}

    for _ in range(max_iterations):
        delta = 0.0
        next_values: dict[str, float] = {}
        for state in mdp.states:
            action_id = policy[state.id]
            value = _q_value(mdp, values, state.id, action_id)
            next_values[state.id] = value
            delta = max(delta, abs(value - values[state.id]))
        values = next_values
        if delta <= tolerance:
            break

    return values


def policy_iteration(
    mdp: MDPModel,
    tolerance: float = 0.0001,
    max_iterations: int = 100,
) -> SolverResult:
    policy = {state.id: mdp.actions[0].id for state in mdp.states}
    values = {state.id: 0.0 for state in mdp.states}
    stable = False
    iterations = 0

    while not stable and iterations < max_iterations:
        values = _evaluate_policy(mdp, policy, tolerance, 500)
        q_values = _derive_q_values(mdp, values)
        next_policy = _greedy_policy(mdp, q_values)
        stable = next_policy == policy
        policy = next_policy
        iterations += 1

    q_values = _derive_q_values(mdp, values)
    greedy_values = {state.id: q_values[state.id][policy[state.id]] for state in mdp.states}
    bellman_error = max(abs(greedy_values[state_id] - values[state_id]) for state_id in values)

    return SolverResult(
        values={state_id: _round(value) for state_id, value in values.items()},
        policy=policy,
        q_values=q_values,
        iterations=iterations,
        bellman_error=round(bellman_error, 6),
        algorithm="policy_iteration",
    )


def explain_state(mdp: MDPModel, result: SolverResult, state_id: str) -> StateExplanation:
    action_id = result.policy[state_id]
    rows = []

    for transition in mdp.transitions:
        if transition.from_state != state_id or transition.action != action_id:
            continue
        future_value = result.values.get(transition.to, 0.0)
        rows.append(
            ExplanationRow(
                target=mdp.state_label(transition.to),
                probability=transition.probability,
                reward=transition.reward,
                future_value=future_value,
                contribution=_round(
                    transition.probability * (transition.reward + mdp.discount * future_value)
                ),
            )
        )

    return StateExplanation(
        state=mdp.state_label(state_id),
        action=mdp.action_label(action_id),
        value=result.values[state_id],
        q_values=result.q_values[state_id],
        rows=rows,
    )

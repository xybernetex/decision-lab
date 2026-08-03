from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from mdp_lab.core.model import MDPModel


@dataclass(frozen=True)
class ValidationIssue:
    severity: str
    message: str


def validate_mdp(mdp: MDPModel, probability_tolerance: float = 0.001) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    state_ids = [state.id for state in mdp.states]
    action_ids = [action.id for action in mdp.actions]
    state_set = set(state_ids)
    action_set = set(action_ids)

    for state_id in sorted({item for item in state_ids if state_ids.count(item) > 1}):
        issues.append(ValidationIssue("error", f"Duplicate state id: {state_id}"))

    for action_id in sorted({item for item in action_ids if action_ids.count(item) > 1}):
        issues.append(ValidationIssue("error", f"Duplicate action id: {action_id}"))

    totals: dict[tuple[str, str], float] = defaultdict(float)

    for transition in mdp.transitions:
        if transition.from_state not in state_set:
            issues.append(ValidationIssue("error", f"Unknown source state: {transition.from_state}"))
        if transition.to not in state_set:
            issues.append(ValidationIssue("error", f"Unknown target state: {transition.to}"))
        if transition.action not in action_set:
            issues.append(ValidationIssue("error", f"Unknown action: {transition.action}"))
        totals[(transition.from_state, transition.action)] += transition.probability

    for (state_id, action_id), total in sorted(totals.items()):
        if abs(total - 1.0) > probability_tolerance:
            state = mdp.state_label(state_id)
            action = mdp.action_label(action_id)
            issues.append(
                ValidationIssue(
                    "warning",
                    f"{state} + {action} probabilities sum to {total:.3f}.",
                )
            )

    for state_id in state_ids:
        for action_id in action_ids:
            if (state_id, action_id) not in totals:
                issues.append(
                    ValidationIssue(
                        "warning",
                        f"{mdp.state_label(state_id)} has no transitions for {mdp.action_label(action_id)}.",
                    )
                )

    return issues

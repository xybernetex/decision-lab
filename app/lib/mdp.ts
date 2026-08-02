export type MDPState = {
  id: string;
  label: string;
  x: number;
  y: number;
};

export type MDPAction = {
  id: string;
  label: string;
};

export type Transition = {
  from: string;
  action: string;
  to: string;
  probability: number;
  reward: number;
};

export type MDPModel = {
  id: string;
  title: string;
  discount: number;
  states: MDPState[];
  actions: MDPAction[];
  transitions: Transition[];
};

export type SolverResult = {
  values: Record<string, number>;
  policy: Record<string, string>;
  qValues: Record<string, Record<string, number>>;
  iterations: number;
  bellmanError: number;
};

export type ValidationIssue = {
  severity: "error" | "warning";
  message: string;
};

const round = (value: number, places = 3) =>
  Number.isFinite(value) ? Number(value.toFixed(places)) : 0;

export function validateMDP(mdp: MDPModel): ValidationIssue[] {
  const issues: ValidationIssue[] = [];
  const stateIds = new Set<string>();
  const actionIds = new Set<string>();

  for (const state of mdp.states) {
    if (stateIds.has(state.id)) {
      issues.push({ severity: "error", message: `Duplicate state id: ${state.id}` });
    }
    stateIds.add(state.id);
  }

  for (const action of mdp.actions) {
    if (actionIds.has(action.id)) {
      issues.push({ severity: "error", message: `Duplicate action id: ${action.id}` });
    }
    actionIds.add(action.id);
  }

  if (mdp.discount < 0 || mdp.discount > 1) {
    issues.push({ severity: "error", message: "Discount factor must be between 0 and 1." });
  }

  const totals = new Map<string, number>();
  for (const transition of mdp.transitions) {
    if (!stateIds.has(transition.from)) {
      issues.push({ severity: "error", message: `Unknown source state: ${transition.from}` });
    }
    if (!stateIds.has(transition.to)) {
      issues.push({ severity: "error", message: `Unknown target state: ${transition.to}` });
    }
    if (!actionIds.has(transition.action)) {
      issues.push({ severity: "error", message: `Unknown action: ${transition.action}` });
    }
    if (!Number.isFinite(transition.reward)) {
      issues.push({ severity: "error", message: "Rewards must be numeric." });
    }
    if (transition.probability < 0 || transition.probability > 1) {
      issues.push({ severity: "error", message: "Transition probabilities must be between 0 and 1." });
    }
    const key = `${transition.from}:${transition.action}`;
    totals.set(key, (totals.get(key) ?? 0) + transition.probability);
  }

  for (const state of mdp.states) {
    for (const action of mdp.actions) {
      const total = totals.get(`${state.id}:${action.id}`);
      if (total === undefined) continue;
      if (Math.abs(total - 1) > 0.001) {
        issues.push({
          severity: "warning",
          message: `${state.label} + ${action.label} probabilities sum to ${round(total)}.`,
        });
      }
    }
  }

  return issues;
}

function qValue(mdp: MDPModel, values: Record<string, number>, stateId: string, actionId: string) {
  return mdp.transitions
    .filter((transition) => transition.from === stateId && transition.action === actionId)
    .reduce(
      (sum, transition) =>
        sum + transition.probability * (transition.reward + mdp.discount * (values[transition.to] ?? 0)),
      0,
    );
}

export function valueIteration(mdp: MDPModel, tolerance = 0.0001, maxIterations = 500): SolverResult {
  let values = Object.fromEntries(mdp.states.map((state) => [state.id, 0]));
  let bellmanError = Number.POSITIVE_INFINITY;
  let iterations = 0;

  while (bellmanError > tolerance && iterations < maxIterations) {
    const nextValues: Record<string, number> = {};
    bellmanError = 0;

    for (const state of mdp.states) {
      const actionValues = mdp.actions.map((action) => qValue(mdp, values, state.id, action.id));
      const best = actionValues.length ? Math.max(...actionValues) : 0;
      nextValues[state.id] = best;
      bellmanError = Math.max(bellmanError, Math.abs(best - values[state.id]));
    }

    values = nextValues;
    iterations += 1;
  }

  const qValues: SolverResult["qValues"] = {};
  const policy: SolverResult["policy"] = {};

  for (const state of mdp.states) {
    qValues[state.id] = {};
    let bestAction = mdp.actions[0]?.id ?? "";
    let bestValue = Number.NEGATIVE_INFINITY;
    for (const action of mdp.actions) {
      const score = qValue(mdp, values, state.id, action.id);
      qValues[state.id][action.id] = round(score);
      if (score > bestValue) {
        bestValue = score;
        bestAction = action.id;
      }
    }
    policy[state.id] = bestAction;
  }

  return {
    values: Object.fromEntries(Object.entries(values).map(([key, value]) => [key, round(value)])),
    policy,
    qValues,
    iterations,
    bellmanError: round(bellmanError, 6),
  };
}

export function explainState(mdp: MDPModel, result: SolverResult, stateId: string) {
  const state = mdp.states.find((item) => item.id === stateId);
  const actionId = result.policy[stateId];
  const action = mdp.actions.find((item) => item.id === actionId);
  const rows = mdp.transitions
    .filter((transition) => transition.from === stateId && transition.action === actionId)
    .map((transition) => {
      const target = mdp.states.find((item) => item.id === transition.to);
      return {
        target: target?.label ?? transition.to,
        probability: transition.probability,
        reward: transition.reward,
        futureValue: result.values[transition.to] ?? 0,
        contribution: round(
          transition.probability * (transition.reward + mdp.discount * (result.values[transition.to] ?? 0)),
        ),
      };
    });

  return {
    state: state?.label ?? stateId,
    action: action?.label ?? actionId,
    value: result.values[stateId] ?? 0,
    qValues: result.qValues[stateId] ?? {},
    rows,
  };
}

export const presets: MDPModel[] = [
  {
    id: "wildfire",
    title: "Wildfire Management",
    discount: 0.92,
    states: [
      { id: "watch", label: "Watch", x: 120, y: 130 },
      { id: "contained", label: "Contained", x: 350, y: 90 },
      { id: "spreading", label: "Spreading", x: 350, y: 210 },
      { id: "evacuated", label: "Evacuated", x: 590, y: 150 },
    ],
    actions: [
      { id: "monitor", label: "Monitor" },
      { id: "contain", label: "Contain" },
      { id: "evacuate", label: "Evacuate" },
    ],
    transitions: [
      { from: "watch", action: "monitor", to: "watch", probability: 0.55, reward: 2 },
      { from: "watch", action: "monitor", to: "spreading", probability: 0.45, reward: -7 },
      { from: "watch", action: "contain", to: "contained", probability: 0.72, reward: 4 },
      { from: "watch", action: "contain", to: "spreading", probability: 0.28, reward: -5 },
      { from: "watch", action: "evacuate", to: "evacuated", probability: 1, reward: -2 },
      { from: "contained", action: "monitor", to: "contained", probability: 0.85, reward: 6 },
      { from: "contained", action: "monitor", to: "spreading", probability: 0.15, reward: -6 },
      { from: "contained", action: "contain", to: "contained", probability: 1, reward: 5 },
      { from: "contained", action: "evacuate", to: "evacuated", probability: 1, reward: -3 },
      { from: "spreading", action: "monitor", to: "spreading", probability: 0.8, reward: -10 },
      { from: "spreading", action: "monitor", to: "evacuated", probability: 0.2, reward: -6 },
      { from: "spreading", action: "contain", to: "contained", probability: 0.48, reward: 2 },
      { from: "spreading", action: "contain", to: "spreading", probability: 0.52, reward: -8 },
      { from: "spreading", action: "evacuate", to: "evacuated", probability: 1, reward: -4 },
      { from: "evacuated", action: "monitor", to: "watch", probability: 0.35, reward: 1 },
      { from: "evacuated", action: "monitor", to: "evacuated", probability: 0.65, reward: 0 },
      { from: "evacuated", action: "contain", to: "contained", probability: 0.5, reward: 2 },
      { from: "evacuated", action: "contain", to: "evacuated", probability: 0.5, reward: -1 },
      { from: "evacuated", action: "evacuate", to: "evacuated", probability: 1, reward: -1 },
    ],
  },
  {
    id: "kingdom",
    title: "Medieval Kingdom",
    discount: 0.9,
    states: [
      { id: "prosperity", label: "Prosperity", x: 130, y: 110 },
      { id: "shortage", label: "Food Shortage", x: 370, y: 85 },
      { id: "unrest", label: "Civil Unrest", x: 370, y: 230 },
      { id: "recovery", label: "Recovery", x: 600, y: 155 },
    ],
    actions: [
      { id: "tax", label: "Tax" },
      { id: "import", label: "Import Food" },
      { id: "farms", label: "Expand Farms" },
    ],
    transitions: [
      { from: "prosperity", action: "tax", to: "prosperity", probability: 0.7, reward: 7 },
      { from: "prosperity", action: "tax", to: "unrest", probability: 0.3, reward: -6 },
      { from: "prosperity", action: "import", to: "prosperity", probability: 0.8, reward: 3 },
      { from: "prosperity", action: "import", to: "shortage", probability: 0.2, reward: -2 },
      { from: "prosperity", action: "farms", to: "recovery", probability: 1, reward: 4 },
      { from: "shortage", action: "tax", to: "unrest", probability: 0.65, reward: -9 },
      { from: "shortage", action: "tax", to: "shortage", probability: 0.35, reward: -4 },
      { from: "shortage", action: "import", to: "recovery", probability: 0.74, reward: 3 },
      { from: "shortage", action: "import", to: "shortage", probability: 0.26, reward: -3 },
      { from: "shortage", action: "farms", to: "recovery", probability: 0.5, reward: 2 },
      { from: "shortage", action: "farms", to: "shortage", probability: 0.5, reward: -1 },
      { from: "unrest", action: "tax", to: "unrest", probability: 1, reward: -10 },
      { from: "unrest", action: "import", to: "recovery", probability: 0.45, reward: 1 },
      { from: "unrest", action: "import", to: "unrest", probability: 0.55, reward: -6 },
      { from: "unrest", action: "farms", to: "recovery", probability: 0.35, reward: 2 },
      { from: "unrest", action: "farms", to: "unrest", probability: 0.65, reward: -5 },
      { from: "recovery", action: "tax", to: "prosperity", probability: 0.55, reward: 5 },
      { from: "recovery", action: "tax", to: "unrest", probability: 0.45, reward: -5 },
      { from: "recovery", action: "import", to: "prosperity", probability: 0.66, reward: 3 },
      { from: "recovery", action: "import", to: "recovery", probability: 0.34, reward: 1 },
      { from: "recovery", action: "farms", to: "prosperity", probability: 0.78, reward: 4 },
      { from: "recovery", action: "farms", to: "recovery", probability: 0.22, reward: 2 },
    ],
  },
];

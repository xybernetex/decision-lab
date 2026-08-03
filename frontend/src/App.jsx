import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import "./styles.css";

const CANVAS = { width: 720, height: 330 };
const WORLD_CANVAS = { width: 1180, height: 470 };
const NODE_RADIUS = 43;
const MIN_X = NODE_RADIUS + 12;
const MAX_X = CANVAS.width - NODE_RADIUS - 12;
const MIN_Y = NODE_RADIUS + 12;
const MAX_Y = CANVAS.height - NODE_RADIUS - 12;

const draftSteps = [
  "Preparing structured decision scenario request.",
  "Sending prompt to the Python backend.",
  "Waiting on Cloudflare Llama 70B.",
  "Parsing and validating scenario JSON.",
  "Running registered decision engines.",
];

const STORAGE_KEYS = {
  assistantHistory: "xdl.assistantHistory.v1",
  restorePoints: "xdl.restorePoints.v1",
};
const OLD_DEFAULT_PROMPT = "Create a decision scenario for a startup going through first wave funding issues.";

function clamp(value, min, max) {
  return Math.max(min, Math.min(max, value));
}

function normalizeLayout(model) {
  if (!model) return model;
  const count = Math.max(model.states.length, 1);
  return {
    ...model,
    states: model.states.map((state, index) => {
      const generatedLooksTiny = state.x <= 430 && state.y <= 160;
      const fallbackX = 90 + (index % count) * ((CANVAS.width - 180) / Math.max(count - 1, 1));
      const fallbackY = index % 2 === 0 ? 120 : 220;
      return {
        ...state,
        x: clamp(generatedLooksTiny ? fallbackX : state.x, MIN_X, MAX_X),
        y: clamp(generatedLooksTiny ? fallbackY : state.y, MIN_Y, MAX_Y),
      };
    }),
  };
}

async function jsonFetch(url, options = {}) {
  const timeoutMs = options.timeoutMs ?? 150000;
  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), timeoutMs);
  const { timeoutMs: _timeoutMs, ...fetchOptions } = options;
  let response;
  try {
    response = await fetch(url, {
      signal: controller.signal,
    headers: { "Content-Type": "application/json" },
      ...fetchOptions,
    });
  } catch (error) {
    if (error.name === "AbortError") {
      throw new Error("Generation timed out. Try a shorter scenario prompt or generate again.");
    }
    throw error;
  } finally {
    window.clearTimeout(timer);
  }
  if (!response.ok) {
    const data = await response.json().catch(() => ({}));
    throw new Error(data.detail || data.error || `Request failed: ${response.status}`);
  }
  return response.json();
}

function formatElapsed(ms) {
  const totalSeconds = Math.floor(ms / 1000);
  const minutes = String(Math.floor(totalSeconds / 60)).padStart(2, "0");
  const seconds = String(totalSeconds % 60).padStart(2, "0");
  return `${minutes}:${seconds}`;
}

function projectNameFromPrompt(prompt) {
  const words = prompt
    .replace(/[^a-zA-Z0-9 ]/g, " ")
    .split(/\s+/)
    .filter(Boolean)
    .slice(0, 8);
  return words.length ? words.join(" ") : "Untitled decision draft";
}

function cleanScenarioPrompt(prompt) {
  return prompt.replaceAll(OLD_DEFAULT_PROMPT, "").trim();
}

function readStoredArray(key) {
  try {
    const value = JSON.parse(window.localStorage.getItem(key) || "[]");
    return Array.isArray(value) ? value : [];
  } catch {
    return [];
  }
}

function summarizeAgreement(results = []) {
  if (!results.length) return "No engine results are available yet.";
  const recommendations = new Map();
  results.forEach((result) => {
    recommendations.set(result.recommendation, (recommendations.get(result.recommendation) || 0) + 1);
  });
  const sorted = [...recommendations.entries()].sort((a, b) => b[1] - a[1]);
  if (sorted.length === 1) return `All registered engines recommend: ${sorted[0][0]}.`;
  return `Most common recommendation: ${sorted[0][0]} (${sorted[0][1]} of ${results.length} engines).`;
}

function consensusFromResults(results = []) {
  if (!results.length) {
    return {
      label: "No consensus yet",
      strength: 0,
      detail: "Run analysis to compare registered perspectives.",
    };
  }
  const counts = new Map();
  results.forEach((result) => {
    counts.set(result.recommendation, (counts.get(result.recommendation) || 0) + 1);
  });
  const [recommendation, count] = [...counts.entries()].sort((a, b) => b[1] - a[1])[0];
  const strength = count / results.length;
  return {
    label: recommendation,
    strength,
    detail:
      strength === 1
        ? `${count}/${results.length} perspectives agree. No major disagreement detected.`
        : `${count}/${results.length} perspectives agree. Review disagreement before acting.`,
  };
}

function inferEntityKind(label = "") {
  const text = label.toLowerCase();
  if (["competitor", "investor", "customer", "employee", "team"].some((word) => text.includes(word))) return "actor";
  if (["cash", "runway", "revenue", "funding", "morale", "rate"].some((word) => text.includes(word))) return "resource";
  if (["launch", "quits", "recession", "press", "risk", "event"].some((word) => text.includes(word))) return "event";
  if (["bankrupt", "out of cash", "growth", "secured", "success", "failure"].some((word) => text.includes(word))) return "outcome";
  return "state";
}

function trimLabel(label = "", limit = 24) {
  return label.length > limit ? `${label.slice(0, limit - 1)}...` : label;
}

function buildWorldMap(scenario) {
  if (!scenario) return { lanes: [], nodes: [], links: [] };
  const laneSpecs = [
    ["actor", "Actors", scenario.actors ?? []],
    ["resource", "Resources", scenario.resources ?? []],
    ["process", "Processes", scenario.processes ?? []],
    ["variable", "Variables", scenario.variables ?? []],
    ["event", "Events", scenario.events ?? []],
    ["decision", "Decisions", scenario.decisions ?? []],
    ["risk", "Risks", scenario.risks ?? []],
    ["objective", "Objectives", scenario.objectives ?? []],
    ["constraint", "Constraints", scenario.constraints ?? []],
  ];
  const laneWidth = WORLD_CANVAS.width / laneSpecs.length;
  const lanes = laneSpecs.map(([kind, label], index) => ({
    kind,
    label,
    x: index * laneWidth,
    width: laneWidth,
    center: index * laneWidth + laneWidth / 2,
  }));
  const nodes = laneSpecs.flatMap(([kind, laneLabel, items], laneIndex) => {
    const lane = lanes[laneIndex];
    return items.slice(0, 5).map((item, itemIndex) => ({
      id: item.id,
      key: `${kind}:${item.id}`,
      kind,
      lane: laneLabel,
      label: item.label,
      description: item.description ?? "",
      x: lane.center,
      y: 96 + itemIndex * 58,
      width: Math.min(116, laneWidth - 18),
      height: 38,
    }));
  });
  const nodeById = new Map(nodes.map((node) => [node.id, node]));
  const links = (scenario.relationships ?? [])
    .map((relationship, index) => {
      const source = nodeById.get(relationship.source);
      const target = nodeById.get(relationship.target);
      if (!source || !target) return null;
      return {
        ...relationship,
        key: `${relationship.source}-${relationship.target}-${index}`,
        source,
        target,
      };
    })
    .filter(Boolean)
    .slice(0, 24);
  const connectedIds = new Set();
  links.forEach((link) => {
    connectedIds.add(link.source.id);
    connectedIds.add(link.target.id);
  });
  const enrichedNodes = nodes.map((node) => ({
    ...node,
    disconnected: !connectedIds.has(node.id),
  }));
  return { lanes, nodes: enrichedNodes, links };
}

function variableInspector(selectedNode, worldMap, projection) {
  const variables = worldMap.nodes.filter((node) => node.kind === "variable");
  const scores = projection?.influence_scores ?? {};
  const ranked = variables
    .map((node) => ({ ...node, influence: Math.round(scores[node.id] ?? 0) }))
    .sort((a, b) => b.influence - a.influence);
  const active = selectedNode?.kind === "variable" ? selectedNode : ranked[0] ?? null;
  if (!active) return { active: null, ranked: [], incoming: [], outgoing: [] };
  return {
    active: { ...active, influence: Math.round(scores[active.id] ?? 0) },
    ranked,
    incoming: worldMap.links.filter((link) => link.target.id === active.id),
    outgoing: worldMap.links.filter((link) => link.source.id === active.id),
  };
}

function buildHealthSummary(critic, analysis) {
  const grouped = analysis?.context?.warnings_grouped ?? {};
  const metrics = critic?.metrics ?? {};
  const problems = [
    ["Missing transitions", metrics.missing_transitions ?? grouped.missing_transitions?.count ?? 0],
    ["Disconnected nodes", metrics.disconnected_world_nodes ?? 0],
    ["Events without effects", metrics.events_without_effects ?? 0],
    ["Objectives without inputs", metrics.objectives_without_inputs ?? 0],
    ["Generic relationships", metrics.generic_relationships ?? 0],
    ["Sparse states", metrics.sparse_states ?? 0],
    ["Dead ends", metrics.dead_end_states ?? grouped.dead_end_states?.count ?? 0],
    ["Probability warnings", metrics.probability_warnings ?? grouped.probability_warnings?.count ?? 0],
  ];
  const priorities = (critic?.explanation ?? []).slice(0, 4);
  return { problems, priorities };
}

function splitHealth(critic, projection) {
  const metrics = critic?.metrics ?? {};
  return [
    ["World Model", metrics.world_model_health ?? metrics.quality_score ?? 0],
    ["Projection", projection?.projection_health ?? metrics.projection_health ?? 0],
    ["Engine Confidence", Math.round((metrics.engine_confidence ?? critic?.confidence ?? 0) * 100)],
  ];
}

function causalExplorerFor(selectedNode, worldMap) {
  if (!selectedNode) return { incoming: [], outgoing: [], chains: [] };
  const incoming = worldMap.links.filter((link) => link.target.id === selectedNode.id);
  const outgoing = worldMap.links.filter((link) => link.source.id === selectedNode.id);
  const secondHop = outgoing.flatMap((link) =>
    worldMap.links
      .filter((next) => next.source.id === link.target.id)
      .map((next) => [selectedNode, link.target, next.target]),
  );
  const thirdHop = secondHop.flatMap((chain) =>
    worldMap.links
      .filter((next) => next.source.id === chain[2].id)
      .map((next) => [...chain, next.target]),
  );
  const direct = outgoing.map((link) => [selectedNode, link.target]);
  return { incoming, outgoing, chains: [...direct, ...secondHop, ...thirdHop].slice(0, 6) };
}

function formatSigned(value) {
  const number = Number(value ?? 0);
  return number > 0 ? `+${number}` : `${number}`;
}

function formatOutlook(value) {
  const number = Number(value ?? 0);
  return Number.isFinite(number) ? number.toFixed(1) : "0.0";
}

function rewardPhrase(reward) {
  const number = Number(reward ?? 0);
  if (number > 0) return `helps ${formatSigned(number)}`;
  if (number < 0) return `hurts ${formatSigned(number)}`;
  return "neutral";
}

function transitionLabel(transition) {
  return `${Math.round(Number(transition.probability ?? 0) * 100)}% chance, ${rewardPhrase(transition.reward)}`;
}

function plainMdpExplanation(model, explanation, transitions, selectedActionLabel) {
  if (!model || !explanation) {
    return {
      headline: "Select a situation to see the decision story.",
      takeaway: "The projection turns the world model into situations, choices, likely outcomes, and scores.",
      rows: [],
    };
  }
  const bestAction = explanation.action ?? "No action";
  const bestValue = explanation.value ?? 0;
  const rows = (explanation.rows ?? []).map((row) => {
    const chance = Math.round(row.probability * 100);
    const immediate = row.reward > 0
      ? `helps right away (${formatSigned(row.reward)})`
      : row.reward < 0
        ? `hurts right away (${formatSigned(row.reward)})`
        : "has no immediate effect";
    return `${chance}% chance of ${row.target}: ${immediate}, then leaves a future outlook of ${formatOutlook(row.future_value)}.`;
  });
  const actionCoverage = transitions.length
    ? `For ${selectedActionLabel}, the model lists ${transitions.length} possible future outcome${transitions.length === 1 ? "" : "s"}.`
    : `For ${selectedActionLabel}, the model has no possible futures from this situation yet.`;
  return {
    headline: `From ${explanation.state}, the best modeled move is ${bestAction}.`,
    takeaway: `${actionCoverage} If the model is trusted, this situation has a future outlook of about ${formatOutlook(bestValue)}.`,
    rows,
  };
}

function buildReviewSummary(model, analysis, issues, includeJson) {
  const scenario = analysis?.scenario;
  const results = analysis?.results ?? [];
  const critic = results.find((result) => result.engine === "scenario_critic");
  const analyticResults = results.filter((result) => result.engine !== "scenario_critic");
  const actions = model.actions.map((action) => action.label);
  const states = model.states.map((state) => state.label);
  const actors = scenario?.actors?.map((item) => item.label) ?? [];
  const resources = scenario?.resources?.map((item) => item.label) ?? [];
  const processes = scenario?.processes?.map((item) => item.label) ?? [];
  const variables = scenario?.variables?.map((item) => {
    const current = item.current !== undefined && item.current !== null ? ` (${item.current}${item.unit ? ` ${item.unit}` : ""})` : "";
    return `${item.label}${current}`;
  }) ?? [];
  const events = scenario?.events?.map((item) => item.label) ?? [];
  const risks = scenario?.risks?.map((item) => item.label) ?? [];
  const constraints = scenario?.constraints?.map((item) => item.label) ?? [];
  const relationships = scenario?.relationships?.map((item) => `${item.source} -> ${item.target}: ${item.label}`) ?? [];
  const influenceScores = analysis?.projection?.influence_scores ?? analysis?.context?.projection?.influence_scores ?? {};
  const objectives = scenario?.objectives?.map((objective) => objective.label) ?? ["Maximize practical long-term value."];
  const assumptions = scenario?.assumptions ?? [
    "Transition probabilities are treated as editable assumptions.",
    "Rewards encode practical preference for outcomes.",
  ];
  const disagreement = new Set(analyticResults.map((result) => result.recommendation)).size > 1
    ? analyticResults.map((result) => `${result.label}: ${result.recommendation}`).join("; ")
    : "None among currently registered engines.";
  const selectedBest = analysis?.context?.selected_best_action;
  const perspectiveTension = selectedBest && analyticResults.some((result) => result.recommendation !== selectedBest)
    ? `Selected-state best action is ${selectedBest}, while perspectives recommend: ${analyticResults.map((result) => `${result.label} -> ${result.recommendation}`).join("; ")}.`
    : "No selected-state/global recommendation tension detected.";
  const weaknessList = [
    issues.length ? "Some structural warnings remain in the scenario." : null,
    "Scenario is currently represented through an MDP projection.",
    "No explicit competitor/adversary model unless encoded in states or transitions.",
      "No timeline or forked simulation history yet.",
      critic ? `Scenario critic health: ${critic.recommendation}.` : null,
  ].filter(Boolean);

  const lines = [
    "# Xybernetex Decision Lab Summary",
    "",
    "## Scenario",
    model.title,
    "",
    "## Entities",
    ...states.map((state) => `- ${state}`),
    "",
    "## World Model",
    "",
    "### Actors",
    ...(actors.length ? actors.map((item) => `- ${item}`) : ["- None modeled."]),
    "",
    "### Resources",
    ...(resources.length ? resources.map((item) => `- ${item}`) : ["- None modeled."]),
    "",
    "### Processes",
    ...(processes.length ? processes.map((item) => `- ${item}`) : ["- None modeled."]),
    "",
    "### Variables",
    ...(variables.length ? variables.map((item) => `- ${item}`) : ["- None modeled."]),
    "",
    "### Influence Scores",
    ...(Object.keys(influenceScores).length
      ? Object.entries(influenceScores).map(([id, score]) => `- ${id}: ${score}`)
      : ["- None computed."]),
    "",
    "### Events",
    ...(events.length ? events.map((item) => `- ${item}`) : ["- None modeled."]),
    "",
    "### Risks",
    ...(risks.length ? risks.map((item) => `- ${item}`) : ["- None modeled."]),
    "",
    "### Constraints",
    ...(constraints.length ? constraints.map((item) => `- ${item}`) : ["- None modeled."]),
    "",
    "### Relationships",
    ...(relationships.length ? relationships.map((item) => `- ${item}`) : ["- None modeled."]),
    "",
    "## Decisions",
    ...actions.map((action) => `- ${action}`),
    "",
    "## Objectives",
    ...objectives.map((objective) => `- ${objective}`),
    "",
    "## Assumptions",
    ...assumptions.map((assumption) => `- ${assumption}`),
    "",
    "## Perspectives",
    ...results.flatMap((result) => [
      "",
      `### ${result.label}`,
      `Recommendation: ${result.recommendation}`,
      `Confidence: ${Math.round(result.confidence * 100)}%`,
      `Summary: ${result.summary}`,
      `Metrics: ${JSON.stringify(result.metrics)}`,
    ]),
    "",
    "## Engine Agreement",
    summarizeAgreement(results),
    "",
    "## Areas of Disagreement",
    disagreement,
    "",
    "## Contradictions / Tensions",
    perspectiveTension,
    "",
    "## Known Weaknesses",
    ...weaknessList.map((weakness) => `- ${weakness}`),
  ];

  if (includeJson) {
    lines.push("", "## Scenario JSON", "```json", JSON.stringify(scenario ?? model, null, 2), "```");
  }

  return lines.join("\n");
}

function App() {
  const [scenarios, setScenarios] = useState([]);
  const [model, setModel] = useState(null);
  const [result, setResult] = useState(null);
  const [issues, setIssues] = useState([]);
  const [explanation, setExplanation] = useState(null);
  const [analysis, setAnalysis] = useState(null);
  const [worldScenario, setWorldScenario] = useState(null);
  const [engines, setEngines] = useState([]);
  const [summary, setSummary] = useState("");
  const [includeJsonInSummary, setIncludeJsonInSummary] = useState(false);
  const [summaryCopied, setSummaryCopied] = useState(false);
  const [assistantInput, setAssistantInput] = useState("");
  const [assistantMode, setAssistantMode] = useState("explain");
  const [assistantHistory, setAssistantHistory] = useState(() => readStoredArray(STORAGE_KEYS.assistantHistory));
  const [assistantBusy, setAssistantBusy] = useState(false);
  const [pendingProposal, setPendingProposal] = useState(null);
  const [selectedWorldNode, setSelectedWorldNode] = useState(null);
  const [restorePoints, setRestorePoints] = useState(() => readStoredArray(STORAGE_KEYS.restorePoints));
  const [scenarioId, setScenarioId] = useState("");
  const [algorithm, setAlgorithm] = useState("value_iteration");
  const [selectedState, setSelectedState] = useState("");
  const [selectedAction, setSelectedAction] = useState("");
  const [draggingState, setDraggingState] = useState(null);
  const [llamaPrompt, setLlamaPrompt] = useState("");
  const [draft, setDraft] = useState({
    active: false,
    elapsed: 0,
    step: -1,
    project: "No active draft",
    note: "The backend returns a validated scenario and compares every registered engine.",
    error: "",
  });

  const svgRef = useRef(null);
  const dragRef = useRef(null);
  const timerRef = useRef(null);
  const stepTimersRef = useRef([]);

  const selectedActionLabel = useMemo(
    () => model?.actions.find((action) => action.id === selectedAction)?.label ?? selectedAction,
    [model, selectedAction],
  );

  const labelAction = useCallback(
    (id) => model?.actions.find((action) => action.id === id)?.label ?? id,
    [model],
  );

  const selectedTransitions = useMemo(
    () =>
      model?.transitions.filter(
        (transition) => transition.from === selectedState && transition.action === selectedAction,
      ) ?? [],
    [model, selectedAction, selectedState],
  );

  const consensus = useMemo(
    () => consensusFromResults((analysis?.results ?? []).filter((item) => item.engine !== "scenario_critic")),
    [analysis],
  );
  const criticResult = useMemo(
    () => analysis?.results?.find((item) => item.engine === "scenario_critic"),
    [analysis],
  );
  const perspectiveResults = useMemo(
    () => analysis?.results?.filter((item) => item.engine !== "scenario_critic") ?? [],
    [analysis],
  );
  const worldMap = useMemo(() => buildWorldMap(analysis?.scenario ?? worldScenario), [analysis, worldScenario]);
  const healthSummary = useMemo(() => buildHealthSummary(criticResult, analysis), [analysis, criticResult]);
  const projectionReport = analysis?.projection ?? analysis?.context?.projection ?? null;
  const healthSplit = useMemo(() => splitHealth(criticResult, projectionReport), [criticResult, projectionReport]);
  const selectedWorldObject = useMemo(
    () => worldMap.nodes.find((node) => node.key === selectedWorldNode) ?? worldMap.nodes[0] ?? null,
    [selectedWorldNode, worldMap],
  );
  const selectedVariable = useMemo(
    () => variableInspector(selectedWorldObject, worldMap, projectionReport),
    [projectionReport, selectedWorldObject, worldMap],
  );
  const causalExplorer = useMemo(
    () => causalExplorerFor(selectedWorldObject, worldMap),
    [selectedWorldObject, worldMap],
  );
  const mdpStory = useMemo(
    () => plainMdpExplanation(model, explanation, selectedTransitions, selectedActionLabel),
    [explanation, model, selectedActionLabel, selectedTransitions],
  );

  const assistantContext = useMemo(
    () => ({
      selected_state: selectedState,
      selected_state_label: model?.states.find((state) => state.id === selectedState)?.label,
      selected_action: selectedAction,
      selected_action_label: model?.actions.find((action) => action.id === selectedAction)?.label,
      selected_transitions: selectedTransitions,
      selected_q_values: explanation?.q_values ?? {},
      selected_state_value: explanation?.value,
      selected_best_action: explanation?.action,
      selected_world_object: selectedWorldObject,
      selected_causal_inputs: causalExplorer.incoming.map((link) => ({
        source: link.source.label,
        label: link.label,
        description: link.description,
      })),
      selected_causal_outputs: causalExplorer.outgoing.map((link) => ({
        label: link.label,
        target: link.target.label,
        description: link.description,
      })),
      selected_causal_chains: causalExplorer.chains.map((chain) => chain.map((node) => node.label)),
      engine_results: analysis?.results ?? [],
      issues,
    }),
    [analysis, causalExplorer, explanation, issues, model, selectedAction, selectedState, selectedTransitions, selectedWorldObject],
  );

  const solveModel = useCallback(async (nextModel, nextAlgorithm, nextState, nextAction, nextScenario = undefined) => {
    if (!nextModel) return;
    const scenarioPayload = nextScenario !== undefined
      ? nextScenario
      : (worldScenario ? { ...worldScenario, mdp: nextModel, mdp_projection: nextModel } : null);
    const solved = await jsonFetch("/api/solve", {
      method: "POST",
      body: JSON.stringify({ model: nextModel, algorithm: nextAlgorithm }),
    });
    const validation = await jsonFetch("/api/validate", {
      method: "POST",
      body: JSON.stringify(nextModel),
    });
    const explained = await jsonFetch("/api/explain", {
      method: "POST",
      body: JSON.stringify({
        model: nextModel,
        algorithm: nextAlgorithm,
        state_id: nextState || nextModel.states[0]?.id,
      }),
    });
    const compared = await jsonFetch("/api/analyze", {
      method: "POST",
      body: JSON.stringify({
        model: scenarioPayload ? undefined : nextModel,
        scenario: scenarioPayload || undefined,
        context: {
          selected_state: nextState || nextModel.states[0]?.id,
          selected_action: nextAction || nextModel.actions[0]?.id,
        },
      }),
    });
    setResult(solved);
    setIssues(validation);
    setExplanation(explained);
    setAnalysis(compared);
    setWorldScenario(compared.scenario);
  }, [worldScenario]);

  function resetAssistantThread() {
    setAssistantHistory([]);
    setAssistantInput("");
    setPendingProposal(null);
    setAssistantBusy(false);
    setSelectedWorldNode(null);
  }

  const loadScenario = useCallback(
    async (id) => {
      resetAssistantThread();
      const loaded = normalizeLayout(await jsonFetch(`/api/scenarios/${id}`));
      setModel(loaded);
      setWorldScenario(null);
      setScenarioId(id);
      const firstState = loaded.states[0]?.id ?? "";
      const firstAction = loaded.actions[0]?.id ?? "";
      setSelectedState(firstState);
      setSelectedAction(firstAction);
      await solveModel(loaded, algorithm, firstState, firstAction, null);
    },
    [algorithm, solveModel],
  );

  useEffect(() => {
    async function init() {
      const list = await jsonFetch("/api/scenarios");
      const engineList = await jsonFetch("/api/engines");
      setScenarios(list);
      setEngines(engineList);
      if (list[0]) await loadScenario(list[0].id);
    }
    init().catch((error) => {
      setDraft((current) => ({ ...current, error: error.message, note: error.message }));
    });
  }, []);

  useEffect(() => {
    window.localStorage.setItem(STORAGE_KEYS.assistantHistory, JSON.stringify(assistantHistory.slice(-40)));
  }, [assistantHistory]);

  useEffect(() => {
    window.localStorage.setItem(STORAGE_KEYS.restorePoints, JSON.stringify(restorePoints.slice(-12)));
  }, [restorePoints]);

  useEffect(() => {
    return () => {
      if (timerRef.current) window.clearInterval(timerRef.current);
      stepTimersRef.current.forEach((timer) => window.clearTimeout(timer));
    };
  }, []);

  async function updateModel(nextModel, shouldSolve = true, nextState = selectedState) {
    setModel(nextModel);
    if (shouldSolve) await solveModel(nextModel, algorithm, nextState, selectedAction);
  }

  function svgPoint(event) {
    const svg = svgRef.current;
    const rect = svg.getBoundingClientRect();
    return {
      x: ((event.clientX - rect.left) / rect.width) * CANVAS.width,
      y: ((event.clientY - rect.top) / rect.height) * CANVAS.height,
    };
  }

  function onPointerDown(event, stateId) {
    event.preventDefault();
    event.stopPropagation();
    svgRef.current?.setPointerCapture?.(event.pointerId);
    const point = svgPoint(event);
    const state = model?.states.find((item) => item.id === stateId);
    dragRef.current = {
      id: stateId,
      pointerId: event.pointerId,
      startX: point.x,
      startY: point.y,
      offsetX: state ? state.x - point.x : 0,
      offsetY: state ? state.y - point.y : 0,
      moved: false,
    };
    setDraggingState(stateId);
    setSelectedState(stateId);
  }

  function onPointerMove(event) {
    if (!dragRef.current) return;
    event.preventDefault();
    const point = svgPoint(event);
    const drag = dragRef.current;
    if (Math.abs(point.x - drag.startX) > 1 || Math.abs(point.y - drag.startY) > 1) {
      drag.moved = true;
    }
    setModel((current) => {
      if (!current) return current;
      return {
        ...current,
        states: current.states.map((state) =>
          state.id === drag.id
            ? {
                ...state,
                x: clamp(point.x + drag.offsetX, MIN_X, MAX_X),
                y: clamp(point.y + drag.offsetY, MIN_Y, MAX_Y),
              }
            : state,
        ),
      };
    });
  }

  async function onPointerUp() {
    const drag = dragRef.current;
    if (drag?.pointerId !== undefined) {
      svgRef.current?.releasePointerCapture?.(drag.pointerId);
    }
    dragRef.current = null;
    setDraggingState(null);
    if (drag && !drag.moved && model) {
      await solveModel(model, algorithm, drag.id, selectedAction);
    }
  }

  function onPointerCancel() {
    if (dragRef.current?.pointerId !== undefined) {
      svgRef.current?.releasePointerCapture?.(dragRef.current.pointerId);
    }
    dragRef.current = null;
    setDraggingState(null);
  }

  async function updateDiscount(value) {
    const next = { ...model, discount: Number(value) };
    await updateModel(next);
  }

  async function updateTransition(index, field, value) {
    let seen = -1;
    const next = {
      ...model,
      transitions: model.transitions.map((transition) => {
        if (transition.from === selectedState && transition.action === selectedAction) seen += 1;
        if (seen !== index) return transition;
        return { ...transition, [field]: field === "to" ? value : Number(value) };
      }),
    };
    await updateModel(next);
  }

  async function removeTransition(index) {
    let seen = -1;
    const next = {
      ...model,
      transitions: model.transitions.filter((transition) => {
        if (transition.from === selectedState && transition.action === selectedAction) seen += 1;
        return seen !== index;
      }),
    };
    await updateModel(next);
  }

  async function addTransition() {
    const next = {
      ...model,
      transitions: [
        ...model.transitions,
        {
          from: selectedState,
          action: selectedAction,
          to: model.states[0].id,
          probability: 1,
          reward: 0,
        },
      ],
    };
    await updateModel(next);
  }

  function generateSummary() {
    setSummary(buildReviewSummary(model, analysis, issues, includeJsonInSummary));
    setSummaryCopied(false);
  }

  async function copySummary() {
    const nextSummary = summary || buildReviewSummary(model, analysis, issues, includeJsonInSummary);
    setSummary(nextSummary);
    await navigator.clipboard.writeText(nextSummary);
    setSummaryCopied(true);
    window.setTimeout(() => setSummaryCopied(false), 1600);
  }

  async function askAssistant() {
    if (!assistantInput.trim() || assistantBusy) return;
    const userMessage = { role: "user", content: assistantInput.trim(), at: new Date().toISOString() };
    const nextHistory = [...assistantHistory, userMessage];
    setAssistantHistory(nextHistory);
    setAssistantInput("");
    setAssistantBusy(true);
    setPendingProposal(null);

    try {
      const data = await jsonFetch("/api/llm/assist", {
        method: "POST",
        body: JSON.stringify({
          prompt: userMessage.content,
          model,
          scenario: analysis?.scenario ?? worldScenario,
          analysis,
          history: nextHistory,
          mode: assistantMode,
          context: assistantContext,
        }),
      });
      const assistantMessage = {
        role: "assistant",
        content: data.answer || "I prepared a scenario patch proposal.",
        at: new Date().toISOString(),
        response_type: data.response_type,
      };
      setAssistantHistory((current) => [...current, assistantMessage]);
      if (data.response_type === "patch" && (data.proposed_scenario || data.proposed_model)) {
        setPendingProposal(data);
      }
    } catch (error) {
      setAssistantHistory((current) => [
        ...current,
        { role: "assistant", content: error.message, at: new Date().toISOString(), response_type: "error" },
      ]);
    } finally {
      setAssistantBusy(false);
    }
  }

  async function acceptProposal() {
    if (!pendingProposal?.proposed_model && !pendingProposal?.proposed_scenario) return;
    const restorePoint = {
      id: `${Date.now()}`,
      label: `Before: ${pendingProposal.changes?.[0] || "AI patch"}`,
      at: new Date().toISOString(),
      model,
      scenario: analysis?.scenario ?? worldScenario,
    };
    const proposedScenario = pendingProposal.proposed_scenario ?? null;
    const proposed = normalizeLayout(pendingProposal.proposed_model ?? proposedScenario?.mdp_projection ?? proposedScenario?.mdp);
    const firstState = proposed.states[0]?.id ?? "";
    const firstAction = proposed.actions[0]?.id ?? "";
    setRestorePoints((current) => [restorePoint, ...current].slice(0, 12));
    setModel(proposed);
    setWorldScenario(proposedScenario);
    setScenarioId("");
    setSelectedState(firstState);
    setSelectedAction(firstAction);
    setPendingProposal(null);
    setAssistantHistory((current) => [
      ...current,
      { role: "system", content: "Accepted AI patch and created a restore point.", at: new Date().toISOString() },
    ]);
    await solveModel(proposed, algorithm, firstState, firstAction, proposedScenario ?? undefined);
  }

  async function restoreModel(point) {
    const restored = normalizeLayout(point.model);
    const firstState = restored.states[0]?.id ?? "";
    const firstAction = restored.actions[0]?.id ?? "";
    setModel(restored);
    setWorldScenario(point.scenario ?? null);
    setScenarioId("");
    setSelectedState(firstState);
    setSelectedAction(firstAction);
    setAssistantHistory((current) => [
      ...current,
      { role: "system", content: `Restored scenario from ${new Date(point.at).toLocaleString()}.`, at: new Date().toISOString() },
    ]);
    await solveModel(restored, algorithm, firstState, firstAction, point.scenario ?? null);
  }

  function startDraftMonitor(prompt) {
    if (timerRef.current) window.clearInterval(timerRef.current);
    stepTimersRef.current.forEach((timer) => window.clearTimeout(timer));
    const started = Date.now();
    setDraft({
      active: true,
      elapsed: 0,
      step: 0,
      project: projectNameFromPrompt(prompt),
      note: "Asking the Python backend to draft a general decision scenario...",
      error: "",
    });
    timerRef.current = window.setInterval(() => {
      setDraft((current) => ({ ...current, elapsed: Date.now() - started }));
    }, 250);
    stepTimersRef.current = [
      window.setTimeout(() => setDraft((current) => ({ ...current, step: 1 })), 350),
      window.setTimeout(() => setDraft((current) => ({ ...current, step: 2 })), 1200),
      window.setTimeout(() => setDraft((current) => ({ ...current, step: 3 })), 4500),
    ];
  }

  function stopDraftMonitor(success, message = "") {
    if (timerRef.current) window.clearInterval(timerRef.current);
    stepTimersRef.current.forEach((timer) => window.clearTimeout(timer));
    timerRef.current = null;
    stepTimersRef.current = [];
    setDraft((current) => ({
      ...current,
      active: false,
      step: success ? draftSteps.length - 1 : current.step,
      note: message || current.note,
      error: success ? "" : message,
    }));
  }

  async function generateWithLlama() {
    const cleanPrompt = cleanScenarioPrompt(llamaPrompt);
    if (!cleanPrompt) {
      setDraft((current) => ({
        ...current,
        error: "Describe the scenario you want to generate first.",
        note: "Describe the scenario you want to generate first.",
      }));
      return;
    }
    if (cleanPrompt !== llamaPrompt) setLlamaPrompt(cleanPrompt);
    resetAssistantThread();
    startDraftMonitor(cleanPrompt);
    try {
      const data = await jsonFetch("/api/llm/generate", {
        method: "POST",
        body: JSON.stringify({ prompt: cleanPrompt }),
      });
      const drafted = normalizeLayout(data.model);
      const firstState = drafted.states[0]?.id ?? "";
      const firstAction = drafted.actions[0]?.id ?? "";
      setDraft((current) => ({ ...current, step: 4 }));
      setModel(drafted);
      setWorldScenario(data.scenario);
      setScenarioId("");
      setSelectedState(firstState);
      setSelectedAction(firstAction);
      await solveModel(drafted, algorithm, firstState, firstAction, data.scenario);
      stopDraftMonitor(true, data.note || "Loaded a validated Llama-drafted decision scenario.");
    } catch (error) {
      stopDraftMonitor(false, error.message);
    }
  }

  if (!model || !result) {
    return (
      <main className="shell">
        <section className="hero">
          <h1>Xybernetex Decision Lab</h1>
          <p>Loading the Python-backed decision analysis interface.</p>
        </section>
      </main>
    );
  }

  const progress = draft.active
    ? Math.max(8, ((draft.step + 1) / draftSteps.length) * 100)
    : draft.error
      ? 100
      : draft.step >= 0
        ? 100
        : 0;

  return (
    <main className="shell">
      <section className="hero">
        <div>
          <p className="eyebrow">General decision lab - plugin engines - draggable entities</p>
          <h1>Xybernetex Decision Lab</h1>
          <p>
            Describe a decision problem, let Llama draft the scenario, compare reasoning engines,
            and drag the entities until the model makes practical sense.
          </p>
        </div>
        <div className="toolbar">
          <select value={scenarioId} onChange={(event) => loadScenario(event.target.value)} aria-label="Scenario">
            <option value="" disabled>
              Draft scenario
            </option>
            {scenarios.map((scenario) => (
              <option key={scenario.id} value={scenario.id}>
                {scenario.title}
              </option>
            ))}
          </select>
          <select
            value={algorithm}
            onChange={async (event) => {
              setAlgorithm(event.target.value);
              await solveModel(model, event.target.value, selectedState, selectedAction);
            }}
            aria-label="Algorithm"
          >
            <option value="value_iteration">Value Iteration</option>
            <option value="policy_iteration">Policy Iteration</option>
          </select>
          <button onClick={() => solveModel(model, algorithm, selectedState, selectedAction)}>Solve</button>
        </div>
      </section>

      <section className="grid">
        <aside className="panel">
          <div className="heading">
            <span>Scenario</span>
            <strong>{model.title}</strong>
          </div>
          {criticResult && (
            <div className={`health-card score-${criticResult.metrics.quality_score >= 80 ? "ready" : criticResult.metrics.quality_score >= 60 ? "usable" : criticResult.metrics.quality_score >= 40 ? "needs-work" : "prototype"}`}>
              <div>
                <span>Scenario Health</span>
                <strong>{criticResult.metrics.quality_score}%</strong>
              </div>
              <meter min="0" max="100" value={criticResult.metrics.quality_score} />
            </div>
          )}
          <div className="health-dashboard">
            <div className="heading compact">
              <span>Health Split</span>
              <strong>{criticResult?.metrics?.quality_score ?? 0}%</strong>
            </div>
            {healthSplit.map(([label, value]) => (
              <div className="problem-row" key={label}>
                <span>{label}</span>
                <strong>{value}%</strong>
              </div>
            ))}
          </div>
          <div className="health-dashboard">
            <div className="heading compact">
              <span>Problems</span>
              <strong>{healthSummary.problems.reduce((total, [, count]) => total + count, 0)}</strong>
            </div>
            {healthSummary.problems.map(([label, count]) => (
              <div className="problem-row" key={label}>
                <span>{label}</span>
                <strong>{count}</strong>
              </div>
            ))}
          </div>
          <div className="priority-list">
            <div className="heading compact">
              <span>Priorities</span>
              <strong>{healthSummary.priorities.length}</strong>
            </div>
            {healthSummary.priorities.length ? (
              healthSummary.priorities.map((priority, index) => (
                <p key={priority}><strong>{index + 1}.</strong> {priority}</p>
              ))
            ) : (
              <p>No priority fixes surfaced.</p>
            )}
          </div>
          <label>
            Discount
            <input
              type="range"
              min="0"
              max="0.99"
              step="0.01"
              value={model.discount}
              onChange={(event) => updateDiscount(event.target.value)}
            />
            <output>{Number(model.discount).toFixed(2)}</output>
          </label>
          <label>
            Entity
            <select
              value={selectedState}
              onChange={async (event) => {
                setSelectedState(event.target.value);
                await solveModel(model, algorithm, event.target.value, selectedAction);
              }}
            >
              {model.states.map((state) => (
                <option key={state.id} value={state.id}>
                  {state.label}
                </option>
              ))}
            </select>
          </label>
          <label>
            Action
            <select
              value={selectedAction}
              onChange={async (event) => {
                setSelectedAction(event.target.value);
                await solveModel(model, algorithm, selectedState, event.target.value);
              }}
            >
              {model.actions.map((action) => (
                <option key={action.id} value={action.id}>
                  {action.label}
                </option>
              ))}
            </select>
          </label>
          <div className="issues">
            {analysis?.context?.warnings_grouped ? (
              Object.entries(analysis.context.warnings_grouped).map(([key, group]) => (
                <details key={key}>
                  <summary>{key.replaceAll("_", " ")}: {group.count}</summary>
                  {group.details.map((detail) => <p key={detail}>{detail}</p>)}
                </details>
              ))
            ) : issues.length ? (
              issues.map((issue) => <p key={issue.message}>{issue.message}</p>)
            ) : (
              <p>All structural invariants pass.</p>
            )}
          </div>
        </aside>

        <section className="canvas-panel workbench-panel">
          <div className="heading compact">
            <span>World Model Map</span>
            <strong>{worldMap.nodes.length} objects / {worldMap.links.length} links</strong>
          </div>
          <svg
            className="world-map"
            viewBox={`0 0 ${WORLD_CANVAS.width} ${WORLD_CANVAS.height}`}
            role="img"
            aria-label="Typed causal world model map"
          >
            <defs>
              <marker id="world-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto">
                <path d="M 0 0 L 10 5 L 0 10 z" fill="#789188" />
              </marker>
            </defs>
            {worldMap.lanes.map((lane) => (
              <g key={lane.kind} className={`world-lane kind-${lane.kind}`}>
                <rect x={lane.x + 5} y="10" width={lane.width - 10} height={WORLD_CANVAS.height - 20} rx="7" />
                <text x={lane.center} y="36">{lane.label}</text>
              </g>
            ))}
            {worldMap.links.map((link) => {
              const curve = Math.max(24, Math.abs(link.target.x - link.source.x) * 0.28);
              return (
                <g key={link.key} className="world-link">
                  <path
                    d={`M ${link.source.x} ${link.source.y + 19} C ${link.source.x + curve} ${link.source.y + 19}, ${link.target.x - curve} ${link.target.y - 19}, ${link.target.x} ${link.target.y - 19}`}
                  />
                  <text x={(link.source.x + link.target.x) / 2} y={(link.source.y + link.target.y) / 2 - 6}>
                    {trimLabel(link.label, 18)}
                  </text>
                </g>
              );
            })}
            {worldMap.nodes.map((node) => (
              <g
                key={node.key}
                className={`world-object kind-${node.kind}${selectedWorldObject?.key === node.key ? " selected" : ""}${node.disconnected ? " disconnected" : ""}`}
                onClick={() => setSelectedWorldNode(node.key)}
              >
                <title>{node.description || node.label}</title>
                <rect x={node.x - node.width / 2} y={node.y - node.height / 2} width={node.width} height={node.height} rx="7" />
                <text x={node.x} y={node.y + 4}>{trimLabel(node.label, 20)}</text>
              </g>
            ))}
          </svg>
          <p className="graph-note">The world model is the real system. Projection panels below show how engines simplify it.</p>

          <div className="causal-panel">
            <div className="heading compact">
              <span>Causal Explorer</span>
              <strong>{selectedWorldObject ? selectedWorldObject.label : "No object"}</strong>
            </div>
            {selectedWorldObject ? (
              <>
                <p>{selectedWorldObject.description || `${selectedWorldObject.label} is modeled as ${selectedWorldObject.kind}.`}</p>
                <div className="causal-columns">
                  <div>
                    <span>Inputs</span>
                    {causalExplorer.incoming.length ? causalExplorer.incoming.map((link) => (
                      <p key={link.key}>{link.source.label} {"->"} {link.label}</p>
                    )) : <p>None modeled.</p>}
                  </div>
                  <div>
                    <span>Outputs</span>
                    {causalExplorer.outgoing.length ? causalExplorer.outgoing.map((link) => (
                      <p key={link.key}>{link.label} {"->"} {link.target.label}</p>
                    )) : <p>None modeled.</p>}
                  </div>
                </div>
                <div className="causal-chains">
                  <span>Chains</span>
                  {causalExplorer.chains.length ? causalExplorer.chains.map((chain, index) => (
                    <p key={`${chain.map((node) => node.key).join("-")}-${index}`}>
                      {chain.map((node) => node.label).join(" -> ")}
                    </p>
                  )) : <p>No causal chain starts here yet.</p>}
                </div>
              </>
            ) : (
              <p>Select a world object to inspect its causal neighborhood.</p>
            )}
          </div>

          <div className="variable-panel">
            <div className="heading compact">
              <span>Variable Inspector</span>
              <strong>{selectedVariable.active ? `${selectedVariable.active.influence} influence` : "No variables"}</strong>
            </div>
            {selectedVariable.active ? (
              <>
                <p>{selectedVariable.active.description || `${selectedVariable.active.label} is a central quantity the world model tracks.`}</p>
                <div className="variable-focus">
                  <div>
                    <span>Variable</span>
                    <strong>{selectedVariable.active.label}</strong>
                  </div>
                  <meter min="0" max="100" value={selectedVariable.active.influence} />
                </div>
                <div className="causal-columns">
                  <div>
                    <span>Affected By</span>
                    {selectedVariable.incoming.length ? selectedVariable.incoming.map((link) => (
                      <p key={link.key}>{link.source.label} {"->"} {link.label}</p>
                    )) : <p>No modeled inputs yet.</p>}
                  </div>
                  <div>
                    <span>Influences</span>
                    {selectedVariable.outgoing.length ? selectedVariable.outgoing.map((link) => (
                      <p key={link.key}>{link.label} {"->"} {link.target.label}</p>
                    )) : <p>No modeled outputs yet.</p>}
                  </div>
                </div>
                <div className="influence-list">
                  <span>Influence Scores</span>
                  {selectedVariable.ranked.length ? selectedVariable.ranked.slice(0, 5).map((variable) => (
                    <button key={variable.key} onClick={() => setSelectedWorldNode(variable.key)}>
                      <span>{variable.label}</span>
                      <strong>{variable.influence}</strong>
                    </button>
                  )) : <p>No scored variables yet.</p>}
                </div>
              </>
            ) : (
              <p>Add variables like demand, capacity, budget, reliability, or confidence to make the world model easier to debug.</p>
            )}
          </div>

          <div className="projection-panel">
            <div className="heading compact">
              <span>MDP Projection</span>
              <strong>{selectedActionLabel}</strong>
            </div>
            {projectionReport && (
              <div className="projection-builder">
                <div className="heading compact">
                  <span>Projection Builder</span>
                  <strong>{Math.round((projectionReport.coverage ?? 0) * 100)}% coverage</strong>
                </div>
                <div className="projection-stages">
                  {projectionReport.stages?.map((stage) => (
                    <div key={stage.name}>
                      <span>{stage.name}</span>
                      <p>{stage.summary}</p>
                    </div>
                  ))}
                </div>
                {projectionReport.unrepresented_world_ids?.length ? (
                  <p className="graph-note">Not represented yet: {projectionReport.unrepresented_world_ids.slice(0, 8).join(", ")}</p>
                ) : (
                  <p className="graph-note">All connected world objects are represented by the projection builder.</p>
                )}
              </div>
            )}
            <div className="mdp-explainer">
              <div>
                <span>Plain-English Reading</span>
                <strong>{mdpStory.headline}</strong>
              </div>
              <p>{mdpStory.takeaway}</p>
              <ul>
                {mdpStory.rows.length ? (
                  mdpStory.rows.map((row) => <li key={row}>{row}</li>)
                ) : (
                  <li>Add transitions for this action to describe what could happen next.</li>
                )}
              </ul>
            </div>
            <svg
              className="mdp-map"
              ref={svgRef}
              viewBox={`0 0 ${CANVAS.width} ${CANVAS.height}`}
              role="img"
              aria-label="Draggable MDP projection graph"
              onPointerMove={onPointerMove}
              onPointerUp={onPointerUp}
              onPointerCancel={onPointerCancel}
              onPointerLeave={onPointerUp}
            >
              <defs>
                <marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                  <path d="M 0 0 L 10 5 L 0 10 z" fill="#789188" />
                </marker>
              </defs>
              {model.transitions
                .filter((transition) => transition.action === selectedAction)
                .map((transition, index) => {
                  const from = model.states.find((state) => state.id === transition.from);
                  const to = model.states.find((state) => state.id === transition.to);
                  if (!from || !to) return null;
                  return (
                    <g key={`${transition.from}-${transition.to}-${index}`}>
                      <line className="edge" x1={from.x} y1={from.y} x2={to.x} y2={to.y} />
                      <text className="edge-label" x={(from.x + to.x) / 2} y={(from.y + to.y) / 2 - 8}>
                        {transitionLabel(transition)}
                      </text>
                    </g>
                  );
                })}
              {model.states.map((state) => (
                <g
                  key={state.id}
                  className={`node kind-${inferEntityKind(state.label)}${state.id === selectedState ? " active" : ""}${state.id === draggingState ? " dragging" : ""}`}
                  onPointerDown={(event) => onPointerDown(event, state.id)}
                >
                  <circle cx={state.x} cy={state.y} r={NODE_RADIUS} />
                  <text x={state.x} y={state.y - 4}>
                    {state.label}
                  </text>
                  <text className="value" x={state.x} y={state.y + 16}>
                    Outlook {formatOutlook(result.values[state.id])}
                  </text>
                </g>
              ))}
            </svg>
            <p className="graph-note">Drag situations here. Edges show chance and immediate effect for {selectedActionLabel}.</p>
          </div>
          <div className="summary-box">
            <div className="heading compact">
              <span>AI Review Summary</span>
              <div className="summary-actions">
                <label className="inline-check">
                  <input
                    type="checkbox"
                    checked={includeJsonInSummary}
                    onChange={(event) => setIncludeJsonInSummary(event.target.checked)}
                  />
                  Include JSON
                </label>
                <button onClick={generateSummary}>Generate Summary</button>
                <button onClick={copySummary}>{summaryCopied ? "Copied" : "Copy AI Review Summary"}</button>
              </div>
            </div>
            <textarea
              className="summary-output"
              value={summary}
              onChange={(event) => setSummary(event.target.value)}
              placeholder="Click Generate Summary to create a markdown brief for another LLM or human reviewer."
            />
          </div>
        </section>

        <aside className="panel">
          <div className="heading">
            <span>Practical Recommendation</span>
            <strong>{explanation?.state}</strong>
          </div>
          <div className="decision-story">
            <span>Decision Story</span>
            <strong>{mdpStory.headline}</strong>
            <p>{mdpStory.takeaway}</p>
          </div>
          <div className="recommendation-stack">
            <div className="consensus-card">
              <div>
                <span>Consensus</span>
                <strong>{consensus.label}</strong>
              </div>
              <meter min="0" max="1" value={consensus.strength} />
              <p>{consensus.detail}</p>
            </div>
            {perspectiveResults.map((item) => (
                <div className="engine-card" key={item.engine}>
                  <div>
                    <span>{item.label}</span>
                  <strong>{item.recommendation}</strong>
                </div>
                <meter min="0" max="1" value={item.confidence} />
                  <p>{item.summary}</p>
                  <small>{engines.find((engine) => engine.id === item.engine)?.perspective}</small>
                </div>
              ))}
            </div>
          <div className="metrics">
            <div>
              <span>Best modeled move</span>
              <strong>{explanation?.action}</strong>
            </div>
            <div>
              <span>Future outlook</span>
              <strong>{formatOutlook(explanation?.value)}</strong>
            </div>
            <div>
              <span>Solving passes</span>
              <strong>{result.iterations}</strong>
            </div>
            <div>
              <span>Remaining change</span>
              <strong>{result.bellman_error}</strong>
            </div>
          </div>
          <div className="why">
            {explanation?.rows.map((row) => (
              <p key={`${row.target}-${row.probability}-${row.reward}`}>
                {Math.round(row.probability * 100)}% chance of {row.target}. This {rewardPhrase(row.reward)} right away, then leaves a future outlook of {formatOutlook(row.future_value)}.
              </p>
            ))}
          </div>
          <details className="math-details">
            <summary>Advanced math details</summary>
            <table>
              <thead>
                <tr>
                  <th>Move</th>
                  <th>Projected outlook</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(explanation?.q_values ?? {}).map(([actionId, value]) => (
                  <tr key={actionId}>
                    <td>{labelAction(actionId)}</td>
                    <td>{value}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </details>
        </aside>
      </section>

      <section className="assistant-section">
        <div className="panel assistant-panel">
          <div className="heading">
            <span>AI Assistant</span>
            <strong>{pendingProposal ? "Patch pending" : assistantMode}</strong>
          </div>
          <div className="assistant-grid">
            <div className="chat-column">
              <div className="mode-tabs" role="tablist" aria-label="Assistant mode">
                {["explain", "critique", "suggest", "patch"].map((mode) => (
                  <button
                    key={mode}
                    className={assistantMode === mode ? "active" : ""}
                    onClick={() => setAssistantMode(mode)}
                  >
                    {mode}
                  </button>
                ))}
              </div>
              <div className="ask-perspectives">
          {perspectiveResults.map((item) => (
                  <button
                    key={item.engine}
                    onClick={() =>
                      setAssistantInput(
                        `Explain the ${item.label} perspective. Why does it recommend ${item.recommendation}, and what assumptions drive that recommendation?`,
                      )
                    }
                  >
                    Ask {item.label}
                  </button>
                ))}
                <button
                  onClick={() =>
                    setAssistantInput(
                      "Challenge my model. What assumptions are weak, what is missing, and what would make this scenario more realistic?",
                    )
                  }
                >
                  Challenge Model
                </button>
              </div>
              <div className="chat-log">
                {assistantHistory.length ? (
                  assistantHistory.map((message, index) => (
                    <div key={`${message.at}-${index}`} className={`chat-message ${message.role}`}>
                      <span>{message.role}</span>
                      <p>{message.content}</p>
                    </div>
                  ))
                ) : (
                  <div className="chat-message system">
                    <span>system</span>
                    <p>Ask why an engine recommends something, or request an edit like “make bankruptcy more likely.”</p>
                  </div>
                )}
              </div>
              <div className="assistant-input-row">
                <textarea
                  value={assistantInput}
                  onChange={(event) => setAssistantInput(event.target.value)}
                  placeholder="Ask a question or request a scenario change..."
                />
                <button onClick={askAssistant} disabled={assistantBusy}>
                  {assistantBusy ? "Thinking" : "Send"}
                </button>
              </div>
            </div>

            <div className="proposal-column">
              <div className="proposal-card">
                <div className="heading compact">
                  <span>Patch Preview</span>
                  <strong>{pendingProposal ? pendingProposal.response_type : "None"}</strong>
                </div>
                {pendingProposal ? (
                  <>
                    <div className="patch-target">
                      <span>Target</span>
                      <strong>{pendingProposal.proposed_scenario ? "World model + projection" : "MDP projection"}</strong>
                    </div>
                    <h3>Plain-English Changes</h3>
                    <ul>
                      {pendingProposal.changes?.map((change) => <li key={change}>{change}</li>)}
                    </ul>
                    <h3>Before / After</h3>
                    <table>
                      <thead>
                        <tr>
                          <th>Path</th>
                          <th>Before</th>
                          <th>After</th>
                        </tr>
                      </thead>
                      <tbody>
                        {pendingProposal.patch?.map((item, index) => (
                          <tr key={`${item.path}-${index}`}>
                            <td>{item.path}</td>
                            <td>{JSON.stringify(item.before)}</td>
                            <td>{JSON.stringify(item.after)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                    <h3>JSON Patch</h3>
                    <pre>{JSON.stringify(pendingProposal.patch, null, 2)}</pre>
                    <div className="proposal-actions">
                      <button onClick={acceptProposal}>Accept Patch</button>
                      <button onClick={() => setPendingProposal(null)}>Reject</button>
                    </div>
                  </>
                ) : (
                  <p className="draft-note">Patch proposals appear here for preview before they can change the scenario.</p>
                )}
              </div>

              <div className="restore-card">
                <div className="heading compact">
                  <span>Restore Points</span>
                  <strong>{restorePoints.length}</strong>
                </div>
                {restorePoints.length ? (
                  restorePoints.map((point) => (
                    <button key={point.id} onClick={() => restoreModel(point)}>
                      {point.label}
                    </button>
                  ))
                ) : (
                  <p className="draft-note">Accepting an AI patch will create the first restore point.</p>
                )}
              </div>
            </div>
          </div>
        </div>
      </section>

      <section className="bottom">
        <div className="panel wide">
          <div className="heading">
            <span>Advanced Controls: Transition Editor</span>
            <button onClick={addTransition}>Add transition</button>
          </div>
          <table>
            <thead>
              <tr>
                <th>To</th>
                <th>Chance</th>
                <th>Immediate effect</th>
                <th></th>
              </tr>
            </thead>
            <tbody>
              {selectedTransitions.map((transition, index) => (
                <tr key={`${transition.to}-${index}`}>
                  <td>
                    <select value={transition.to} onChange={(event) => updateTransition(index, "to", event.target.value)}>
                      {model.states.map((state) => (
                        <option key={state.id} value={state.id}>
                          {state.label}
                        </option>
                      ))}
                    </select>
                  </td>
                  <td>
                    <input
                      type="number"
                      step="0.05"
                      value={transition.probability}
                      onChange={(event) => updateTransition(index, "probability", event.target.value)}
                    />
                  </td>
                  <td>
                    <input
                      type="number"
                      step="1"
                      value={transition.reward}
                      onChange={(event) => updateTransition(index, "reward", event.target.value)}
                    />
                  </td>
                  <td>
                    <button onClick={() => removeTransition(index)}>Remove</button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <div className="panel">
          <div className="heading">
            <span>Natural Language Scenario Builder</span>
            <div className="draft-actions">
              <button className="secondary-button" disabled>
                {draft.active ? `Wait ${formatElapsed(draft.elapsed)}` : draft.error ? "Retry" : draft.step >= 0 ? "Done" : "Idle"}
              </button>
              <button onClick={generateWithLlama} disabled={draft.active}>
                {draft.active ? "Generating" : "Generate"}
              </button>
              <button className="secondary-button" onClick={() => setLlamaPrompt("")} disabled={draft.active}>
                Clear
              </button>
            </div>
          </div>
          <textarea
            value={llamaPrompt}
            onChange={(event) => setLlamaPrompt(event.target.value)}
            placeholder="Describe the real-world system to model. Example: A large city power grid balancing demand, generation, storage, outages, costs, and reliability."
          />
          <div className="draft-monitor" aria-live="polite">
            <div className="draft-project">
              <span>Project</span>
              <strong>{draft.project}</strong>
            </div>
            <div className="draft-timer">
              <span>Elapsed</span>
              <strong>{formatElapsed(draft.elapsed)}</strong>
            </div>
            <div className="progress-track" aria-label="Draft progress">
              <div className={`progress-fill${draft.error ? " error" : ""}`} style={{ width: `${progress}%` }} />
            </div>
            <ol className="status-list">
              {draft.error ? (
                <li className="error">{draft.error}</li>
              ) : draft.step >= 0 ? (
                draftSteps.map((step, index) => (
                  <li key={step} className={index < draft.step || (!draft.active && draft.step === draftSteps.length - 1) ? "done" : index === draft.step ? "active" : ""}>
                    {step}
                  </li>
                ))
              ) : (
                <li className="done">Ready for a prompt.</li>
              )}
            </ol>
          </div>
          <p className={draft.error ? "draft-note error" : "draft-note"}>{draft.note}</p>
          <div className="comparison-table">
            <div className="heading compact">
              <span>Perspectives</span>
              <strong>{engines.length} plugins</strong>
            </div>
            <table>
              <thead>
                <tr>
                  <th>Engine</th>
                  <th>Recommendation</th>
                  <th>Confidence</th>
                </tr>
              </thead>
              <tbody>
                  {analysis?.results.map((item) => (
                  <tr key={item.engine}>
                    <td>{item.label}</td>
                    <td>{item.recommendation}</td>
                    <td>{Math.round(item.confidence * 100)}%</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </section>
    </main>
  );
}

createRoot(document.getElementById("root")).render(<App />);

"use client";

import { useMemo, useState } from "react";
import {
  explainState,
  presets,
  validateMDP,
  valueIteration,
  type MDPModel,
  type Transition,
} from "./lib/mdp";

const clone = (model: MDPModel): MDPModel => JSON.parse(JSON.stringify(model));
const idFrom = (text: string) =>
  text
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/(^-|-$)/g, "")
    .slice(0, 32);

export default function Home() {
  const [mdp, setMdp] = useState<MDPModel>(() => clone(presets[0]));
  const [selectedState, setSelectedState] = useState(mdp.states[0].id);
  const [selectedAction, setSelectedAction] = useState(mdp.actions[0].id);
  const [stateName, setStateName] = useState("");
  const [actionName, setActionName] = useState("");
  const [prompt, setPrompt] = useState("Create an MDP for a medieval city managing famine and unrest.");
  const [aiNote, setAiNote] = useState("");

  const result = useMemo(() => valueIteration(mdp), [mdp]);
  const issues = useMemo(() => validateMDP(mdp), [mdp]);
  const explanation = useMemo(() => explainState(mdp, result, selectedState), [mdp, result, selectedState]);
  const selectedTransitions = mdp.transitions.filter(
    (transition) => transition.from === selectedState && transition.action === selectedAction,
  );
  const selectedActionLabel = mdp.actions.find((action) => action.id === selectedAction)?.label ?? selectedAction;

  function loadModel(model: MDPModel) {
    const next = clone(model);
    setMdp(next);
    setSelectedState(next.states[0]?.id ?? "");
    setSelectedAction(next.actions[0]?.id ?? "");
  }

  function addState(x = 160 + mdp.states.length * 74, y = 170) {
    const label = stateName.trim() || `State ${mdp.states.length + 1}`;
    const id = idFrom(label) || `state-${mdp.states.length + 1}`;
    if (mdp.states.some((state) => state.id === id)) return;
    setMdp({
      ...mdp,
      states: [...mdp.states, { id, label, x, y }],
    });
    setSelectedState(id);
    setStateName("");
  }

  function addAction() {
    const label = actionName.trim() || `Action ${mdp.actions.length + 1}`;
    const id = idFrom(label) || `action-${mdp.actions.length + 1}`;
    if (mdp.actions.some((action) => action.id === id)) return;
    setMdp({ ...mdp, actions: [...mdp.actions, { id, label }] });
    setSelectedAction(id);
    setActionName("");
  }

  function updateTransition(index: number, patch: Partial<Transition>) {
    const matches = mdp.transitions
      .map((transition, transitionIndex) => ({ transition, transitionIndex }))
      .filter(({ transition }) => transition.from === selectedState && transition.action === selectedAction);
    const target = matches[index]?.transitionIndex;
    if (target === undefined) return;
    const transitions = mdp.transitions.map((transition, transitionIndex) =>
      transitionIndex === target ? { ...transition, ...patch } : transition,
    );
    setMdp({ ...mdp, transitions });
  }

  function addTransition() {
    const to = mdp.states[0]?.id;
    if (!selectedState || !selectedAction || !to) return;
    setMdp({
      ...mdp,
      transitions: [
        ...mdp.transitions,
        { from: selectedState, action: selectedAction, to, probability: 1, reward: 0 },
      ],
    });
  }

  function removeTransition(index: number) {
    let seen = -1;
    setMdp({
      ...mdp,
      transitions: mdp.transitions.filter((transition) => {
        if (transition.from === selectedState && transition.action === selectedAction) seen += 1;
        return seen !== index;
      }),
    });
  }

  async function askLlama() {
    setAiNote("Asking the Llama adapter for a structured MDP...");
    const response = await fetch("/api/llama", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ prompt }),
    });
    const data = await response.json();
    if (!response.ok) {
      setAiNote(data.error ?? "The Llama adapter could not generate a model.");
      return;
    }
    loadModel(data.model);
    setAiNote(data.note ?? "Loaded a Llama-drafted MDP. The deterministic solver handled the policy.");
  }

  return (
    <main className="lab-shell">
      <section className="hero-band">
        <div>
          <p className="eyebrow">DBTS spine object: MDPModel</p>
          <h1>Xybernetex MDP Lab</h1>
          <p>
            Build stochastic decision models, solve them deterministically, and use Llama only as a
            scenario-writing assistant around the math.
          </p>
        </div>
        <div className="hero-controls" aria-label="Scenario presets">
          {presets.map((preset) => (
            <button key={preset.id} onClick={() => loadModel(preset)}>
              {preset.title}
            </button>
          ))}
        </div>
      </section>

      <section className="workbench">
        <aside className="panel">
          <div className="panel-heading">
            <span>Model</span>
            <strong>{mdp.title}</strong>
          </div>
          <label>
            Discount factor
            <input
              type="range"
              min="0"
              max="0.99"
              step="0.01"
              value={mdp.discount}
              onChange={(event) => setMdp({ ...mdp, discount: Number(event.target.value) })}
            />
            <output>{mdp.discount.toFixed(2)}</output>
          </label>
          <label>
            Add state
            <div className="inline-row">
              <input value={stateName} onChange={(event) => setStateName(event.target.value)} placeholder="Reservoir Low" />
              <button onClick={() => addState()}>+</button>
            </div>
          </label>
          <label>
            Add action
            <div className="inline-row">
              <input value={actionName} onChange={(event) => setActionName(event.target.value)} placeholder="Resupply" />
              <button onClick={addAction}>+</button>
            </div>
          </label>
          <label>
            Selected state
            <select value={selectedState} onChange={(event) => setSelectedState(event.target.value)}>
              {mdp.states.map((state) => (
                <option key={state.id} value={state.id}>
                  {state.label}
                </option>
              ))}
            </select>
          </label>
          <label>
            Selected action
            <select value={selectedAction} onChange={(event) => setSelectedAction(event.target.value)}>
              {mdp.actions.map((action) => (
                <option key={action.id} value={action.id}>
                  {action.label}
                </option>
              ))}
            </select>
          </label>
          <div className="issue-list">
            {issues.length === 0 ? (
              <p>All structural invariants pass.</p>
            ) : (
              issues.map((issue) => <p key={issue.message}>{issue.message}</p>)
            )}
          </div>
        </aside>

        <section className="graph-panel" aria-label="MDP graph editor">
          <svg
            viewBox="0 0 720 330"
            role="img"
            onDoubleClick={(event) => {
              const rect = event.currentTarget.getBoundingClientRect();
              addState(((event.clientX - rect.left) / rect.width) * 720, ((event.clientY - rect.top) / rect.height) * 330);
            }}
          >
            <defs>
              <marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                <path d="M 0 0 L 10 5 L 0 10 z" />
              </marker>
            </defs>
            {mdp.transitions
              .filter((transition) => transition.action === selectedAction)
              .map((transition, index) => {
                const from = mdp.states.find((state) => state.id === transition.from);
                const to = mdp.states.find((state) => state.id === transition.to);
                if (!from || !to) return null;
                return (
                  <g key={`${transition.from}-${transition.to}-${index}`} className="edge">
                    <line x1={from.x} y1={from.y} x2={to.x} y2={to.y} />
                    <text x={(from.x + to.x) / 2} y={(from.y + to.y) / 2 - 8}>
                      {transition.probability} / {transition.reward}
                    </text>
                  </g>
                );
              })}
            {mdp.states.map((state) => (
              <g
                key={state.id}
                className={state.id === selectedState ? "node active" : "node"}
                onClick={() => setSelectedState(state.id)}
              >
                <circle cx={state.x} cy={state.y} r="43" />
                <text x={state.x} y={state.y - 4}>{state.label}</text>
                <text x={state.x} y={state.y + 16}>V {result.values[state.id]}</text>
              </g>
            ))}
          </svg>
          <p className="canvas-note">Double-click the canvas to add a state. Edges show probability / reward for {selectedActionLabel}.</p>
        </section>

        <aside className="panel debug-panel">
          <div className="panel-heading">
            <span>Debugger</span>
            <strong>{explanation.state}</strong>
          </div>
          <div className="metric-grid">
            <div><span>Best action</span><strong>{explanation.action}</strong></div>
            <div><span>Value</span><strong>{explanation.value}</strong></div>
            <div><span>Iterations</span><strong>{result.iterations}</strong></div>
            <div><span>Bellman error</span><strong>{result.bellmanError}</strong></div>
          </div>
          <table>
            <thead>
              <tr><th>Action</th><th>Q</th></tr>
            </thead>
            <tbody>
              {Object.entries(explanation.qValues).map(([actionId, value]) => (
                <tr key={actionId}><td>{mdp.actions.find((action) => action.id === actionId)?.label}</td><td>{value}</td></tr>
              ))}
            </tbody>
          </table>
          <div className="why-box">
            {explanation.rows.map((row) => (
              <p key={`${row.target}-${row.reward}`}>
                {row.probability * 100}% to {row.target}: reward {row.reward}, future value {row.futureValue}, contribution {row.contribution}
              </p>
            ))}
          </div>
        </aside>
      </section>

      <section className="lower-grid">
        <div className="editor-surface">
          <div className="section-heading">
            <h2>Transition Editor</h2>
            <button onClick={addTransition}>Add transition</button>
          </div>
          <table>
            <thead>
              <tr><th>To</th><th>Probability</th><th>Reward</th><th></th></tr>
            </thead>
            <tbody>
              {selectedTransitions.map((transition, index) => (
                <tr key={`${transition.to}-${index}`}>
                  <td>
                    <select value={transition.to} onChange={(event) => updateTransition(index, { to: event.target.value })}>
                      {mdp.states.map((state) => <option key={state.id} value={state.id}>{state.label}</option>)}
                    </select>
                  </td>
                  <td><input type="number" step="0.05" value={transition.probability} onChange={(event) => updateTransition(index, { probability: Number(event.target.value) })} /></td>
                  <td><input type="number" step="1" value={transition.reward} onChange={(event) => updateTransition(index, { reward: Number(event.target.value) })} /></td>
                  <td><button onClick={() => removeTransition(index)}>Remove</button></td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <div className="ai-surface">
          <div className="section-heading">
            <h2>Llama Scenario Drafting</h2>
            <button onClick={askLlama}>Generate</button>
          </div>
          <textarea value={prompt} onChange={(event) => setPrompt(event.target.value)} />
          <p>{aiNote || "Set CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN to use Workers AI. Without them, the adapter returns a local structured draft."}</p>
        </div>
      </section>
    </main>
  );
}

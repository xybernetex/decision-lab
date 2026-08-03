from __future__ import annotations

from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from mdp_lab.core.model import MDPModel
from mdp_lab.core.projection import ProjectionReport, apply_projection_builder
from mdp_lab.core.scenario import ScenarioModel, scenario_from_mdp
from mdp_lab.core.solvers import explain_state, policy_iteration, value_iteration
from mdp_lab.core.validation import validate_mdp
from mdp_lab.engines import analyze_with_registry, list_engine_manifests
from mdp_lab.llm.cloudflare import CloudflareLlamaAdapter
from mdp_lab.storage.repository import ScenarioRepository

ROOT = Path(__file__).resolve().parents[2]
STATIC_ROOT = ROOT / "static"
SCENARIO_ROOT = ROOT / "scenarios"

app = FastAPI(title="Xybernetex Decision Lab", version="0.2.0")
repository = ScenarioRepository(SCENARIO_ROOT)
llama = CloudflareLlamaAdapter()


class SolveRequest(BaseModel):
    model: MDPModel
    algorithm: Literal["value_iteration", "policy_iteration"] = "value_iteration"
    tolerance: float = Field(default=0.0001, gt=0)
    max_iterations: int = Field(default=500, ge=1, le=10000)


class ExplainRequest(SolveRequest):
    state_id: str


class LlamaRequest(BaseModel):
    prompt: str = Field(min_length=1)


class AssistantRequest(BaseModel):
    prompt: str = Field(min_length=1)
    model: MDPModel
    scenario: ScenarioModel | None = None
    analysis: dict | None = None
    history: list[dict] = Field(default_factory=list)
    mode: Literal["explain", "critique", "suggest", "patch"] = "explain"
    context: dict = Field(default_factory=dict)


class AnalyzeRequest(BaseModel):
    model: MDPModel | None = None
    scenario: ScenarioModel | None = None
    engines: list[str] | None = None
    context: dict = Field(default_factory=dict)


class ProjectionRequest(BaseModel):
    scenario: ScenarioModel


def build_model_context(model: MDPModel, context: dict | None = None) -> dict:
    context = context or {}
    selected_state = context.get("selected_state") or model.states[0].id
    selected_action = context.get("selected_action") or model.actions[0].id
    result = value_iteration(model)
    transitions = [
        transition.model_dump(by_alias=True)
        for transition in model.transitions
        if transition.from_state == selected_state and transition.action == selected_action
    ]
    issues = validate_mdp(model)
    missing = [issue.message for issue in issues if "has no transitions" in issue.message]
    probabilities = [issue.message for issue in issues if "probabilities sum" in issue.message]
    outgoing_states = {transition.from_state for transition in model.transitions}
    dead_ends = [state.label for state in model.states if state.id not in outgoing_states]

    return {
        "selected_state": selected_state,
        "selected_state_label": model.state_label(selected_state),
        "selected_action": selected_action,
        "selected_action_label": model.action_label(selected_action),
        "selected_transitions": transitions,
        "selected_q_values": result.q_values.get(selected_state, {}),
        "selected_state_value": result.values.get(selected_state),
        "selected_best_action": model.action_label(result.policy.get(selected_state, "")),
        "global_best_state": model.state_label(max(result.values, key=result.values.get)),
        "global_best_state_value": max(result.values.values()),
        "warnings_grouped": {
            "missing_transitions": {"count": len(missing), "details": missing},
            "probability_warnings": {"count": len(probabilities), "details": probabilities},
            "dead_end_states": {"count": len(dead_ends), "details": dead_ends},
        },
    }


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_ROOT / "index.html")


app.mount("/static", StaticFiles(directory=STATIC_ROOT), name="static")


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/engines")
def list_engines():
    return list_engine_manifests()


@app.post("/api/scenario/from-mdp")
def project_mdp_to_scenario(model: MDPModel) -> ScenarioModel:
    return scenario_from_mdp(model)


@app.post("/api/projection/build")
def build_projection(request: ProjectionRequest):
    scenario, report = apply_projection_builder(request.scenario)
    return {"scenario": scenario, "projection": report}


@app.get("/api/scenarios")
def list_scenarios() -> list[dict[str, str]]:
    return repository.list()


@app.get("/api/scenarios/{scenario_id}")
def get_scenario(scenario_id: str) -> MDPModel:
    try:
        return repository.load(scenario_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Scenario not found.") from exc


@app.post("/api/scenarios")
def save_scenario(model: MDPModel) -> MDPModel:
    issues = validate_mdp(model)
    if any(issue.severity == "error" for issue in issues):
        raise HTTPException(status_code=422, detail=[issue.__dict__ for issue in issues])
    return repository.save(model)


@app.post("/api/validate")
def validate(model: MDPModel) -> list[dict[str, str]]:
    return [issue.__dict__ for issue in validate_mdp(model)]


@app.post("/api/solve")
def solve(request: SolveRequest):
    if request.algorithm == "policy_iteration":
        return policy_iteration(request.model, request.tolerance, request.max_iterations)
    return value_iteration(request.model, request.tolerance, request.max_iterations)


@app.post("/api/explain")
def explain(request: ExplainRequest):
    state_ids = {state.id for state in request.model.states}
    if request.state_id not in state_ids:
        raise HTTPException(status_code=404, detail="State not found.")
    result = (
        policy_iteration(request.model, request.tolerance, request.max_iterations)
        if request.algorithm == "policy_iteration"
        else value_iteration(request.model, request.tolerance, request.max_iterations)
    )
    return explain_state(request.model, result, request.state_id)


@app.post("/api/analyze")
def analyze(request: AnalyzeRequest):
    scenario = request.scenario or (scenario_from_mdp(request.model) if request.model else None)
    if scenario is None:
        raise HTTPException(status_code=422, detail="Provide either scenario or model.")
    projection_report: ProjectionReport | None = None
    if request.scenario is not None and (
        scenario.actors
        or scenario.resources
        or scenario.processes
        or scenario.variables
        or scenario.events
        or scenario.decisions
        or scenario.risks
        or scenario.objectives
        or scenario.constraints
    ):
        scenario, projection_report = apply_projection_builder(scenario)
    context = build_model_context(scenario.mdp, request.context) if scenario.mdp else request.context
    if projection_report is not None:
        context["projection"] = projection_report.model_dump()

    return {
        "scenario": scenario,
        "context": context,
        "projection": projection_report,
        "results": analyze_with_registry(scenario, request.engines, context),
    }


@app.post("/api/llm/generate")
async def generate_with_llama(request: LlamaRequest):
    try:
        scenario, note = await llama.generate(request.prompt)
    except Exception as exc:
        detail = str(exc) or repr(exc)
        raise HTTPException(status_code=502, detail=f"{type(exc).__name__}: {detail}") from exc
    model = scenario.mdp
    if model is None:
        raise HTTPException(status_code=502, detail="Generated scenario did not include an MDP projection.")
    return {
        "model": model,
        "scenario": scenario,
        "note": note,
        "issues": [issue.__dict__ for issue in validate_mdp(model)],
    }


@app.post("/api/llm/assist")
async def assist_with_llama(request: AssistantRequest):
    try:
        backend_context = build_model_context(request.model, request.context)
        if request.analysis:
            backend_context["engine_results"] = request.analysis.get("results", [])
        scenario = request.scenario or scenario_from_mdp(request.model)
        return await llama.assist(
            prompt=request.prompt,
            model=request.model,
            scenario=scenario,
            analysis=request.analysis,
            history=request.history,
            mode=request.mode,
            context=backend_context,
        )
    except Exception as exc:
        detail = str(exc) or repr(exc)
        raise HTTPException(status_code=502, detail=f"{type(exc).__name__}: {detail}") from exc

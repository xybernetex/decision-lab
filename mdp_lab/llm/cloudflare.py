from __future__ import annotations

import json
import os
from pathlib import Path
from collections import defaultdict

import httpx
from dotenv import load_dotenv

from mdp_lab.core.model import MDPModel
from mdp_lab.core.projection import apply_projection_builder
from mdp_lab.core.scenario import ScenarioModel, ScenarioProcess, ScenarioRelationship, ScenarioVariable, WorldItem, scenario_from_mdp
from mdp_lab.core.validation import validate_mdp
from mdp_lab.engines.scenario_critic import ScenarioCriticEngine

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = "@cf/meta/llama-3.3-70b-instruct-fp8-fast"
MIN_GENERATED_SCENARIO_HEALTH = 0

load_dotenv(PROJECT_ROOT / ".env")

FALLBACK_MODEL = MDPModel.model_validate(
    {
        "id": "llama-draft",
        "title": "Llama Draft Scenario",
        "discount": 0.9,
        "states": [
            {"id": "stable", "label": "Stable", "x": 120, "y": 140},
            {"id": "strained", "label": "Strained", "x": 360, "y": 90},
            {"id": "crisis", "label": "Crisis", "x": 360, "y": 230},
            {"id": "repaired", "label": "Repaired", "x": 590, "y": 160},
        ],
        "actions": [
            {"id": "observe", "label": "Observe"},
            {"id": "intervene", "label": "Intervene"},
        ],
        "transitions": [
            {"from": "stable", "action": "observe", "to": "stable", "probability": 0.75, "reward": 4},
            {"from": "stable", "action": "observe", "to": "strained", "probability": 0.25, "reward": 0},
            {"from": "stable", "action": "intervene", "to": "repaired", "probability": 1, "reward": 2},
            {"from": "strained", "action": "observe", "to": "crisis", "probability": 0.55, "reward": -6},
            {"from": "strained", "action": "observe", "to": "strained", "probability": 0.45, "reward": -2},
            {"from": "strained", "action": "intervene", "to": "repaired", "probability": 0.7, "reward": 3},
            {"from": "strained", "action": "intervene", "to": "strained", "probability": 0.3, "reward": -1},
            {"from": "crisis", "action": "observe", "to": "crisis", "probability": 0.8, "reward": -9},
            {"from": "crisis", "action": "observe", "to": "strained", "probability": 0.2, "reward": -4},
            {"from": "crisis", "action": "intervene", "to": "repaired", "probability": 0.55, "reward": 1},
            {"from": "crisis", "action": "intervene", "to": "crisis", "probability": 0.45, "reward": -5},
            {"from": "repaired", "action": "observe", "to": "stable", "probability": 0.65, "reward": 5},
            {"from": "repaired", "action": "observe", "to": "repaired", "probability": 0.35, "reward": 2},
            {"from": "repaired", "action": "intervene", "to": "stable", "probability": 0.8, "reward": 4},
            {"from": "repaired", "action": "intervene", "to": "repaired", "probability": 0.2, "reward": 1},
        ],
    }
)
FALLBACK_SCENARIO = scenario_from_mdp(FALLBACK_MODEL, "Local fallback world scenario.")


class CloudflareLlamaAdapter:
    def __init__(
        self,
        account_id: str | None = None,
        api_token: str | None = None,
        model: str | None = None,
    ) -> None:
        self.account_id = account_id or os.getenv("CLOUDFLARE_ACCOUNT_ID")
        self.api_token = api_token or os.getenv("CLOUDFLARE_API_TOKEN")
        self.model = model or os.getenv("CLOUDFLARE_AI_MODEL", DEFAULT_MODEL)

    async def generate(self, prompt: str) -> tuple[ScenarioModel, str | None]:
        if not self.account_id or not self.api_token:
            return FALLBACK_SCENARIO, "Cloudflare credentials are not configured; returned a local valid draft."

        note = None
        try:
            scenario = await self._generate_scenario_from_prompt(self._prompt(prompt), timeout=120)
        except ValueError as exc:
            scenario = await self._generate_scenario_from_prompt(
                self._strict_retry_prompt(prompt, str(exc)),
                timeout=120,
            )
            note = "The first model response was malformed JSON, so the backend retried with a stricter compact scenario prompt."
        scenario = self._complete_causal_graph(scenario)
        scenario, _report = apply_projection_builder(scenario)
        quality_errors = self._scenario_quality_errors(scenario)
        health = ScenarioCriticEngine().analyze(scenario).metrics.get("quality_score", 0)
        if health < MIN_GENERATED_SCENARIO_HEALTH:
            raise ValueError("Generated scenario was incomplete: " + "; ".join(quality_errors))
        if quality_errors:
            note = "The backend completed missing causal links automatically. Review Scenario Health before trusting recommendations."
        return scenario, note

    async def _generate_scenario_from_prompt(self, prompt: str, timeout: int = 120) -> ScenarioModel:
        url = f"https://api.cloudflare.com/client/v4/accounts/{self.account_id}/ai/run/{self.model}"
        payload = {
            "messages": [
                {"role": "system", "content": "Return valid JSON only. No markdown."},
                {"role": "user", "content": prompt},
            ],
            "max_tokens": 6144,
            "temperature": 0.2,
        }

        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.post(
                url,
                headers={"Authorization": f"Bearer {self.api_token}"},
                json=payload,
            )
            response.raise_for_status()

        data = response.json()
        text = self._response_text(data)
        scenario = self._parse_scenario(self._extract_json(text))
        scenario = self._normalize_projection_probabilities(scenario)
        model = scenario.mdp
        if model is None:
            raise ValueError("Generated scenario did not include an MDP projection.")
        errors = [issue.message for issue in validate_mdp(model) if issue.severity == "error"]
        if errors:
            raise ValueError("; ".join(errors))
        return scenario

    def _normalize_projection_probabilities(self, scenario: ScenarioModel) -> ScenarioModel:
        scenario = scenario.model_copy(deep=True)
        if scenario.mdp is None:
            return scenario

        groups = defaultdict(list)
        for transition in scenario.mdp.transitions:
            groups[(transition.from_state, transition.action)].append(transition)

        for transitions in groups.values():
            total = sum(transition.probability for transition in transitions)
            if total <= 0:
                equal_probability = round(1 / len(transitions), 6)
                for transition in transitions:
                    transition.probability = equal_probability
                transitions[-1].probability += round(1 - sum(item.probability for item in transitions), 6)
                continue
            if abs(total - 1.0) <= 0.001:
                continue
            running = 0.0
            for transition in transitions[:-1]:
                transition.probability = round(transition.probability / total, 6)
                running += transition.probability
            transitions[-1].probability = round(max(0, 1 - running), 6)

        scenario.mdp_projection = scenario.mdp
        return scenario

    def _scenario_quality_errors(self, scenario: ScenarioModel) -> list[str]:
        result = ScenarioCriticEngine().analyze(scenario)
        metrics = result.metrics
        errors = []
        if metrics.get("quality_score", 0) < MIN_GENERATED_SCENARIO_HEALTH:
            errors.append(f"scenario health is {metrics.get('quality_score')}%, below {MIN_GENERATED_SCENARIO_HEALTH}%")
        if metrics.get("disconnected_world_nodes", 0):
            errors.append(f"{metrics['disconnected_world_nodes']} disconnected world nodes")
        if metrics.get("events_without_effects", 0):
            errors.append(f"{metrics['events_without_effects']} events without effects")
        if metrics.get("decisions_without_effects", 0):
            errors.append(f"{metrics['decisions_without_effects']} decisions without effects")
        if metrics.get("objectives_without_inputs", 0):
            errors.append(f"{metrics['objectives_without_inputs']} objectives without inputs")
        if metrics.get("generic_relationships", 0):
            errors.append(f"{metrics['generic_relationships']} generic relationships")
        if metrics.get("probability_warnings", 0):
            errors.append(f"{metrics['probability_warnings']} probability warnings")
        return errors

    def _complete_causal_graph(self, scenario: ScenarioModel) -> ScenarioModel:
        scenario = scenario.model_copy(deep=True)
        scenario = self._ensure_world_language(scenario)
        relationships = list(scenario.relationships)
        existing = {(relationship.source, relationship.target) for relationship in relationships}

        for index, relationship in enumerate(relationships):
            if relationship.label.strip().lower() in {"affects", "impacts", "influences", "relates to", "connected to"}:
                relationships[index] = relationship.model_copy(update={"label": "increases"})

        def first(items: list[WorldItem]) -> WorldItem | None:
            return items[0] if items else None

        def has_incoming(item: WorldItem) -> bool:
            return any(relationship.target == item.id for relationship in relationships)

        def has_outgoing(item: WorldItem) -> bool:
            return any(relationship.source == item.id for relationship in relationships)

        def is_connected(item: WorldItem) -> bool:
            return has_incoming(item) or has_outgoing(item)

        def add(source: WorldItem | None, target: WorldItem | None, label: str, description: str) -> None:
            if source is None or target is None or source.id == target.id or (source.id, target.id) in existing:
                return
            relationships.append(
                ScenarioRelationship(
                    source=source.id,
                    target=target.id,
                    label=label,
                    description=description,
                )
            )
            existing.add((source.id, target.id))

        primary_risk = first(scenario.risks)
        primary_objective = first(scenario.objectives)
        primary_decision = first(scenario.decisions)
        primary_resource = first(scenario.resources)
        primary_process = first(scenario.processes)
        primary_variable = first(scenario.variables)

        for event in scenario.events:
            if not has_outgoing(event):
                add(event, primary_variable or primary_risk or primary_resource or primary_objective, "increases", f"{event.label} changes a central operating variable.")

        for decision in scenario.decisions:
            if not has_outgoing(decision):
                add(decision, primary_variable or primary_risk or primary_objective or primary_resource, "decreases", f"{decision.label} changes a central operating variable.")

        for objective in scenario.objectives:
            if not has_incoming(objective):
                add(primary_variable or primary_decision or primary_resource, objective, "protects", f"This upstream lever supports {objective.label}.")

        for resource in scenario.resources:
            if not is_connected(resource):
                add(resource, primary_process or primary_variable or primary_risk or primary_objective, "enables", f"{resource.label} enables an operating process or variable.")

        for process in scenario.processes:
            if not has_outgoing(process):
                add(process, primary_variable or primary_objective or primary_risk, "changes", f"{process.label} transforms important system variables over time.")

        for variable in scenario.variables:
            if not has_outgoing(variable):
                add(variable, primary_risk or primary_objective, "changes", f"{variable.label} drives downstream risk or objective outcomes.")

        for risk in scenario.risks:
            if not is_connected(risk):
                add(risk, primary_objective, "decreases", f"{risk.label} works against the objective.")

        for actor in scenario.actors:
            if not is_connected(actor):
                add(actor, primary_decision, "enables", f"{actor.label} can initiate or support this decision.")

        for constraint in scenario.constraints:
            if not is_connected(constraint):
                add(constraint, primary_decision or primary_resource, "constrains", f"{constraint.label} limits this operational lever.")

        scenario.relationships = relationships
        return scenario

    def _ensure_world_language(self, scenario: ScenarioModel) -> ScenarioModel:
        scenario = scenario.model_copy(deep=True)
        if not scenario.processes:
            process_labels = []
            if scenario.resources:
                process_labels.append(f"{scenario.resources[0].label} Management")
            if scenario.decisions:
                process_labels.append("Decision Response")
            if scenario.events:
                process_labels.append("External Pressure Handling")
            scenario.processes = [
                ScenarioProcess(
                    id=self._slug(label),
                    label=label,
                    description=f"Process that transforms system variables through {label.lower()}.",
                    cadence="per decision cycle",
                )
                for label in (process_labels or ["System Operation"])
            ][:3]
        if not scenario.variables:
            variable_labels = []
            if scenario.resources:
                variable_labels.append(f"{scenario.resources[0].label} Level")
            if scenario.risks:
                variable_labels.append(f"{scenario.risks[0].label} Likelihood")
            if scenario.objectives:
                variable_labels.append(f"{scenario.objectives[0].label} Performance")
            if scenario.events:
                variable_labels.append(f"{scenario.events[0].label} Pressure")
            scenario.variables = [
                ScenarioVariable(
                    id=self._slug(label),
                    label=label,
                    description=f"Trackable variable used by the projection builder: {label}.",
                    status="inferred",
                )
                for label in (variable_labels or ["System Stress", "System Reliability"])
            ][:4]
        return scenario

    def _slug(self, value: str) -> str:
        return "-".join(part for part in "".join(char.lower() if char.isalnum() else " " for char in value).split() if part) or "item"

    async def assist(
        self,
        prompt: str,
        model: MDPModel,
        scenario: ScenarioModel | None = None,
        analysis: dict | None = None,
        history: list[dict] | None = None,
        mode: str = "explain",
        context: dict | None = None,
    ) -> dict:
        if not self.account_id or not self.api_token:
            return {
                "response_type": "answer",
                "answer": "Cloudflare credentials are not configured, so I can inspect the scenario but cannot propose model-authored edits.",
                "changes": [],
                "patch": [],
                "proposed_model": None,
                "proposed_scenario": None,
            }

        url = f"https://api.cloudflare.com/client/v4/accounts/{self.account_id}/ai/run/{self.model}"
        payload = {
            "messages": [
                {"role": "system", "content": "Return valid JSON only. No markdown."},
                {
                    "role": "user",
                    "content": self._assist_prompt(
                        prompt,
                        model,
                        scenario or scenario_from_mdp(model),
                        analysis or {},
                        history or [],
                        mode,
                        context or {},
                    ),
                },
            ],
            "max_tokens": 4096,
            "temperature": 0.15,
        }

        async with httpx.AsyncClient(timeout=45) as client:
            response = await client.post(
                url,
                headers={"Authorization": f"Bearer {self.api_token}"},
                json=payload,
            )
            response.raise_for_status()

        data = self._extract_json(self._response_text(response.json()))
        proposed_model = data.get("proposed_model")
        proposed_scenario = data.get("proposed_scenario")
        if proposed_scenario:
            parsed_scenario = ScenarioModel.model_validate(proposed_scenario)
            if parsed_scenario.mdp is None:
                raise ValueError("Proposed world scenario did not include a scenario projection.")
            errors = [issue.message for issue in validate_mdp(parsed_scenario.mdp) if issue.severity == "error"]
            if errors:
                raise ValueError("; ".join(errors))
            data["proposed_scenario"] = parsed_scenario.model_dump(by_alias=True)
            data["proposed_model"] = parsed_scenario.mdp.model_dump(by_alias=True)
            proposed_model = None
        if proposed_model:
            parsed_model = MDPModel.model_validate(proposed_model)
            errors = [issue.message for issue in validate_mdp(parsed_model) if issue.severity == "error"]
            if errors:
                raise ValueError("; ".join(errors))
            data["proposed_model"] = parsed_model.model_dump(by_alias=True)

        return {
            "response_type": data.get("response_type", "answer"),
            "answer": data.get("answer", ""),
            "changes": data.get("changes", []),
            "patch": data.get("patch", []),
            "proposed_model": data.get("proposed_model"),
            "proposed_scenario": data.get("proposed_scenario"),
        }

    def _response_text(self, data: dict) -> str:
        result = data.get("result", {})
        choices = result.get("choices") or []
        if choices:
            message = choices[0].get("message") or {}
            content = message.get("content")
            if isinstance(content, str):
                return content
        return result.get("response") or result.get("text") or ""

    def _prompt(self, user_prompt: str) -> str:
        return f"""
Create a compact practical world scenario as JSON only.
The scenario must represent the real-world system first, then include an
MDP projection for the current engines.
Only generate the scenario JSON. If the user asks to run engines, explain
recommendations, perform sensitivity analysis, or generate future patches,
ignore those instructions here because the application runs analysis after
the scenario is loaded.
Schema:
{{
  "id": "slug",
  "title": "Name",
  "description": "Plain English description",
  "domain": "healthcare|business|emergency|military|supply_chain|personal|general",
  "time_horizon": "hourly|monthly|multi-step",
  "actors": [{{"id":"slug","label":"Name","description":"..."}}],
  "resources": [{{"id":"slug","label":"Name","description":"..."}}],
  "processes": [{{"id":"slug","label":"Name","description":"...","cadence":"per hour|per day|per decision cycle","attributes":{{}}}}],
  "variables": [{{"id":"slug","label":"Name","description":"...","current":0,"unit":"%|MWh|people|dollars|index","status":"normal|strained|critical","attributes":{{}}}}],
  "decisions": [{{"id":"slug","label":"Name","description":"..."}}],
  "risks": [{{"id":"slug","label":"Name","description":"..."}}],
  "events": [{{"id":"slug","label":"Name","description":"..."}}],
  "constraints": [{{"id":"slug","label":"Name","description":"..."}}],
  "objectives": [{{"id":"slug","label":"Name","direction":"maximize|minimize|balance","weight":1}}],
  "assumptions": ["Assumption"],
  "relationships": [{{"source":"id","target":"id","label":"increases|decreases|constrains|enables|depletes|protects|damages|raises probability of|reduces probability of","description":"...","strength":0.7,"confidence":0.8}}],
  "mdp_projection": {{
    "id": "slug",
    "title": "Name",
    "discount": 0.9,
    "states": [{{"id": "slug", "label": "Situation Snapshot", "x": 120, "y": 140}}],
    "actions": [{{"id": "slug", "label": "Decision"}}],
    "transitions": [{{"from": "state_id", "action": "action_id", "to": "state_id", "probability": 0.7, "reward": 3}}]
  }}
}}
Rules:
- Prefer the user's requested domain over any examples or old text.
- Keep the scenario compact enough to be valid JSON.
- Include 3 to 5 actors, 4 to 6 resources, 3 to 5 risks, 3 to 5 events,
  3 to 5 decisions, 2 to 4 objectives, and 2 to 4 constraints where relevant.
- Include 3 to 5 variables such as demand, capacity, budget, reliability,
  morale, throughput, fuel level, grid stability, or public confidence.
- Include 2 to 4 processes that transform variables over time.
- Build a connected causal graph. Every event, resource, risk, decision, and
  objective must appear in at least one relationship.
- Prefer relationships that flow through variables and processes:
  actor/resource/event/decision -> process/variable -> risk/objective.
- Every event must affect at least one resource, risk, constraint, or objective.
- Every decision must affect at least one resource, risk, constraint, or objective.
- Every objective must have at least one incoming causal relationship.
- Avoid vague relationship labels like "affects"; use semantic causal labels
  such as increases, decreases, constrains, enables, depletes, protects,
  damages, raises probability of, or reduces probability of.
- MDP projection must have 3 to 6 states and 2 to 4 actions.
- Every relationship must include strength and confidence between 0 and 1.
- Relationship count should be 14 to 24.
- MDP probabilities for every included state-action pair must sum to 1.
- Prefer practical labels over abstract math labels.
User request: {user_prompt}
""".strip()

    def _strict_retry_prompt(self, original_prompt: str, error: str) -> str:
        return f"""
Return valid JSON only. Your previous response could not be parsed:
{error}

Create a compact World Scenario Model plus MDP projection for this user request:
{original_prompt}

Hard limits:
- No markdown.
- No explanations outside JSON.
- Do not include sensitivity analysis, engine reports, or future patches.
- Use at most 5 actors, 6 resources, 5 decisions, 5 events, 5 risks, 4 objectives, 4 constraints.
- Use 14 to 22 causal relationships.
- Include processes and variables. Variables should be the central causal layer.
- Use 4 to 6 MDP states and 2 to 4 MDP actions.
- Every MDP state/action pair you include must have probabilities summing to 1.
- Every event, resource, risk, decision, and objective must be connected by relationships.
- Use only semantic relationship labels: increases, decreases, constrains, enables, depletes, protects, damages, raises probability of, reduces probability of.

Required top-level keys:
id, title, description, domain, time_horizon, actors, resources, decisions,
processes, variables, risks, events, constraints, objectives, assumptions, relationships,
mdp_projection.
""".strip()

    def _parse_scenario(self, data: dict) -> ScenarioModel:
        if "mdp_projection" in data or "actors" in data or "resources" in data:
            return ScenarioModel.model_validate(data)
        model = MDPModel.model_validate(data)
        return scenario_from_mdp(model)

    def _assist_prompt(
        self,
        user_prompt: str,
        model: MDPModel,
        scenario: ScenarioModel,
        analysis: dict,
        history: list[dict],
        mode: str,
        context: dict,
    ) -> str:
        return f"""
You are the AI assistant inside Xybernetex Decision Lab.
Operate on the current scenario, but never directly mutate it.
You are scenario-aware: ground explanations in the actual states, actions,
transition probabilities, rewards, selected entity/action, Q-values, and engine
results provided below. Also inspect the world model: actors, resources,
decisions, risks, events, objectives, constraints, assumptions, and
processes, variables, relationships, and influence scores. Do not merely say "because the engines recommend it."

Current mode: {mode}

Mode jobs:
- explain: explain why recommendations occur using concrete probabilities,
  rewards, state values, Q-values, engine metrics, selected context, and
  relevant world-model causal chains.
- critique: challenge the world model's weak assumptions, missing actors,
  missing resources, missing risks/events, objective gaps, and brittle
  probabilities.
- suggest: suggest practical improvements without changing the model.
- patch: propose a structured patch against the world model first and complete
  proposed_scenario. Only use proposed_model alone if the user explicitly asks
  to edit the MDP projection.

Return JSON with this schema:
{{
  "response_type": "answer" | "patch",
  "answer": "Plain-English response for the user.",
  "changes": ["Plain-English proposed change"],
  "patch": [
    {{"op": "replace" | "add" | "remove", "path": "/transitions/0/reward", "before": 1, "after": 2}}
  ],
  "proposed_scenario": null OR a complete valid world scenario using the same schema as current_world_scenario,
  "proposed_model": null OR a complete valid MDP model using the same schema as current_model
}}

Rules:
- In explain, critique, and suggest modes, use response_type "answer" unless the
  user explicitly asks for an edit.
- In patch mode, use response_type "patch" and include a complete
  proposed_scenario unless the user is clearly only asking a question.
- World edits should update actors, resources, decisions, risks, events,
  processes, variables, objectives, constraints, relationships, assumptions, and the MDP projection
  when the edit changes engine inputs.
- Proposed probabilities for every state-action pair must sum to 1.
- Keep labels practical and readable.
- Do not invent hidden edits; list important edits in changes and patch.
- Mention specific model evidence whenever possible.
- Before explaining an engine recommendation, trace at least one relevant
  causal chain from event/resource/decision through process/variable to risk/objective when the
  world graph supports it.
- If an action is recommended mainly because other actions are under-modeled,
  say that plainly and cite missing transitions, disconnected nodes, sparse
  states, or zero-valued Q alternatives.
- Prefer causal language over math-first language. Use Q-values as evidence,
  not as the explanation itself.

Current model:
{model.model_dump_json(by_alias=True)}

Current world scenario:
{scenario.model_dump_json(by_alias=True)}

Current engine analysis:
{json.dumps(analysis)}

Focused UI context:
{json.dumps(context)}

Recent conversation:
{json.dumps(history[-8:])}

User message:
{user_prompt}
""".strip()

    def _extract_json(self, text: str) -> dict:
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise ValueError("The model did not return a JSON object.")
        return json.loads(text[start : end + 1])

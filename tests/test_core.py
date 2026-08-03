from mdp_lab.core.solvers import explain_state, policy_iteration, value_iteration
from mdp_lab.core.scenario import ScenarioModel, WorldItem, scenario_from_mdp
from mdp_lab.core.model import MDPModel
from mdp_lab.core.projection import apply_projection_builder
from mdp_lab.core.validation import validate_mdp
from mdp_lab.engines import analyze_with_registry, discover_engines
from mdp_lab.engines.monte_carlo import MonteCarloEngine
from mdp_lab.llm.cloudflare import CloudflareLlamaAdapter, DEFAULT_MODEL
from mdp_lab.storage.repository import ScenarioRepository


def test_wildfire_scenario_solves():
    model = ScenarioRepository(__import__("pathlib").Path("scenarios")).load("wildfire")

    issues = validate_mdp(model)
    errors = [issue for issue in issues if issue.severity == "error"]
    result = value_iteration(model)

    assert errors == []
    assert result.policy["spreading"] == "contain"
    assert result.iterations > 1
    assert result.bellman_error < 0.001


def test_policy_iteration_matches_value_iteration_policy():
    model = ScenarioRepository(__import__("pathlib").Path("scenarios")).load("kingdom")

    vi = value_iteration(model)
    pi = policy_iteration(model)

    assert pi.policy == vi.policy


def test_explanation_contains_bellman_contributions():
    model = ScenarioRepository(__import__("pathlib").Path("scenarios")).load("wildfire")
    result = value_iteration(model)

    explanation = explain_state(model, result, "watch")

    assert explanation.state == "Watch"
    assert explanation.rows
    assert all(row.contribution == round(row.contribution, 3) for row in explanation.rows)


def test_llama_adapter_defaults_to_70b_model(monkeypatch):
    monkeypatch.delenv("CLOUDFLARE_AI_MODEL", raising=False)

    adapter = CloudflareLlamaAdapter(account_id="account", api_token="token")

    assert adapter.model == DEFAULT_MODEL
    assert adapter.model == "@cf/meta/llama-3.3-70b-instruct-fp8-fast"


def test_llama_adapter_reads_chat_completion_response_shape():
    adapter = CloudflareLlamaAdapter(account_id="account", api_token="token")
    data = {
        "result": {
            "choices": [
                {
                    "message": {
                        "content": "{\"id\":\"x\"}"
                    }
                }
            ]
        }
    }

    assert adapter._response_text(data) == "{\"id\":\"x\"}"


def test_llama_adapter_quality_gate_rejects_disconnected_world_model():
    model = ScenarioRepository(__import__("pathlib").Path("scenarios")).load("wildfire")
    scenario = ScenarioModel(
        id="bad-grid",
        title="Bad Grid",
        resources=[WorldItem(id="battery", label="Battery Storage")],
        events=[WorldItem(id="lightning", label="Lightning Strike")],
        objectives=[{"id": "reliability", "label": "Keep Power Flowing"}],
        mdp_projection=model,
    )
    adapter = CloudflareLlamaAdapter(account_id="account", api_token="token")

    errors = adapter._scenario_quality_errors(scenario)

    assert any("disconnected world nodes" in error for error in errors)
    assert any("events without effects" in error for error in errors)
    assert any("objectives without inputs" in error for error in errors)


def test_llama_adapter_completes_disconnected_causal_graph():
    model = ScenarioRepository(__import__("pathlib").Path("scenarios")).load("wildfire")
    scenario = ScenarioModel(
        id="repair-grid",
        title="Repair Grid",
        actors=[WorldItem(id="operator", label="Grid Operator")],
        resources=[WorldItem(id="battery", label="Battery Storage")],
        decisions=[WorldItem(id="dispatch", label="Dispatch Battery Storage")],
        risks=[WorldItem(id="blackout", label="Rolling Blackouts")],
        events=[WorldItem(id="heat-wave", label="Heat Wave")],
        constraints=[WorldItem(id="limited-crews", label="Limited Repair Crews")],
        objectives=[{"id": "reliability", "label": "Keep Power Flowing"}],
        relationships=[],
        mdp_projection=model,
    )
    adapter = CloudflareLlamaAdapter(account_id="account", api_token="token")

    completed = adapter._complete_causal_graph(scenario)
    errors = adapter._scenario_quality_errors(completed)

    assert len(completed.relationships) >= 6
    assert not any("disconnected world nodes" in error for error in errors)
    assert not any("events without effects" in error for error in errors)
    assert not any("objectives without inputs" in error for error in errors)


def test_llama_adapter_normalizes_generated_projection_probabilities():
    model = MDPModel.model_validate(
        {
            "id": "bad-probs",
            "title": "Bad Probabilities",
            "discount": 0.9,
            "states": [
                {"id": "stable", "label": "Stable"},
                {"id": "strained", "label": "Strained"},
            ],
            "actions": [{"id": "act", "label": "Act"}],
            "transitions": [
                {"from": "stable", "action": "act", "to": "stable", "probability": 0.7, "reward": 1},
                {"from": "stable", "action": "act", "to": "strained", "probability": 0.7, "reward": -1},
            ],
        }
    )
    scenario = ScenarioModel(id="bad-probs", title="Bad Probabilities", mdp_projection=model)
    adapter = CloudflareLlamaAdapter(account_id="account", api_token="token")

    normalized = adapter._normalize_projection_probabilities(scenario)
    issues = validate_mdp(normalized.mdp)

    assert [transition.probability for transition in normalized.mdp.transitions] == [0.5, 0.5]
    assert not [issue for issue in issues if "probabilities sum" in issue.message]


def test_scenario_projection_and_engine_contracts():
    model = ScenarioRepository(__import__("pathlib").Path("scenarios")).load("wildfire")
    scenario = scenario_from_mdp(model)

    mdp_result = analyze_with_registry(scenario, ["mdp"])[0]
    monte_carlo_result = MonteCarloEngine(episodes=40, horizon=6).analyze(scenario)

    assert scenario.title == "Wildfire Management"
    assert scenario.entities[0].kind == "state"
    assert scenario.mdp_projection == model
    assert scenario.decisions
    assert mdp_result.engine == "mdp"
    assert monte_carlo_result.engine == "monte_carlo"
    assert 0 <= mdp_result.confidence <= 1
    assert "mean_return" in monte_carlo_result.metrics


def test_engine_registry_discovers_plugins():
    engines = discover_engines()

    assert set(engines) >= {"mdp", "monte_carlo", "scenario_critic"}
    assert engines["mdp"].manifest().label == "Expected Value"


def test_expected_value_engine_uses_selected_state_context():
    model = ScenarioRepository(__import__("pathlib").Path("scenarios")).load("wildfire")
    scenario = scenario_from_mdp(model)

    result = analyze_with_registry(scenario, ["mdp"], {"selected_state": "watch"})[0]

    assert result.metrics["selected_state"] == "Watch"
    assert result.recommendation == "Contain"


def test_scenario_critic_scores_world_model_structure():
    model = ScenarioRepository(__import__("pathlib").Path("scenarios")).load("wildfire")
    scenario = ScenarioModel(
        id="hospital-world",
        title="Hospital Capacity World",
        actors=[WorldItem(id="hospital", label="Hospital")],
        resources=[WorldItem(id="icu-beds", label="ICU Beds")],
        decisions=[WorldItem(id="transfer", label="Transfer Patients")],
        risks=[WorldItem(id="overload", label="Emergency Department Overload")],
        events=[WorldItem(id="flu", label="Flu Outbreak")],
        relationships=[{"source": "flu", "target": "icu-beds", "label": "strains"}],
        mdp_projection=model,
    )

    result = analyze_with_registry(scenario, ["scenario_critic"])[0]

    assert result.metrics["world_model_counts"]["actors"] == 1
    assert result.metrics["world_model_counts"]["resources"] == 1
    assert result.metrics["world_model_counts"]["events"] == 1


def test_scenario_critic_flags_disconnected_and_generic_causal_graph():
    model = ScenarioRepository(__import__("pathlib").Path("scenarios")).load("wildfire")
    scenario = ScenarioModel(
        id="power-grid-world",
        title="Power Grid World",
        resources=[WorldItem(id="battery", label="Battery Storage")],
        decisions=[WorldItem(id="gas", label="Increase Gas Generation")],
        risks=[WorldItem(id="blackout", label="Rolling Blackouts")],
        events=[WorldItem(id="lightning", label="Lightning Strike")],
        objectives=[{"id": "reliability", "label": "Keep Power Flowing"}],
        relationships=[{"source": "gas", "target": "blackout", "label": "affects"}],
        mdp_projection=model,
    )

    result = analyze_with_registry(scenario, ["scenario_critic"])[0]

    assert result.metrics["disconnected_world_nodes"] >= 2
    assert result.metrics["events_without_effects"] == 1
    assert result.metrics["objectives_without_inputs"] == 1
    assert result.metrics["generic_relationships"] == 1


def test_projection_builder_compiles_world_model_to_richer_mdp():
    scenario = ScenarioModel(
        id="grid",
        title="Grid",
        actors=[WorldItem(id="operator", label="Grid Operator")],
        resources=[
            WorldItem(id="battery", label="Battery Storage"),
            WorldItem(id="lines", label="Transmission Lines"),
        ],
        processes=[{"id": "distribution", "label": "Electricity Distribution"}],
        variables=[
            {"id": "demand", "label": "Electricity Demand", "current": 78, "unit": "%", "status": "high"},
            {"id": "stability", "label": "Grid Stability", "current": 91, "unit": "%", "status": "normal"},
        ],
        decisions=[
            WorldItem(id="dispatch", label="Dispatch Battery Storage"),
            WorldItem(id="repair", label="Repair Damaged Lines"),
        ],
        risks=[WorldItem(id="blackout", label="Rolling Blackouts")],
        events=[WorldItem(id="heat", label="Heat Wave")],
        constraints=[WorldItem(id="crews", label="Limited Repair Crews")],
        objectives=[{"id": "reliability", "label": "Keep Power Flowing"}],
        relationships=[
            {"source": "heat", "target": "blackout", "label": "raises probability of"},
            {"source": "battery", "target": "blackout", "label": "reduces probability of"},
            {"source": "dispatch", "target": "reliability", "label": "protects"},
            {"source": "heat", "target": "demand", "label": "increases", "strength": 0.9, "confidence": 0.8},
            {"source": "demand", "target": "stability", "label": "decreases", "strength": 0.8, "confidence": 0.7},
            {"source": "stability", "target": "blackout", "label": "reduces probability of", "strength": 0.9, "confidence": 0.8},
        ],
    )

    compiled, report = apply_projection_builder(scenario)
    issues = validate_mdp(compiled.mdp)

    assert compiled.mdp.title == "Grid Projection"
    assert len(compiled.mdp.states) == 5
    assert len(compiled.mdp.actions) == 2
    assert not [issue for issue in issues if issue.severity == "error"]
    assert report.variables
    assert report.influence_scores["stability"] > 0
    assert report.coverage > 0

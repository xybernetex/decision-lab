from fastapi.testclient import TestClient

import mdp_lab.api.main as api_main
from mdp_lab.api.main import app
from mdp_lab.llm.cloudflare import CloudflareLlamaAdapter


client = TestClient(app)


def test_health_route():
    response = client.get("/api/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_solve_route_returns_policy():
    model = client.get("/api/scenarios/wildfire").json()
    response = client.post("/api/solve", json={"model": model})

    assert response.status_code == 200
    data = response.json()
    assert data["algorithm"] == "value_iteration"
    assert "watch" in data["policy"]


def test_engines_route_lists_registered_plugins():
    response = client.get("/api/engines")

    assert response.status_code == 200
    data = response.json()
    assert {engine["id"] for engine in data} >= {"mdp", "monte_carlo", "scenario_critic"}


def test_analyze_route_compares_engines():
    model = client.get("/api/scenarios/wildfire").json()
    response = client.post("/api/analyze", json={"model": model})

    assert response.status_code == 200
    data = response.json()
    assert data["scenario"]["title"] == "Wildfire Management"
    assert {item["engine"] for item in data["results"]} == {"mdp", "monte_carlo", "scenario_critic"}
    assert "warnings_grouped" in data["context"]


def test_llama_route_falls_back_without_credentials(monkeypatch):
    monkeypatch.delenv("CLOUDFLARE_ACCOUNT_ID", raising=False)
    monkeypatch.delenv("CLOUDFLARE_API_TOKEN", raising=False)
    monkeypatch.setattr(api_main, "llama", CloudflareLlamaAdapter())

    response = client.post("/api/llm/generate", json={"prompt": "resource management"})

    assert response.status_code == 200
    assert response.json()["model"]["id"] == "llama-draft"
    assert response.json()["scenario"]["mdp_projection"]["id"] == "llama-draft"


def test_assistant_route_answers_without_credentials(monkeypatch):
    monkeypatch.delenv("CLOUDFLARE_ACCOUNT_ID", raising=False)
    monkeypatch.delenv("CLOUDFLARE_API_TOKEN", raising=False)
    monkeypatch.setattr(api_main, "llama", CloudflareLlamaAdapter())
    model = client.get("/api/scenarios/wildfire").json()

    response = client.post(
        "/api/llm/assist",
        json={
            "prompt": "Why does containment matter?",
            "model": model,
            "history": [],
            "mode": "explain",
            "context": {"selected_state": "watch"},
        },
    )

    assert response.status_code == 200
    assert response.json()["response_type"] == "answer"


def test_analyze_route_accepts_world_scenario():
    model = client.get("/api/scenarios/wildfire").json()
    scenario = {
        "id": "wildfire-world",
        "title": "Wildfire World",
        "actors": [{"id": "incident-command", "label": "Incident Command"}],
        "resources": [{"id": "crews", "label": "Fire Crews"}],
        "events": [{"id": "wind-shift", "label": "Wind Shift"}],
        "risks": [{"id": "spread-risk", "label": "Rapid Spread Risk"}],
        "relationships": [{"source": "wind-shift", "target": "spread-risk", "label": "increases"}],
        "mdp_projection": model,
    }

    response = client.post("/api/analyze", json={"scenario": scenario})

    assert response.status_code == 200
    data = response.json()
    assert data["scenario"]["resources"][0]["label"] == "Fire Crews"
    assert data["projection"]["variables"]
    assert data["projection"]["projection_health"] > 0
    critic = next(item for item in data["results"] if item["engine"] == "scenario_critic")
    assert critic["metrics"]["world_model_counts"]["relationships"] == 1
    assert "world_model_health" in critic["metrics"]
    assert "projection_health" in critic["metrics"]

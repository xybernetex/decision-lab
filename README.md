# Xybernetex Decision Lab

A Python-backed general decision analysis laboratory.

The backend owns the reasoning engines. The React browser UI is served by
FastAPI. Cloudflare Llama can draft structured scenarios and explanations, but
deterministic engines own numeric analysis.

## Architecture

- `mdp_lab/core`: canonical scenario and MDP models, validation, deterministic solvers, and explanations.
- `mdp_lab/engines`: plugin registry, interchangeable decision engine contract, MDP analysis, and Monte Carlo analysis.
- `mdp_lab/storage`: JSON-backed scenario repository.
- `mdp_lab/llm`: Cloudflare Workers AI adapter.
- `mdp_lab/api`: FastAPI routes and static UI serving.
- `frontend`: React/Vite source for the draggable decision interface.
- `scenarios`: reusable MDP scenario files.
- `static`: built React assets served by FastAPI.

## Engine Plugins

Decision engines are discovered automatically from `mdp_lab/engines`. A plugin
module exposes an `engine` object that implements `DecisionEngine`.

```python
from mdp_lab.engines.contracts import DecisionEngine, EngineResult

class MyEngine(DecisionEngine):
    id = "my_engine"
    label = "My Perspective"
    description = "What this engine analyzes."
    perspective = "The question this engine answers."

    def analyze(self, scenario):
        return EngineResult(...)

engine = MyEngine()
```

Once the module exists, `/api/engines`, `/api/analyze`, and the React
comparison UI pick it up without hardcoding the engine.
- `tests`: backend contract and solver tests.

## Run

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
uvicorn mdp_lab.api.main:app --reload --port 8000
```

Open http://localhost:8000.

Build the React frontend after UI changes:

```bash
cd frontend
npm install
npm run build
```

This workspace's default `python` currently reports Python 3.14, which may not
have wheels for every backend dependency yet. The bundled Codex Python 3.12
runtime works cleanly:

```bash
C:\Users\chris\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe -m venv .venv312
.venv312\Scripts\activate
pip install -r requirements.txt
uvicorn mdp_lab.api.main:app --reload --port 8000
```

## Optional Cloudflare Llama

Put credentials in `.env`:

```dotenv
CLOUDFLARE_ACCOUNT_ID=your_account_id
CLOUDFLARE_API_TOKEN=your_workers_ai_token
CLOUDFLARE_AI_MODEL=@cf/meta/llama-3.3-70b-instruct-fp8-fast
```

If credentials are absent, the Llama route returns a local valid draft so the
tool remains usable.

## Tests

```bash
pytest
```

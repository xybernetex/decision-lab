from __future__ import annotations

import json
from pathlib import Path

from mdp_lab.core.model import MDPModel


class ScenarioRepository:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)

    def list(self) -> list[dict[str, str]]:
        scenarios = []
        for path in sorted(self.root.glob("*.json")):
            model = self.load(path.stem)
            scenarios.append({"id": model.id, "title": model.title})
        return scenarios

    def load(self, scenario_id: str) -> MDPModel:
        path = self.root / f"{scenario_id}.json"
        if not path.exists():
            raise FileNotFoundError(scenario_id)
        return MDPModel.model_validate_json(path.read_text(encoding="utf-8"))

    def save(self, model: MDPModel) -> MDPModel:
        path = self.root / f"{model.id}.json"
        path.write_text(
            json.dumps(model.model_dump(by_alias=True), indent=2) + "\n",
            encoding="utf-8",
        )
        return model

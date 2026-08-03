from __future__ import annotations

import importlib
import pkgutil
from functools import lru_cache

import mdp_lab.engines as engines_package
from mdp_lab.core.scenario import ScenarioModel
from mdp_lab.engines.contracts import DecisionEngine, EngineManifest, EngineResult


@lru_cache(maxsize=1)
def discover_engines() -> dict[str, DecisionEngine]:
    discovered: dict[str, DecisionEngine] = {}

    for module_info in pkgutil.iter_modules(engines_package.__path__):
        if module_info.name in {"contracts", "registry"}:
            continue
        module = importlib.import_module(f"{engines_package.__name__}.{module_info.name}")
        engine = getattr(module, "engine", None)
        if isinstance(engine, DecisionEngine):
            discovered[engine.id] = engine

    return dict(sorted(discovered.items()))


def list_engine_manifests() -> list[EngineManifest]:
    return [engine.manifest() for engine in discover_engines().values()]


def analyze_with_registry(
    scenario: ScenarioModel,
    engine_ids: list[str] | None = None,
    context: dict | None = None,
) -> list[EngineResult]:
    engines = discover_engines()
    selected_ids = engine_ids or list(engines)
    results: list[EngineResult] = []

    for engine_id in selected_ids:
        engine = engines.get(engine_id)
        if engine is None:
            continue
        results.append(engine.analyze(scenario, context or {}))

    return results

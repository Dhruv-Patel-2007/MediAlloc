"""
MediAlloc Evaluation and Calibration Module.
Specification: Master Blueprint v3.3.2.
"""

from __future__ import annotations

from typing import Any

__all__ = [
    "evaluate_dqn",
    "evaluate_ppo",
    "evaluate_q_learning",
    "generate_scenario_manifests",
    "validate_manifest_disjointness",
    "validate_manifest_schema",
]


def __getattr__(name: str) -> Any:
    """Lazily resolve evaluation helpers to avoid `runpy` import warnings on `-m` CLI runs."""
    if name in {
        "generate_scenario_manifests",
        "validate_manifest_disjointness",
        "validate_manifest_schema",
    }:
        from medialloc.evaluation import calibrate as _calibrate

        attr = getattr(_calibrate, name)
        globals()[name] = attr
        return attr
    if name == "evaluate_dqn":
        from medialloc.evaluation.evaluate_dqn import evaluate_dqn

        globals()[name] = evaluate_dqn
        return evaluate_dqn
    if name == "evaluate_ppo":
        from medialloc.evaluation.evaluate_ppo import evaluate_ppo

        globals()[name] = evaluate_ppo
        return evaluate_ppo
    if name == "evaluate_q_learning":
        from medialloc.evaluation.evaluate_q_learning import evaluate_q_learning

        globals()[name] = evaluate_q_learning
        return evaluate_q_learning
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

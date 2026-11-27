"""Evaluation utilities for MediAlloc policies."""

from __future__ import annotations

from typing import Any

__all__ = ["evaluate_dqn", "evaluate_ppo"]


def __getattr__(name: str) -> Any:
    """Lazily resolve evaluation helpers to avoid `runpy` import warnings on `-m` CLI runs."""
    if name == "evaluate_dqn":
        from medialloc.evaluation.evaluate_dqn import evaluate_dqn

        globals()[name] = evaluate_dqn
        return evaluate_dqn
    if name == "evaluate_ppo":
        from medialloc.evaluation.evaluate_ppo import evaluate_ppo

        globals()[name] = evaluate_ppo
        return evaluate_ppo
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

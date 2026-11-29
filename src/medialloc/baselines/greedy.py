"""
Backwards-compatible import shim for Severity-Weighted Greedy Baseline Policy.

Canonical module per Master Blueprint v3.3.2 §2.1 & §3:
  medialloc.baselines.severity_greedy
"""

from medialloc.baselines.severity_greedy import (
    SeverityWeightedGreedyPolicy,
    compute_class_hazard,
    compute_severity_greedy_score,
    greedy_select_action,
    severity_greedy_select_action,
)

__all__ = [
    "SeverityWeightedGreedyPolicy",
    "compute_class_hazard",
    "compute_severity_greedy_score",
    "greedy_select_action",
    "severity_greedy_select_action",
]

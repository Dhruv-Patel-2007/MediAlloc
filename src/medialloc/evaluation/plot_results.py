"""
src/medialloc/evaluation/plot_results.py — MediAlloc v3.3.2

Generates publication-quality 400–600 DPI figures directly from saved evaluation
and training CSV/JSON logs for inclusion in the 12+ page LaTeX report and Streamlit.
Specification: README v3.3.2 §2.1, §12, §14.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
from pathlib import Path
from typing import Any

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("plot_results")

# Plot configuration defaults per report specification
DEFAULT_DPI = 600
COLOR_PALETTE = {
    "random_valid": "#7f7f7f",
    "fcfs": "#bcbd22",
    "fixed_priority": "#17becf",
    "severity_greedy": "#9467bd",
    "reservation": "#8c564b",
    "q_learning": "#ff7f0e",
    "dqn": "#1f77b4",
    "ppo": "#2ca02c",
}


def load_csv_data(csv_path: Path) -> list[dict[str, Any]]:
    """Read CSV table into a list of row dictionaries."""
    if not csv_path.exists():
        logger.warning(f"CSV file not found: {csv_path}")
        return []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return list(reader)


def plot_policy_war_comparison(
    rows: list[dict[str, Any]],
    out_path: Path,
    dpi: int = DEFAULT_DPI,
) -> None:
    """
    Generate bar chart comparing Primary Metric (WAR burden per arrival)
    across all evaluated policies. Lower is better.
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("matplotlib not available; skipping figure generation.")
        return

    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return

    policies = [r.get("policy", "") for r in rows]
    war_vals = [float(r.get("war", 0.0)) for r in rows]
    colors = [COLOR_PALETTE.get(p.lower(), "#333333") for p in policies]

    fig, ax = plt.subplots(figsize=(10, 6), dpi=dpi)
    bars = ax.bar(policies, war_vals, color=colors, edgecolor="black", width=0.6)

    for bar, val in zip(bars, war_vals):
        yval = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            yval + 0.01,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    ax.set_ylabel("Weighted Adverse Burden (WAR) per Arrival\n(Lower is Better)", fontsize=11, fontweight="bold")
    ax.set_title("MediAlloc v3.3.2 — Policy Comparison: Primary Metric (WAR)", fontsize=13, fontweight="bold")
    ax.set_xticks(range(len(policies)))
    ax.set_xticklabels(policies, rotation=30, ha="right", fontsize=10)
    ax.grid(axis="y", linestyle="--", alpha=0.6)
    plt.tight_layout()

    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    logger.info(f"Saved WAR comparison figure ({dpi} DPI) to: {out_path}")


def plot_class_sla_comparison(
    rows: list[dict[str, Any]],
    out_path: Path,
    dpi: int = DEFAULT_DPI,
) -> None:
    """
    Generate grouped bar chart comparing per-class SLA adherence
    (Critical, Urgent, Standard) and illustrating the 5 pp feasibility guardrail.
    """
    try:
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        logger.warning("matplotlib or numpy not available; skipping figure generation.")
        return

    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return

    policies = [r.get("policy", "") for r in rows]
    crit_sla = [float(r.get("sla_crit_pct", 0.0)) for r in rows]
    urg_sla = [float(r.get("sla_urg_pct", 0.0)) for r in rows]
    std_sla = [float(r.get("sla_std_pct", 0.0)) for r in rows]

    x = np.arange(len(policies))
    width = 0.25

    fig, ax = plt.subplots(figsize=(12, 6), dpi=dpi)
    ax.bar(x - width, crit_sla, width, label="Critical (T_SLA=2h)", color="#d62728", edgecolor="black")
    ax.bar(x, urg_sla, width, label="Urgent (T_SLA=6h)", color="#ff7f0e", edgecolor="black")
    ax.bar(x + width, std_sla, width, label="Standard (T_SLA=12h)", color="#2ca02c", edgecolor="black")

    ax.set_ylabel("Right-Censored SLA Adherence (%)", fontsize=11, fontweight="bold")
    ax.set_title("MediAlloc v3.3.2 — Per-Class SLA Adherence & Feasibility Guardrail", fontsize=13, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(policies, rotation=30, ha="right", fontsize=10)
    ax.set_ylim(0, 105)
    ax.legend(loc="lower left", fontsize=10)
    ax.grid(axis="y", linestyle="--", alpha=0.6)
    plt.tight_layout()

    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    logger.info(f"Saved per-class SLA figure ({dpi} DPI) to: {out_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="MediAlloc v3.3.2 — High-Resolution Publication Figure Generator"
    )
    parser.add_argument(
        "--results",
        type=str,
        default="results/tables/",
        help="Directory containing evaluation CSV summaries",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="results/figures/",
        help="Directory to save generated 400-600 DPI PNG figures",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=DEFAULT_DPI,
        help="Figure DPI resolution (default: 600)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results_dir = Path(args.results)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"MediAlloc v3.3.2 Plot Generator initialized.")
    logger.info(f"Reading from: {results_dir}")
    logger.info(f"Saving figures to: {out_dir} at {args.dpi} DPI")

    csv_path = results_dir / "policy_comparison.csv"
    if csv_path.exists():
        rows = load_csv_data(csv_path)
        plot_policy_war_comparison(rows, out_dir / "fig_policy_war_comparison.png", dpi=args.dpi)
        plot_class_sla_comparison(rows, out_dir / "fig_class_sla_comparison.png", dpi=args.dpi)
    else:
        logger.info(f"No policy_comparison.csv found yet at {csv_path}. Ready to plot when evaluation logs are generated.")


if __name__ == "__main__":
    main()

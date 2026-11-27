"""
action_masks.py — MediAlloc v3.3.2

Action mask calculation per README v3.3.2 §6.2.
"""

from __future__ import annotations

import numpy as np


def compute_action_mask(
    free_beds: int,
    queue_counts: dict[str, int],
) -> np.ndarray:
    """
    Return valid-action mask for the current decision point.
    README §6.2 action encoding:
      0 = Admit Critical  : valid iff free_beds > 0 AND queue_counts["critical"] > 0
      1 = Admit Urgent    : valid iff free_beds > 0 AND queue_counts["urgent"] > 0
      2 = Admit Standard  : valid iff free_beds > 0 AND queue_counts["standard"] > 0
      3 = WAIT            : ALWAYS valid

    Returns:
      np.ndarray of shape (4,), dtype=bool
    """
    mask = np.zeros(4, dtype=bool)

    if free_beds > 0:
        if queue_counts.get("critical", 0) > 0:
            mask[0] = True
        if queue_counts.get("urgent", 0) > 0:
            mask[1] = True
        if queue_counts.get("standard", 0) > 0:
            mask[2] = True

    # WAIT is always valid
    mask[3] = True
    return mask

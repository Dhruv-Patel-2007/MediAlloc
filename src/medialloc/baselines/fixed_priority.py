"""
Fixed Priority Baseline Policy for MediAlloc.
Specification: Master Blueprint v3.3.2 Section 8.1.3.

Priority order: Critical (0) -> Urgent (1) -> Standard (2) -> WAIT (3).
Selects the oldest waiting patient within the highest-priority non-empty class.
Because the environment automatically admits the oldest waiting patient of the
selected class, evaluating this priority order against the valid-action mask
guarantees optimal fixed-priority selection without inspecting queue internals.
"""

from typing import Any
import numpy as np


def fixed_priority_select_action(action_mask: np.ndarray) -> int:
    """
    Stateless helper implementing the Fixed Priority decision rule.
    
    Priority order:
        1. Critical (Action 0) if valid
        2. Urgent (Action 1) if valid
        3. Standard (Action 2) if valid
        4. WAIT (Action 3) otherwise
        
    Args:
        action_mask: 1D boolean array of length 4 indicating action validity.
        
    Returns:
        int: Selected action in {0, 1, 2, 3}.
        
    Raises:
        ValueError: If action_mask does not have length 4 or WAIT (3) is False.
    """
    mask = np.asarray(action_mask, dtype=bool)
    if mask.ndim != 1 or mask.shape[0] != 4:
        raise ValueError(f"action_mask must have shape (4,), got {mask.shape}")

    # Critical -> Urgent -> Standard
    if mask[0]:
        return 0
    if mask[1]:
        return 1
    if mask[2]:
        return 2

    if mask[3]:
        return 3

    raise ValueError("action_mask has no valid actions; WAIT (action 3) must always be valid.")


class FixedPriorityPolicy:
    """
    Fixed Priority admission policy: Critical (0) -> Urgent (1) -> Standard (2) -> WAIT (3).
    """

    def __init__(self) -> None:
        """Initialize the Fixed Priority policy."""
        self.name = "Fixed-Priority"

    def select_action(
        self,
        obs: np.ndarray,
        action_mask: np.ndarray,
        deterministic: bool = True,
        info: dict[str, Any] | None = None
    ) -> int:
        """
        Select action following strict class priority.
        
        Args:
            obs: 13-dimensional observation vector (unused by Fixed Priority).
            action_mask: 1D boolean array of length 4.
            deterministic: Inherently deterministic policy; flag accepted for API parity.
            info: Optional environment diagnostics dictionary (unused).
            
        Returns:
            int: Selected action in {0, 1, 2, 3}.
        """
        return fixed_priority_select_action(action_mask)

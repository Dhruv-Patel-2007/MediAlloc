"""
Random-Valid Baseline Policy for MediAlloc.
Specification: Master Blueprint v3.3.2 Section 8.1.1.

Uniformly samples among currently valid actions, including WAIT (Action 3).
Never selects an invalid action. Determinism is achieved via a seeded PRNG generator.
"""

from typing import Any
import numpy as np


class RandomValidPolicy:
    """
    Uniformly samples from currently valid actions according to the action mask.
    
    Attributes:
        name (str): Identifier for the policy.
        rng (np.random.Generator): Deterministic pseudo-random number generator.
    """

    def __init__(
        self,
        seed: int | None = None,
        rng: np.random.Generator | None = None
    ) -> None:
        """
        Initialize the Random-Valid policy.
        
        Args:
            seed: Optional integer seed used to construct an independent Generator.
            rng: Optional pre-existing numpy Generator instance.
        """
        self.name = "Random-Valid"
        if rng is not None:
            self.rng = rng
        else:
            self.rng = np.random.default_rng(seed)

    def select_action(
        self,
        obs: np.ndarray,
        action_mask: np.ndarray,
        deterministic: bool = False,
        info: dict[str, Any] | None = None
    ) -> int:
        """
        Select an action uniformly at random from the set of valid actions.
        
        Args:
            obs: 13-dimensional observation vector (unused by Random-Valid).
            action_mask: 1D boolean array of length 4 indicating action validity.
            deterministic: For signature compliance across policies. Uniform sampling
                is strictly preserved; deterministic reproducibility is governed by
                the seeded Generator passed at initialization.
            info: Optional environment diagnostics dictionary (unused).
            
        Returns:
            int: Selected action in {0, 1, 2, 3}.
            
        Raises:
            ValueError: If action_mask has no valid actions or invalid structure.
        """
        mask = np.asarray(action_mask, dtype=bool)
        if mask.ndim != 1 or mask.shape[0] != 4:
            raise ValueError(f"action_mask must have shape (4,), got {mask.shape}")

        valid_indices = np.flatnonzero(mask)
        if len(valid_indices) == 0:
            raise ValueError("action_mask has no valid actions; WAIT (action 3) must always be valid.")

        # Uniformly sample among currently valid actions
        chosen_action = int(self.rng.choice(valid_indices))
        return chosen_action

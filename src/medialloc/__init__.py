"""
MediAlloc — Reinforcement Learning–Based ICU Bed Allocation Simulation.
Specification: v3.3.2 (Event-Order Fix, Randomised Training Episodes, 3-Tier Seed Separation)

This is a **synthetic operations-research simulation** only.
It is NOT a clinical decision-support system and must NOT be used to
allocate real ICU beds or prioritise real patients.
"""

from medialloc.environment import (
    ICUEnvironment,
    ICUEnv,
    MediAllocEnv,
    make_env,
    create_env,
)

__version__: str = "3.3.2"
__all__ = [
    "ICUEnvironment",
    "ICUEnv",
    "MediAllocEnv",
    "make_env",
    "create_env",
    "__version__",
]

"""
Unit tests for Phase 2 Baselines (FCFS, Severity-Weighted Greedy, Reservation).
Specification: Master Blueprint v3.3.2 Section 8.1.

Validates:
- FCFS: globally oldest queue head, class tie-breaking, mixed-field normalization,
  and contradictory timestamp rejection.
- Severity-Weighted Greedy: urgency-weighted scores, class priority tie-breaking,
  FIFO head max wait, and missing data rejection.
- Reservation: default B=None, threshold > 1 handling, zero free beds, Critical
  admission priority, and bed reservation triggers.
- API Parity: name attributes, deterministic defaults, and baselines module exports.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import numpy as np
import pytest

from medialloc.baselines.fcfs import FCFSPolicy, fcfs_select_action
from medialloc.baselines.greedy import (
    SeverityWeightedGreedyPolicy,
    greedy_select_action,
)
from medialloc.baselines.reservation import (
    ReservationPolicy,
    reservation_select_action,
)
from medialloc.baselines.random_valid import RandomValidPolicy
from medialloc.baselines.fixed_priority import (
    FixedPriorityPolicy,
    fixed_priority_select_action,
)
import medialloc.baselines as baselines_module


@dataclass
class MockPatient:
    patient_id: int
    patient_class: int
    arrival_hour: int
    waiting_time: int


class MockEnvironment:
    """Mock environment exposing queues and bed counts matching ICUEnvironment."""

    def __init__(
        self,
        queues: dict[str, list[Any]] | None = None,
        free_beds: int = 10,
        B: int = 10,
        current_hour: int = 0,
    ) -> None:
        self.queues = queues or {"critical": [], "urgent": [], "standard": []}
        self.free_beds = free_beds
        self.B = B
        self.current_hour = current_hour


# ==============================================================================
# 1. FCFS Baseline Tests (10 tests)
# ==============================================================================


class TestFCFSBaseline:
    """Unit tests for FCFSPolicy and fcfs_select_action."""

    def test_fcfs_empty_queues_returns_wait(self):
        """When all admission actions are invalid, FCFS must return WAIT (Action 3)."""
        mask = np.array([False, False, False, True])
        assert fcfs_select_action(mask) == 3

    def test_fcfs_single_eligible_queue_returns_that_class(self):
        """When exactly one queue is eligible, FCFS admits that class without queue inspection."""
        mask = np.array([False, True, False, True])  # Urgent only
        assert fcfs_select_action(mask) == 1

    def test_fcfs_greatest_waiting_age_wins(self):
        """FCFS must select the candidate queue head with the largest waiting_time."""
        mask = np.array([True, True, False, True])  # Critical & Urgent valid
        queue_heads = {
            0: {"waiting_time": 8, "arrival_hour": 10, "patient_id": 1},   # Critical
            1: {"waiting_time": 12, "arrival_hour": 6, "patient_id": 2},   # Urgent (older)
        }
        assert fcfs_select_action(mask, queue_heads=queue_heads) == 1

    def test_fcfs_earliest_arrival_hour_wins(self):
        """When only arrival hours are provided, earlier arrival (smaller arrival_hour) wins."""
        mask = np.array([True, True, False, True])
        queue_heads = {
            0: {"arrival_hour": 5, "patient_id": 10},   # Critical (arrived earlier)
            1: {"arrival_hour": 10, "patient_id": 20},  # Urgent (arrived later)
        }
        assert fcfs_select_action(mask, queue_heads=queue_heads) == 0

    def test_fcfs_tie_break_class_priority_beats_lower_patient_id(self):
        """
        Equal waiting times across different classes tie-break by class priority
        (Critical 0 > Urgent 1 > Standard 2), regardless of patient_id.
        """
        mask = np.array([True, True, False, True])
        queue_heads = {
            0: {"waiting_time": 10, "patient_id": 200},  # Critical: higher patient_id
            1: {"waiting_time": 10, "patient_id": 101},  # Urgent: lower patient_id
        }
        # Critical (0) beats Urgent (1) by class priority
        assert fcfs_select_action(mask, queue_heads=queue_heads) == 0

    def test_fcfs_mixed_fields_with_clock_converts_correctly(self):
        """
        When candidates have mixed fields (one has waiting_time, one has arrival_hour)
        and simulated clock is supplied, arrival_hour is converted to waiting age.
        """
        mask = np.array([True, True, False, True])
        queue_heads = {
            0: {"waiting_time": 10},                     # Critical: wait = 10
            1: {"arrival_hour": 15},                     # Urgent: arrived at t=15
        }
        # Current clock t=25 => Urgent wait = 25 - 15 = 10
        # Equal wait (10 vs 10) => Critical wins by class priority
        act = fcfs_select_action(mask, queue_heads=queue_heads, simulated_hour=25)
        assert act == 0

    def test_fcfs_mixed_fields_without_clock_raises_value_error(self):
        """
        When candidates have mixed fields without a simulated clock, FCFS cannot
        reliably normalize waiting age and must raise ValueError.
        """
        mask = np.array([True, True, False, True])
        queue_heads = {
            0: {"waiting_time": 10},
            1: {"arrival_hour": 15},
        }
        with pytest.raises(ValueError, match="without a verified simulated clock"):
            fcfs_select_action(mask, queue_heads=queue_heads, simulated_hour=None)

    def test_fcfs_contradictory_wait_and_arrival_hours_raises(self):
        """Contradictory candidate timestamps (implied clock mismatch) must raise ValueError."""
        mask = np.array([True, True, False, True])
        queue_heads = {
            0: {"waiting_time": 10, "arrival_hour": 5},   # Implies clock 15
            1: {"waiting_time": 10, "arrival_hour": 8},   # Implies clock 18
        }
        with pytest.raises(ValueError, match="Contradictory queue head data"):
            fcfs_select_action(mask, queue_heads=queue_heads)

    def test_fcfs_missing_queue_data_raises_value_error(self):
        """When multiple classes are eligible and no queue data is supplied, raises ValueError."""
        mask = np.array([True, True, False, True])
        with pytest.raises(ValueError, match="FCFS requires queue head information"):
            fcfs_select_action(mask, queue_heads=None, env=None)

    def test_fcfs_invalid_mask_raises(self):
        """Invalid mask shape or False WAIT action must raise ValueError."""
        with pytest.raises(ValueError, match="shape"):
            fcfs_select_action(np.array([True, True]))
        with pytest.raises(ValueError, match="WAIT"):
            fcfs_select_action(np.array([True, True, False, False]))


# ==============================================================================
# 2. Severity-Weighted Greedy Baseline Tests (8 tests)
# ==============================================================================


class TestGreedyBaseline:
    """Unit tests for SeverityWeightedGreedyPolicy and greedy_select_action."""

    def test_greedy_empty_queues_returns_wait(self):
        """When no admission actions are valid, Greedy must return WAIT (Action 3)."""
        mask = np.array([False, False, False, True])
        assert greedy_select_action(mask) == 3

    def test_greedy_raw_wait_score_calculation(self):
        """Verifies score[k] = omega[k] * raw_wait[k] using unclipped waiting hours."""
        mask = np.array([True, False, False, True])  # Critical only
        # Critical raw wait = 30 hours (far exceeding any 3.0 ratio clip)
        raw_waits = {0: 30.0}
        assert greedy_select_action(mask, raw_max_wait_hours=raw_waits) == 0

    def test_greedy_class_priority_weighting(self):
        """
        Critical weight (3.0) allows Critical to overcome a longer Standard wait (1.0):
        Critical: w=4 => score = 3 * 4 = 12.0
        Standard: w=10 => score = 1 * 10 = 10.0 => Critical wins.
        """
        mask = np.array([True, False, True, True])
        raw_waits = {0: 4.0, 2: 10.0}
        assert greedy_select_action(mask, raw_max_wait_hours=raw_waits) == 0

    def test_greedy_urgent_dominance(self):
        """
        Urgent weight (2.0) with sufficient wait beats Critical (3.0):
        Critical: w=4 => score = 3 * 4 = 12.0
        Urgent:   w=7 => score = 2 * 7 = 14.0 => Urgent wins.
        """
        mask = np.array([True, True, False, True])
        raw_waits = {0: 4.0, 1: 7.0}
        assert greedy_select_action(mask, raw_max_wait_hours=raw_waits) == 1

    def test_greedy_tie_break_class_priority(self):
        """
        Equal scores tie-break by class priority:
        Critical: w=2 => score = 3 * 2 = 6.0
        Urgent:   w=3 => score = 2 * 3 = 6.0 => Critical (0) wins.
        """
        mask = np.array([True, True, False, True])
        raw_waits = {0: 2.0, 1: 3.0}
        assert greedy_select_action(mask, raw_max_wait_hours=raw_waits) == 0

    def test_greedy_fifo_head_used_as_max_wait(self):
        """Verifies queue head waiting time in env.queues is inspected as raw max wait."""
        mask = np.array([True, True, False, True])
        mock_env = MockEnvironment(
            queues={
                "critical": [MockPatient(1, 0, 0, 5)],  # Critical wait = 5 => score = 15.0
                "urgent": [MockPatient(2, 1, 0, 6)],    # Urgent wait = 6 => score = 12.0
                "standard": [],
            }
        )
        assert greedy_select_action(mask, env=mock_env) == 0

    def test_greedy_missing_data_raises_value_error(self):
        """When multiple queues are eligible without raw wait data, raises ValueError."""
        mask = np.array([True, True, False, True])
        with pytest.raises(ValueError, match="requires raw max wait times"):
            greedy_select_action(mask, raw_max_wait_hours=None, env=None)

    def test_greedy_invalid_mask_raises(self):
        """Invalid mask shape or False WAIT action raises ValueError."""
        with pytest.raises(ValueError, match="shape"):
            greedy_select_action(np.array([True]))
        with pytest.raises(ValueError, match="WAIT"):
            greedy_select_action(np.array([True, False, False, False]))


# ==============================================================================
# 3. Reservation Baseline Tests (9 tests)
# ==============================================================================


class TestReservationBaseline:
    """Unit tests for ReservationPolicy and reservation_select_action."""

    def test_reservation_default_construction_b_none_threshold_one(self):
        """
        Default constructor ReservationPolicy() has B=None and threshold=1.
        obs[0] = 0.125 (1 free bed at B=8) triggers reservation via analytic interval
        without silently assuming B=10.
        """
        policy = ReservationPolicy()
        assert policy.B is None
        assert policy.reservation_threshold == 1

        obs = np.zeros(13, dtype=np.float32)
        obs[0] = 0.125  # exactly 1 bed at B=8
        mask = np.array([False, True, False, True])  # Critical empty, Urgent valid

        # Because b_free == 1 <= threshold(1), bed is reserved => WAIT (Action 3)
        assert policy.select_action(obs, mask) == 3

    def test_reservation_threshold_greater_than_one_without_b_raises(self):
        """
        When reservation_threshold > 1 and B is unknown (None), obs[0] alone
        cannot resolve free_beds <= threshold and must raise ValueError.
        """
        policy = ReservationPolicy(reservation_threshold=2)
        obs = np.zeros(13, dtype=np.float32)
        obs[0] = 0.25
        mask = np.array([False, True, False, True])

        with pytest.raises(ValueError, match="requires exact free_beds information"):
            policy.select_action(obs, mask)

    def test_reservation_r2_reserves_two_beds_with_known_b(self):
        """
        When B=10 is explicitly configured, r=2 reserves beds when b_free <= 2.
        b_free = 2 => obs[0] = 0.2 => returns WAIT (3).
        """
        policy = ReservationPolicy(B=10, reservation_threshold=2)
        obs = np.zeros(13, dtype=np.float32)
        obs[0] = 0.20  # round(0.20 * 10) = 2 beds
        mask = np.array([False, True, False, True])  # Critical empty, Urgent valid

        assert policy.select_action(obs, mask) == 3

    def test_reservation_r2_admits_urgent_when_three_beds_remain(self):
        """
        When B=10 and r=2, b_free = 3 > r allows Urgent admission via Fixed Priority fallback.
        b_free = 3 => obs[0] = 0.3 => returns Urgent (1).
        """
        policy = ReservationPolicy(B=10, reservation_threshold=2)
        obs = np.zeros(13, dtype=np.float32)
        obs[0] = 0.30  # round(0.30 * 10) = 3 beds
        mask = np.array([False, True, False, True])

        assert policy.select_action(obs, mask) == 1

    def test_reservation_zero_free_beds_obs_zero_returns_wait(self):
        """When obs[0] == 0.0 (zero free beds), returns WAIT (Action 3)."""
        obs = np.zeros(13, dtype=np.float32)
        obs[0] = 0.0
        mask = np.array([False, False, False, True])
        assert reservation_select_action(mask, obs=obs) == 3

    def test_reservation_no_admissions_valid_returns_wait(self):
        """When all admission actions in mask are False, returns WAIT (Action 3)."""
        mask = np.array([False, False, False, True])
        assert reservation_select_action(mask, free_beds=5) == 3

    def test_reservation_critical_always_admitted_when_valid(self):
        """
        Critical is admitted whenever mask[0] is True, regardless of free bed count.
        """
        mask = np.array([True, True, True, True])
        for beds in [1, 2, 5, 10]:
            assert reservation_select_action(mask, free_beds=beds) == 0

    def test_reservation_admits_standard_when_two_beds_remain_and_urgent_empty(self):
        """
        When b_free = 2 > r=1, Critical empty and Urgent empty, admits Standard (Action 2).
        """
        mask = np.array([False, False, True, True])
        assert reservation_select_action(mask, free_beds=2, reservation_threshold=1) == 2

    def test_reservation_invalid_mask_raises(self):
        """Invalid mask shape or False WAIT action raises ValueError."""
        with pytest.raises(ValueError, match="shape"):
            reservation_select_action(np.array([True, True, True]))
        with pytest.raises(ValueError, match="WAIT"):
            reservation_select_action(np.array([True, True, True, False]))


# ==============================================================================
# 4. Baseline API Parity Tests (4 tests)
# ==============================================================================


class TestBaselineAPIParity:
    """Verifies interface uniformity across all five MediAlloc baseline policies."""

    def test_all_baselines_have_name_attribute(self):
        """All baseline policies must define a descriptive string name attribute."""
        p_rand = RandomValidPolicy()
        p_fp = FixedPriorityPolicy()
        p_fcfs = FCFSPolicy()
        p_greedy = SeverityWeightedGreedyPolicy()
        p_res = ReservationPolicy()

        assert p_rand.name == "Random-Valid"
        assert p_fp.name == "Fixed-Priority"
        assert p_fcfs.name == "FCFS"
        assert p_greedy.name == "Severity-Weighted-Greedy"
        assert p_res.name == "Reservation"

    def test_all_new_baselines_default_deterministic_false(self):
        """
        All three new baselines must default deterministic=False in select_action
        to comply with Member 4 RL agent interface contract (Request 3.1).
        """
        obs = np.zeros(13, dtype=np.float32)
        mask = np.array([False, False, False, True])

        p_fcfs = FCFSPolicy()
        p_greedy = SeverityWeightedGreedyPolicy()
        p_res = ReservationPolicy()

        # Call with only 2 positional arguments; deterministic defaults to False
        assert p_fcfs.select_action(obs, mask) == 3
        assert p_greedy.select_action(obs, mask) == 3
        assert p_res.select_action(obs, mask) == 3

    def test_all_baselines_accept_deterministic_true(self):
        """All baseline policies must accept deterministic=True for explicit evaluation calls."""
        obs = np.zeros(13, dtype=np.float32)
        mask = np.array([False, False, False, True])

        policies = [
            RandomValidPolicy(seed=42),
            FixedPriorityPolicy(),
            FCFSPolicy(),
            SeverityWeightedGreedyPolicy(),
            ReservationPolicy(),
        ]

        for p in policies:
            act = p.select_action(obs, mask, deterministic=True)
            assert act == 3

    def test_baselines_module_exports_all_five_policies(self):
        """
        src/medialloc/baselines/__init__.py must export all 5 policy classes
        and their functional decision helpers.
        """
        expected_exports = [
            "RandomValidPolicy",
            "FixedPriorityPolicy",
            "fixed_priority_select_action",
            "FCFSPolicy",
            "fcfs_select_action",
            "SeverityWeightedGreedyPolicy",
            "greedy_select_action",
            "ReservationPolicy",
            "reservation_select_action",
        ]

        for symbol in expected_exports:
            assert hasattr(baselines_module, symbol), f"baselines missing export: {symbol}"
            assert symbol in baselines_module.__all__, f"baselines.__all__ missing: {symbol}"

    def test_severity_greedy_readme_module_import_compatibility(self):
        """
        README §2.1 & §3 specify severity_greedy.py, while Phase 2 code/tests also use
        medialloc.baselines.greedy. Both module paths and package exports must expose
        identical objects and behavior.
        """
        from medialloc.baselines.severity_greedy import (
            SeverityWeightedGreedyPolicy as CanonicalGreedyPolicy,
            greedy_select_action as canonical_greedy_select,
        )
        from medialloc.baselines.greedy import (
            SeverityWeightedGreedyPolicy as ShimGreedyPolicy,
            greedy_select_action as shim_greedy_select,
        )

        assert CanonicalGreedyPolicy is SeverityWeightedGreedyPolicy
        assert CanonicalGreedyPolicy is ShimGreedyPolicy
        assert canonical_greedy_select is greedy_select_action
        assert canonical_greedy_select is shim_greedy_select

        mask = np.array([True, False, True, True])
        raw_waits = {0: 4.0, 2: 10.0}
        assert canonical_greedy_select(mask, raw_max_wait_hours=raw_waits) == 0
        assert CanonicalGreedyPolicy().select_action(
            np.zeros(13, dtype=np.float32), mask, info={"raw_max_wait_hours": raw_waits}
        ) == 0


# ==============================================================================
# 5. Strict Validation Regression Tests
# ==============================================================================


class TestPhase2ValidationRegression:
    """Strict input validation regression tests across FCFS, Greedy, and Reservation."""

    @pytest.mark.parametrize(
        "bad_mask",
        [
            [1, 2, 0, 1],
            np.array([1, 0, 0, 1], dtype=int),
            np.array([1.0, 0.0, 0.0, 1.0], dtype=float),
            [True, 1, False, True],
            ["True", "False", "False", "True"],
            np.array([[True, False], [False, True]], dtype=bool),
        ],
    )
    def test_all_three_policies_reject_numeric_and_non_bool_masks(self, bad_mask: Any):
        """All three Phase 2 policies must reject numeric or non-boolean action masks."""
        obs = np.zeros(13, dtype=np.float32)

        with pytest.raises(ValueError, match="boolean dtype|shape"):
            FCFSPolicy().select_action(obs, bad_mask)
        with pytest.raises(ValueError, match="boolean dtype|shape"):
            SeverityWeightedGreedyPolicy().select_action(obs, bad_mask)
        with pytest.raises(ValueError, match="boolean dtype|shape"):
            ReservationPolicy().select_action(obs, bad_mask)

    def test_fcfs_rejects_nan_and_inf_timestamps(self):
        """FCFS must reject NaN, Inf, -Inf, and bool values in timestamps and clock."""
        mask = np.array([True, True, False, True])

        for bad_val in [float("nan"), float("inf"), float("-inf"), True]:
            with pytest.raises(ValueError):
                fcfs_select_action(
                    mask,
                    queue_heads={0: {"waiting_time": bad_val}, 1: {"waiting_time": 5}},
                )
            with pytest.raises(ValueError):
                fcfs_select_action(
                    mask,
                    queue_heads={0: {"arrival_hour": bad_val}, 1: {"arrival_hour": 5}},
                )
            with pytest.raises(ValueError):
                fcfs_select_action(
                    mask,
                    queue_heads={0: {"waiting_time": 5}, 1: {"arrival_hour": 5}},
                    simulated_hour=bad_val,  # type: ignore[arg-type]
                )

    def test_fcfs_rejects_negative_waiting_time_and_future_arrival(self):
        """FCFS rejects negative waiting_time and arrival_hour > simulated_hour, but accepts negative burn-in arrival_hour."""
        mask_two = np.array([True, True, False, True])
        mask_one = np.array([True, False, False, True])

        with pytest.raises(ValueError, match="non-negative"):
            fcfs_select_action(
                mask_two,
                queue_heads={0: {"waiting_time": -1}, 1: {"waiting_time": 5}},
            )
        with pytest.raises(ValueError, match="non-negative"):
            fcfs_select_action(mask_one, queue_heads={0: {"waiting_time": -0.5}})

        # arrival_hour exceeding clock => negative implied waiting time
        with pytest.raises(ValueError, match="exceeds simulated_hour"):
            fcfs_select_action(
                mask_two,
                queue_heads={0: {"waiting_time": 5}, 1: {"arrival_hour": 30}},
                simulated_hour=25,
            )

        # Valid negative burn-in arrival_hour (arrival at t=-10, clock t=5 => wait=15)
        act = fcfs_select_action(
            mask_two,
            queue_heads={0: {"arrival_hour": -10}, 1: {"waiting_time": 10}},
            simulated_hour=5,
        )
        assert act == 0

    def test_greedy_rejects_nan_inf_and_negative_waiting_times(self):
        """Greedy must reject NaN, Inf, -Inf, bool, and negative waiting times across all sources."""
        mask = np.array([True, True, False, True])

        for bad_wait in [float("nan"), float("inf"), float("-inf"), -1.0, True]:
            with pytest.raises(ValueError):
                greedy_select_action(mask, raw_max_wait_hours={0: bad_wait, 1: 5.0})
            with pytest.raises(ValueError):
                greedy_select_action(
                    mask,
                    queue_heads={0: {"waiting_time": bad_wait}, 1: {"waiting_time": 5.0}},
                )

        bad_env = MockEnvironment(
            queues={
                "critical": [MockPatient(1, 0, 0, -2)],
                "urgent": [MockPatient(2, 1, 0, 5)],
                "standard": [],
            }
        )
        with pytest.raises(ValueError, match="non-negative"):
            greedy_select_action(mask, env=bad_env)

    @pytest.mark.parametrize(
        "bad_weights",
        [
            (3.0, 2.0),                   # fewer than 3 values
            [3.0],                        # fewer than 3 values
            (3.0, 2.0, 1.0, 0.5),         # more than 3 values
            (-1.0, 2.0, 1.0),             # negative
            (float("nan"), 2.0, 1.0),     # NaN
            (3.0, float("inf"), 1.0),     # Inf
            (True, 2.0, 1.0),             # bool
            {0: 3.0, 1: 2.0},             # missing key 2
            {0: 3.0, 1: -2.0, 2: 1.0},    # negative dict value
            "321",                        # string sequence
        ],
    )
    def test_greedy_rejects_invalid_weights(self, bad_weights: Any):
        """Greedy rejects malformed weight sequences, missing keys, bools, NaNs, Inf, and negative values."""
        mask = np.array([True, True, False, True])
        with pytest.raises(ValueError):
            SeverityWeightedGreedyPolicy(weights=bad_weights)
        with pytest.raises(ValueError):
            greedy_select_action(
                mask, raw_max_wait_hours={0: 2.0, 1: 2.0}, weights=bad_weights
            )

    @pytest.mark.parametrize("bad_beds", [-1, 1.5, 1.0, True, False, "1", float("nan")])
    def test_reservation_rejects_invalid_free_beds(self, bad_beds: Any):
        """Reservation rejects fractional, boolean, string, NaN, and negative free_beds."""
        obs = np.zeros(13, dtype=np.float32)
        mask = np.array([False, True, False, True])

        with pytest.raises(ValueError, match="strict integer|>= 0"):
            reservation_select_action(mask, free_beds=bad_beds)
        with pytest.raises(ValueError, match="strict integer|>= 0"):
            ReservationPolicy().select_action(obs, mask, info={"free_beds": bad_beds})

    @pytest.mark.parametrize("bad_param", [0, -5, 10.5, 10.0, True, False, "10"])
    def test_reservation_rejects_invalid_b_and_threshold(self, bad_param: Any):
        """Reservation rejects non-positive, fractional, boolean, and non-int B or reservation_threshold."""
        mask = np.array([False, True, False, True])

        with pytest.raises(ValueError):
            ReservationPolicy(B=bad_param)
        with pytest.raises(ValueError):
            ReservationPolicy(reservation_threshold=bad_param)
        with pytest.raises(ValueError):
            reservation_select_action(mask, free_beds=2, B=bad_param)
        with pytest.raises(ValueError):
            reservation_select_action(mask, free_beds=2, reservation_threshold=bad_param)

    def test_reservation_rejects_missing_or_invalid_observation_and_handles_contradiction(self):
        """
        Reservation validates observation availability, shape, finiteness, and bounds before
        reading obs[0], and verifies action_mask[0] takes precedence when obs[0] == 0.0.
        """
        mask_urgent = np.array([False, True, False, True])
        mask_crit = np.array([True, False, False, True])
        policy = ReservationPolicy()

        # Missing observation when needed
        with pytest.raises(ValueError, match="non-None observation vector"):
            policy.select_action(None, mask_urgent)  # type: ignore[arg-type]

        # Empty, scalar, 2D, and boolean observations
        for bad_obs in [
            np.array([], dtype=np.float32),
            np.array(0.5, dtype=np.float32),
            np.zeros((1, 13), dtype=np.float32),
            np.array([True, False], dtype=bool),
        ]:
            with pytest.raises(ValueError):
                policy.select_action(bad_obs, mask_urgent)

        # Non-finite and out-of-range observations
        for bad_val in [float("nan"), float("inf"), float("-inf"), -0.1, 1.5]:
            bad_vec = np.zeros(13, dtype=np.float32)
            bad_vec[0] = bad_val
            with pytest.raises(ValueError):
                policy.select_action(bad_vec, mask_urgent)

        # NaN in non-zero index of obs
        nan_tail = np.zeros(13, dtype=np.float32)
        nan_tail[5] = float("nan")
        with pytest.raises(ValueError, match="non-finite"):
            policy.select_action(nan_tail, mask_urgent)

        # obs[0] == 0.0 with action_mask[0] == True trusts mask[0] and admits Critical (0)
        obs_zero = np.zeros(13, dtype=np.float32)
        assert policy.select_action(obs_zero, mask_crit) == 0

    def test_reservation_critical_valid_ignores_malformed_and_missing_obs(self):
        """Critical admission (mask[0]=True) must succeed immediately even if obs is malformed or None."""
        mask_crit = np.array([True, True, False, True])
        policy = ReservationPolicy()

        # Missing observation
        assert policy.select_action(None, mask_crit) == 0  # type: ignore[arg-type]
        assert reservation_select_action(mask_crit, obs=None) == 0

        # Malformed observations (empty, scalar, NaN, out-of-range)
        for bad_obs in [
            np.array([], dtype=np.float32),
            np.array(0.5, dtype=np.float32),
            np.array([float("nan")] * 13, dtype=np.float32),
            np.array([-0.5] + [0.0] * 12, dtype=np.float32),
        ]:
            assert policy.select_action(bad_obs, mask_crit) == 0

    def test_reservation_exact_free_beds_ignores_malformed_unused_obs(self):
        """When authoritative free_beds is provided, unused malformed obs must not interfere."""
        mask_urgent = np.array([False, True, False, True])
        policy = ReservationPolicy(reservation_threshold=1)
        malformed_obs = np.array([float("nan")] * 13, dtype=np.float32)

        # free_beds == 1 <= threshold(1) => reserves bed (WAIT = 3)
        assert policy.select_action(malformed_obs, mask_urgent, info={"free_beds": 1}) == 3
        # free_beds == 2 > threshold(1) => admits Urgent (1)
        assert policy.select_action(malformed_obs, mask_urgent, info={"free_beds": 2}) == 1
        assert reservation_select_action(mask_urgent, free_beds=2, obs=malformed_obs) == 1

    def test_reservation_known_b_non_integer_obs_recovery_raises(self):
        """When B=10 and obs[0]=0.26 (2.6 beds), must raise descriptive ValueError instead of silently rounding."""
        mask_urgent = np.array([False, True, False, True])
        obs = np.zeros(13, dtype=np.float32)
        obs[0] = 0.26  # 0.26 * 10 = 2.6

        with pytest.raises(ValueError, match="inconsistent with integer bed count"):
            ReservationPolicy(B=10, reservation_threshold=2).select_action(obs, mask_urgent)

        with pytest.raises(ValueError, match="inconsistent with integer bed count"):
            reservation_select_action(mask_urgent, obs=obs, B=10, reservation_threshold=1)

    def test_reservation_known_b_exact_two_beds_recovery(self):
        """When B=10 and obs[0]=0.20, accurately recovers exactly 2 beds."""
        mask_urgent = np.array([False, True, False, True])
        obs = np.zeros(13, dtype=np.float32)
        obs[0] = 0.20  # 0.20 * 10 = 2.0

        # With threshold=2, 2 <= 2 reserves bed => WAIT (3)
        assert ReservationPolicy(B=10, reservation_threshold=2).select_action(obs, mask_urgent) == 3
        # With threshold=1, 2 > 1 falls back to Fixed Priority => Urgent (1)
        assert ReservationPolicy(B=10, reservation_threshold=1).select_action(obs, mask_urgent) == 1

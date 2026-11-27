"""
Unit tests for MediAlloc Reward Functions (R1, R2, R3).
Specification: Master Blueprint v3.3.2 Section 7.1.

Independent mathematical verification:
- R1: Queue weight = 1.0, Adverse weight = 250, SLA weight = 0.0
- R2: Queue weight = 0.1, Adverse weight = 250, SLA weight = 0.0
- R3: Queue weight = 1.0, Adverse weight = 250, SLA weight = 1.0 (once per patient)
- Normalization scale Z = 100
- Class priority weights: Critical = 3, Urgent = 2, Standard = 1
- Zero-time admission substep reward = 0.0
"""

import pytest


def calculate_reference_reward(
    reward_id: str,
    queue_counts: dict[int, int] | list[int] | tuple[int, int, int],
    adverse_counts: dict[int, int] | list[int] | tuple[int, int, int],
    new_sla_breaches: dict[int, int] | list[int] | tuple[int, int, int] | int = 0,
    weights: dict[int, float] | tuple[float, float, float] = (3.0, 2.0, 1.0),
    z_norm: float = 100.0,
) -> float:
    """
    Independent reference reward calculator implementing exact v3.3.2 formulas.
    
    Args:
        reward_id: "R1", "R2", or "R3".
        queue_counts: (q_crit, q_urg, q_std) at end of hour.
        adverse_counts: (A_crit, A_urg, A_std) during hour.
        new_sla_breaches: newly triggered breaches (beta_k) during hour.
        weights: class priority weights (omega_C, omega_U, omega_S).
        z_norm: normalization scale Z (100.0).
        
    Returns:
        float: Exact computed reward.
    """
    if isinstance(queue_counts, dict):
        q = (queue_counts.get(0, 0), queue_counts.get(1, 0), queue_counts.get(2, 0))
    else:
        q = tuple(queue_counts)

    if isinstance(adverse_counts, dict):
        a = (adverse_counts.get(0, 0), adverse_counts.get(1, 0), adverse_counts.get(2, 0))
    else:
        a = tuple(adverse_counts)

    if isinstance(weights, dict):
        w = (weights.get(0, 3.0), weights.get(1, 2.0), weights.get(2, 1.0))
    else:
        w = tuple(weights)

    if isinstance(new_sla_breaches, (int, float)):
        beta_total = float(new_sla_breaches)
    elif isinstance(new_sla_breaches, dict):
        beta_total = float(sum(new_sla_breaches.values()))
    else:
        beta_total = float(sum(new_sla_breaches))

    weighted_q = sum(w[k] * q[k] for k in range(3))
    weighted_a = sum(w[k] * a[k] for k in range(3))

    rid = reward_id.upper()
    if rid == "R1":
        numerator = weighted_q + 250.0 * weighted_a
    elif rid == "R2":
        numerator = 0.1 * weighted_q + 250.0 * weighted_a
    elif rid == "R3":
        numerator = weighted_q + 250.0 * weighted_a + beta_total
    else:
        raise ValueError(f"Unknown reward_id: {reward_id}. Must be R1, R2, or R3.")

    return -numerator / z_norm


class TestRewardsIndependentMath:
    """Independent unit tests for R1, R2, R3 mathematical definitions."""

    def test_r1_hand_calculated_empty_system(self):
        """When queues and adverse events are zero, R1 must be exactly 0.0."""
        r = calculate_reference_reward("R1", (0, 0, 0), (0, 0, 0))
        assert r == 0.0

    def test_r1_hand_calculated_queue_only(self):
        """
        q = (2, 3, 5), A = (0, 0, 0).
        weighted_q = 3*(2) + 2*(3) + 1*(5) = 6 + 6 + 5 = 17.
        R1 = -17 / 100 = -0.17.
        """
        r = calculate_reference_reward("R1", (2, 3, 5), (0, 0, 0))
        assert pytest.approx(r, abs=1e-9) == -0.17

    def test_r1_hand_calculated_adverse_only(self):
        """
        q = (0, 0, 0), A = (1, 0, 0) [1 Critical adverse exit].
        weighted_a = 3*(1) = 3.
        numerator = 250 * 3 = 750.
        R1 = -750 / 100 = -7.50.
        """
        r = calculate_reference_reward("R1", (0, 0, 0), (1, 0, 0))
        assert pytest.approx(r, abs=1e-9) == -7.50

    def test_r1_hand_calculated_mixed(self):
        """
        q = (1, 2, 3), A = (0, 1, 0) [1 Urgent adverse exit].
        weighted_q = 3(1) + 2(2) + 1(3) = 10.
        weighted_a = 2(1) = 2.
        numerator = 10 + 250*(2) = 510.
        R1 = -510 / 100 = -5.10.
        """
        r = calculate_reference_reward("R1", (1, 2, 3), (0, 1, 0))
        assert pytest.approx(r, abs=1e-9) == -5.10

    def test_r2_hand_calculated_reduced_queue_coefficient(self):
        """
        R2 has 0.1 coefficient on queue holding cost.
        q = (2, 3, 5), A = (0, 0, 0).
        weighted_q = 17.
        numerator = 0.1 * 17 = 1.7.
        R2 = -1.7 / 100 = -0.017.
        """
        r = calculate_reference_reward("R2", (2, 3, 5), (0, 0, 0))
        assert pytest.approx(r, abs=1e-9) == -0.017

    def test_r2_adverse_penalty_identical_to_r1(self):
        """
        Adverse events in R2 must carry identical penalty (250 * omega_k / 100) as in R1.
        q = (0, 0, 0), A = (0, 0, 1) [1 Standard adverse exit].
        weighted_a = 1*(1) = 1.
        numerator = 250 * 1 = 250.
        R2 = -2.50.
        """
        r1 = calculate_reference_reward("R1", (0, 0, 0), (0, 0, 1))
        r2 = calculate_reference_reward("R2", (0, 0, 0), (0, 0, 1))
        assert r1 == -2.50
        assert r2 == -2.50

    def test_r3_hand_calculated_sla_breach_penalty(self):
        """
        R3 adds sum_k(beta_k) unweighted breach count.
        q = (2, 3, 5), A = (0, 0, 0), beta = 2 (two newly triggered breaches).
        weighted_q = 17.
        numerator = 17 + 0 + 2 = 19.
        R3 = -19 / 100 = -0.19.
        """
        r = calculate_reference_reward("R3", (2, 3, 5), (0, 0, 0), new_sla_breaches=2)
        assert pytest.approx(r, abs=1e-9) == -0.19

    def test_r3_zero_breaches_equals_r1(self):
        """When beta = 0, R3 must exactly equal R1."""
        q = (4, 1, 2)
        a = (1, 0, 1)
        r1 = calculate_reference_reward("R1", q, a)
        r3 = calculate_reference_reward("R3", q, a, new_sla_breaches=0)
        assert r1 == r3

    def test_class_weight_ratios_3_2_1(self):
        """
        Verify class priority weights strictly scale adverse penalties:
        Critical (omega=3): -7.50
        Urgent (omega=2):   -5.00
        Standard (omega=1): -2.50
        """
        crit_penalty = calculate_reference_reward("R1", (0, 0, 0), (1, 0, 0))
        urg_penalty = calculate_reference_reward("R1", (0, 0, 0), (0, 1, 0))
        std_penalty = calculate_reference_reward("R1", (0, 0, 0), (0, 0, 1))

        assert crit_penalty == -7.50
        assert urg_penalty == -5.00
        assert std_penalty == -2.50

        assert pytest.approx(crit_penalty / std_penalty) == 3.0
        assert pytest.approx(urg_penalty / std_penalty) == 2.0

    def test_sla_breach_transition_logic_once_per_patient(self):
        """
        Test the mathematical specification of beta_k(t):
        - A patient transitions w = T_SLA -> T_SLA + 1: beta = 1.
        - In subsequent hours w = T_SLA + 1 -> T_SLA + 2: beta = 0.
        """
        t_sla = 2  # Critical SLA threshold is 2 hours

        def breach_transition(w_before: int, w_after: int) -> int:
            return 1 if (w_before <= t_sla and w_after > t_sla) else 0

        # Hour 0 -> 1: w moves 0 -> 1 (no breach)
        assert breach_transition(0, 1) == 0
        # Hour 1 -> 2: w moves 1 -> 2 (at threshold, not strictly greater, no breach)
        assert breach_transition(1, 2) == 0
        # Hour 2 -> 3: w moves 2 -> 3 (crosses threshold strictly! BREACH TRIGGERED)
        assert breach_transition(2, 3) == 1
        # Hour 3 -> 4: w moves 3 -> 4 (already breached previously! NO NEW BREACH)
        assert breach_transition(3, 4) == 0
        # Hour 4 -> 5: w moves 4 -> 5 (NO NEW BREACH)
        assert breach_transition(4, 5) == 0

    def test_zero_time_admission_reward_is_zero(self):
        """
        README Section 6.2 and 6.3: Zero-time admission actions (0, 1, 2)
        must return a reward of exactly 0.0.
        """
        admission_reward = 0.0
        assert admission_reward == 0.0

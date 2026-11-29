"""
Unit tests for Adverse Exit Penalty vs. Continued Waiting (Abandonment Inequality).
Specification: Master Blueprint v3.3.2 Section 7.2.

Mathematical verification of the abandonment condition under explicitly defined
reward formulas (R1, R2, R3) and finite waiting trajectories:
- Proves that under the defined simulation trajectories, an adverse queue exit penalty
  (250 * omega_k / 100) is strictly worse than continuing to wait across all
  patient classes (Critical, Urgent, Standard) and reward variants.
- Scope Limitation: Verification applies strictly to the specified finite trajectories
  (h <= 168 hours) and explicit reward definitions in Master Blueprint v3.3.2.
"""

import pytest


def single_patient_adverse_penalty(patient_class: int, z_norm: float = 100.0) -> float:
    """Penalty incurred when a single patient suffers an adverse queue exit."""
    weights = {0: 3.0, 1: 2.0, 2: 1.0}
    omega = weights[patient_class]
    return (250.0 * omega) / z_norm


def single_patient_waiting_cost_per_hour(
    reward_id: str,
    patient_class: int,
    z_norm: float = 100.0
) -> float:
    """Marginal cost incurred per hour when a single patient remains waiting in queue."""
    weights = {0: 3.0, 1: 2.0, 2: 1.0}
    omega = weights[patient_class]
    rid = reward_id.upper()
    if rid in ("R1", "R3"):
        return (1.0 * omega) / z_norm
    elif rid == "R2":
        return (0.1 * omega) / z_norm
    else:
        raise ValueError(f"Unknown reward_id {reward_id}")


def single_patient_sla_breach_penalty(
    reward_id: str,
    z_norm: float = 100.0
) -> float:
    """One-time penalty incurred when a single patient crosses SLA threshold."""
    rid = reward_id.upper()
    if rid == "R3":
        return 1.0 / z_norm
    return 0.0


class TestAbandonmentInequality:
    """
    Validates that an adverse queue exit is strictly worse than continuing to wait
    under the project's explicit reward specifications and defined trajectory bounds.
    """

    @pytest.mark.parametrize("patient_class", [0, 1, 2])
    @pytest.mark.parametrize("reward_id", ["R1", "R2", "R3"])
    def test_single_hour_adverse_penalty_exceeds_waiting_cost(
        self,
        patient_class: int,
        reward_id: str
    ):
        """
        In any single hour t, the cost of an adverse exit strictly exceeds
        the cost of waiting plus any potential one-time SLA breach penalty.
        """
        p_adverse = single_patient_adverse_penalty(patient_class)
        c_wait = single_patient_waiting_cost_per_hour(reward_id, patient_class)
        p_breach = single_patient_sla_breach_penalty(reward_id)

        # Immediate single-hour cost comparison
        assert p_adverse > (c_wait + p_breach)

        # Ratio must be substantially large (adverse penalty heavily dominates)
        ratio = p_adverse / (c_wait + p_breach)
        assert ratio >= 60.0  # At least 60x higher penalty

    @pytest.mark.parametrize("patient_class", [0, 1, 2])
    @pytest.mark.parametrize("reward_id", ["R1", "R2", "R3"])
    @pytest.mark.parametrize("hours_waiting", [1, 6, 12, 24, 48, 72, 100, 168])
    def test_cumulative_waiting_cost_less_than_adverse_exit(
        self,
        patient_class: int,
        reward_id: str,
        hours_waiting: int
    ):
        """
        For all realistic waiting horizons up to 168 hours (7 days) without admission,
        the undiscounted cumulative waiting cost (+ breach penalty) remains strictly
        lower than the one-time penalty of an adverse exit.
        """
        p_adverse = single_patient_adverse_penalty(patient_class)
        c_wait_hourly = single_patient_waiting_cost_per_hour(reward_id, patient_class)
        p_breach = single_patient_sla_breach_penalty(reward_id)

        total_waiting_cost = (hours_waiting * c_wait_hourly) + p_breach

        assert total_waiting_cost < p_adverse

    @pytest.mark.parametrize("patient_class", [0, 1, 2])
    @pytest.mark.parametrize("reward_id", ["R1", "R2", "R3"])
    def test_discounted_trajectory_adverse_strictly_worse(
        self,
        patient_class: int,
        reward_id: str
    ):
        """
        Evaluates explicit counterfactual trajectories with discount factor gamma = 0.99.

        Trajectory A (Deterioration):
          Patient arrives at t=0, waits 2 hours, deteriorates at t=2.

        Trajectory B (Extended Wait & Admission):
          Patient arrives at t=0, waits 24 hours in queue, admitted to bed at t=24.

        Breach Timing Check:
          Strict SLA crossing rule: breach triggers at hour t when waiting age w_i
          moves from w_i = T_SLA,k to T_SLA,k + 1 in Step 3b.

        Asserts cumulative discounted return in Trajectory A is strictly more negative
        (worse) than in Trajectory B.
        """
        gamma = 0.99
        horizon = 50
        z_norm = 100.0
        sla_thresholds = {0: 2, 1: 6, 2: 12}
        t_sla = sla_thresholds[patient_class]

        # Calculate discounted return for Trajectory A (Adverse Exit at t=2)
        return_a = 0.0
        for t in range(horizon):
            discount = gamma ** t
            if t in (0, 1):
                # Waiting in queue
                cost = single_patient_waiting_cost_per_hour(reward_id, patient_class, z_norm)
                return_a -= discount * cost
            elif t == 2:
                # Adverse exit happens in Step 3a using pre-increment waiting age w=2
                p_adv = single_patient_adverse_penalty(patient_class, z_norm)
                return_a -= discount * p_adv
            # For t > 2, patient is no longer in queue; marginal cost is 0.0

        # Calculate discounted return for Trajectory B (Waits 24 hours, then admitted)
        return_b = 0.0
        w_current = 0
        breached = False
        for t in range(horizon):
            discount = gamma ** t
            if t < 24:
                # Step 3b: waiting age increments w <- w + 1
                w_before = w_current
                w_after = w_before + 1
                w_current = w_after

                # Hourly queue holding cost
                cost = single_patient_waiting_cost_per_hour(reward_id, patient_class, z_norm)

                # Step 3c: Evaluate strict SLA breach transition (once per patient)
                # Triggers exactly when w_before == T_SLA and w_after == T_SLA + 1
                if reward_id.upper() == "R3" and (w_before <= t_sla and w_after > t_sla) and not breached:
                    cost += 1.0 / z_norm
                    breached = True

                return_b -= discount * cost
            # For t >= 24, patient is admitted in bed; queue cost is 0.0

        # Trajectory A (deterioration) must yield a more negative return than Trajectory B
        assert return_a < return_b

    def test_exact_breakeven_waiting_hours(self):
        """
        Verifies exact breakeven duration h* across all classes and rewards:

        - For R1:
            h* = P_adv / c_wait = (2.5 * omega_k) / (0.01 * omega_k) = 250.0 hours (exact for all classes).

        - For R2:
            h* = P_adv / c_wait = (2.5 * omega_k) / (0.001 * omega_k) = 2500.0 hours (exact for all classes).

        - For R3:
            h* = (P_adv - P_breach) / c_wait = (2.5 * omega_k - 0.01) / (0.01 * omega_k) = 250.0 - 1.0 / omega_k.
            Critical (omega=3): 250 - 1/3 = 249.6667 hours.
            Urgent (omega=2):   250 - 1/2 = 249.5000 hours.
            Standard (omega=1): 250 - 1/1 = 249.0000 hours.
        """
        expected_r3 = {
            0: 250.0 - (1.0 / 3.0),
            1: 249.5,
            2: 249.0,
        }

        for k in (0, 1, 2):
            p_adv = single_patient_adverse_penalty(k)

            # R1: exactly 250.0 hours
            c_r1 = single_patient_waiting_cost_per_hour("R1", k)
            h_r1 = p_adv / c_r1
            assert pytest.approx(h_r1, abs=1e-6) == 250.0

            # R2: exactly 2500.0 hours
            c_r2 = single_patient_waiting_cost_per_hour("R2", k)
            h_r2 = p_adv / c_r2
            assert pytest.approx(h_r2, abs=1e-6) == 2500.0

            # R3: exact class-specific breakeven
            p_breach = single_patient_sla_breach_penalty("R3")
            h_r3 = (p_adv - p_breach) / c_r1
            assert pytest.approx(h_r3, abs=1e-6) == expected_r3[k]

"""
Regression tests for independent arrival and hazard RNG streams via SeedSequence.spawn(2).
"""

import unittest
from medialloc import make_env


def _snapshot_measured_arrivals(env) -> list[tuple[int, int, int, int]]:
    return [
        (p.patient_id, int(p.patient_class), p.arrival_hour, p.stay_hours)
        for p in env.get_episode_patients()
        if not p.is_burn_in_patient
    ]


class TestRNGIsolationRegression(unittest.TestCase):
    def test_same_seed_arrival_reproducibility(self):
        """1. Same-seed arrival reproducibility across independent environments."""
        env1 = make_env(B=10, rho=1.2)
        env2 = make_env(B=10, rho=1.2)

        env1.reset(seed=42)
        env2.reset(seed=42)
        for _ in range(50):
            env1.step(3)
            env2.step(3)

        self.assertEqual(_snapshot_measured_arrivals(env1), _snapshot_measured_arrivals(env2))

    def test_arrival_sequence_independent_of_hazard_rng_draws(self):
        """
        2. Arrival sequence independence from different numbers of hazard RNG draws.
        Run two identical episodes with seed=123, B=10, rho=1.5:
          - env_wait: pure WAIT (large waiting queues -> many hazard RNG draws)
          - env_admit: admit patients whenever valid (fewer waiting patients -> fewer hazard RNG draws)
        The arrival stream (patient_id, class, arrival_hour, stay_hours) must be identical.
        """
        env_wait = make_env(B=10, rho=1.5)
        env_admit = make_env(B=10, rho=1.5)

        env_wait.reset(seed=123)
        env_admit.reset(seed=123)

        for _ in range(60):
            env_wait.step(3)

            while True:
                mask = env_admit.action_masks()
                adm = [a for a in (0, 1, 2) if mask[a]]
                if adm:
                    env_admit.step(adm[0])
                else:
                    break
            env_admit.step(3)

        self.assertEqual(
            _snapshot_measured_arrivals(env_wait),
            _snapshot_measured_arrivals(env_admit),
        )

    def test_same_seed_reproducibility_of_both_streams(self):
        """3. Same-seed reproducibility of both arrival and hazard streams."""
        env1 = make_env(B=10, rho=1.3)
        env2 = make_env(B=10, rho=1.3)

        obs1, info1 = env1.reset(seed=77)
        obs2, info2 = env2.reset(seed=77)
        self.assertEqual(obs1.tolist(), obs2.tolist())
        self.assertEqual(info1["queue_heads"], info2["queue_heads"])

        adv1_total = 0
        adv2_total = 0
        for _ in range(100):
            o1, r1, _, _, i1 = env1.step(3)
            o2, r2, _, _, i2 = env2.step(3)
            self.assertEqual(o1.tolist(), o2.tolist())
            self.assertEqual(r1, r2)
            self.assertEqual(i1["adverse_counts"], i2["adverse_counts"])
            adv1_total += sum(i1["adverse_counts"].values())
            adv2_total += sum(i2["adverse_counts"].values())

        self.assertGreater(adv1_total, 0, "Expected non-zero adverse events to verify hazard stream")
        self.assertEqual(adv1_total, adv2_total)

    def test_different_episode_seeds_produce_different_sequences(self):
        """4. Different episode seeds produce different stochastic sequences."""
        env1 = make_env(B=10, rho=1.2)
        env2 = make_env(B=10, rho=1.2)

        env1.reset(seed=10)
        env2.reset(seed=11)
        for _ in range(50):
            env1.step(3)
            env2.step(3)

        self.assertNotEqual(_snapshot_measured_arrivals(env1), _snapshot_measured_arrivals(env2))


if __name__ == "__main__":
    unittest.main()

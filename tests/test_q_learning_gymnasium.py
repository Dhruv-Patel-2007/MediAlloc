"""Standalone M3-contributed Q-Learning & Gymnasium integration tests for M2."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pytest

from medialloc.agents.q_learning import (
    QLearningAgent,
    QLearningConfig,
    discretize_observation,
    validate_action_mask,
)


def _make_obs(free_beds: int = 2, bed_capacity: int = 10) -> np.ndarray:
    obs = np.zeros(13, dtype=np.float32)
    obs[0] = float(free_beds) / float(bed_capacity)
    obs[1] = float(bed_capacity - free_beds) / float(bed_capacity)
    return obs


class _TinyDeterministicEnv(gym.Env):
    """Minimal Gymnasium environment for fast deterministic Q-Learning unit tests."""

    def __init__(self, B: int = 10, reward_id: str = "R1", **_kwargs: Any) -> None:
        super().__init__()
        self.B = int(B)
        self.reward_id = reward_id
        self.observation_space = spaces.Box(low=0.0, high=3.0, shape=(13,), dtype=np.float32)
        self.action_space = spaces.Discrete(4)
        self._step_count = 0

    def action_masks(self) -> np.ndarray:
        return np.array([True, False, True, True], dtype=bool)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        if options and ("bed_capacity" in options or "B" in options):
            self.B = int(options.get("bed_capacity", options.get("B")))
        self._step_count = 0
        return _make_obs(free_beds=2, bed_capacity=self.B), {
            "action_mask": self.action_masks(),
            "bed_capacity": self.B,
        }

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        self._step_count += 1
        truncated = self._step_count >= 2
        obs = _make_obs(free_beds=1, bed_capacity=self.B)
        return obs, -1.0, False, truncated, {
            "action_mask": self.action_masks(),
            "bed_capacity": self.B,
        }


# ---------------------------------------------------------------------------
# TEST 1 — Masked Bellman updates
# ---------------------------------------------------------------------------


def test_masked_bellman_update_excludes_invalid_next_actions() -> None:
    cfg = QLearningConfig(
        alpha=0.1,
        gamma=0.99,
        epsilon_start=1.0,
        epsilon_min=0.05,
        epsilon_decay=0.995,
        seed=42,
    )
    agent = QLearningAgent(cfg)
    obs = _make_obs(free_beds=2, bed_capacity=10)
    next_obs = _make_obs(free_beds=1, bed_capacity=10)

    s = discretize_observation(obs, bed_capacity=10)
    s_next = discretize_observation(next_obs, bed_capacity=10)

    agent.q_table[s, 1] = 1.0
    agent.q_table[s_next, 0] = 1000.0  # Invalid in next_mask -> must be excluded
    agent.q_table[s_next, 2] = 12.0    # Highest valid next-state Q-value
    agent.q_table[s_next, 3] = 4.0

    next_mask = np.array([False, False, True, True], dtype=bool)
    agent.update(
        obs=obs,
        action=1,
        reward=-2.5,
        next_obs=next_obs,
        terminated=False,
        next_mask=next_mask,
        bed_capacity=10,
    )

    expected = 1.0 + 0.1 * (-2.5 + 0.99 * 12.0 - 1.0)
    assert np.isclose(agent.q_table[s, 1], expected, atol=1e-12)


# ---------------------------------------------------------------------------
# TEST 2 — Terminal versus truncation
# ---------------------------------------------------------------------------


def test_terminal_no_bootstrap_vs_truncation_bootstrap() -> None:
    cfg = QLearningConfig(
        alpha=0.1,
        gamma=0.99,
        epsilon_start=1.0,
        epsilon_min=0.05,
        epsilon_decay=0.995,
        seed=42,
    )
    agent = QLearningAgent(cfg)
    obs = _make_obs(free_beds=2, bed_capacity=10)
    next_obs = _make_obs(free_beds=0, bed_capacity=10)

    s = discretize_observation(obs, bed_capacity=10)
    s_next = discretize_observation(next_obs, bed_capacity=10)
    wait_only_mask = np.array([False, False, False, True], dtype=bool)

    agent.q_table[s, 3] = 2.0
    agent.q_table[s, 2] = 2.0
    agent.q_table[s_next, 3] = 500.0

    # Terminal transition: must NOT bootstrap from next_state
    agent.update(obs, 3, -5.0, next_obs, True, wait_only_mask, bed_capacity=10)
    expected_terminal = 2.0 + 0.1 * (-5.0 - 2.0)
    assert np.isclose(agent.q_table[s, 3], expected_terminal, atol=1e-12)

    # Horizon truncation (run_episode passes terminated=False): MUST bootstrap
    agent.update(obs, 2, -5.0, next_obs, False, wait_only_mask, bed_capacity=10)
    expected_truncated = 2.0 + 0.1 * (-5.0 + 0.99 * 500.0 - 2.0)
    assert np.isclose(agent.q_table[s, 2], expected_truncated, atol=1e-12)


# ---------------------------------------------------------------------------
# TEST 3 — Action-mask invariants
# ---------------------------------------------------------------------------


def test_action_mask_invariants_and_wait_requirement() -> None:
    cfg = QLearningConfig(
        alpha=0.1,
        gamma=0.99,
        epsilon_start=0.0,
        epsilon_min=0.0,
        epsilon_decay=1.0,
        seed=123,
    )
    agent = QLearningAgent(cfg)
    obs = _make_obs(free_beds=2, bed_capacity=10)
    s = discretize_observation(obs, bed_capacity=10)

    # Give invalid actions 0 and 2 higher Q-values than valid actions 1 and 3
    agent.q_table[s, 0] = 999.0
    agent.q_table[s, 2] = 500.0
    agent.q_table[s, 1] = 1.0
    agent.q_table[s, 3] = 2.0
    agent.state_visits[s] = 10  # bypass fallback to test learned greedy masking

    mask = np.array([False, True, False, True], dtype=bool)

    # Greedy training selection & deterministic inference must never pick 0 or 2
    assert agent.select_action(obs, mask, bed_capacity=10, deterministic=False) == 3
    assert agent.select_action(obs, mask, bed_capacity=10, deterministic=True, use_fallback=False) == 3
    assert agent.select_action(obs, mask, bed_capacity=10, deterministic=True, use_fallback=True) == 3

    # Exploratory training selection must sample only valid actions {1, 3}
    agent.epsilon = 1.0
    sampled = {
        agent.select_action(obs, mask, bed_capacity=10, deterministic=False)
        for _ in range(40)
    }
    assert sampled.issubset({1, 3})

    # WAIT (index 3) is mandatory in both validator and agent entrypoints
    for valid_mask in ([True, False, False, True], [False, False, False, True]):
        validated = validate_action_mask(valid_mask)
        assert bool(validated[3]) is True

    for invalid_mask in (
        [True, False, False, False],
        [False, False, False, False],
        [True, False, True],
    ):
        with pytest.raises(ValueError):
            validate_action_mask(invalid_mask)

    wait_disabled = np.array([True, False, False, False], dtype=bool)
    with pytest.raises(ValueError):
        agent.select_action(obs, wait_disabled, bed_capacity=10, deterministic=False)
    with pytest.raises(ValueError):
        agent.select_action(obs, wait_disabled, bed_capacity=10, deterministic=True)
    with pytest.raises(ValueError):
        agent.update(obs, 0, 0.0, obs, False, wait_disabled, bed_capacity=10)


# ---------------------------------------------------------------------------
# TEST 4 — Checkpoint round-trip (direct .npz and M4 shared load_checkpoint)
# ---------------------------------------------------------------------------


def test_direct_npz_checkpoint_roundtrip(tmp_path: Path) -> None:
    cfg = QLearningConfig(
        alpha=0.1,
        gamma=0.99,
        epsilon_start=1.0,
        epsilon_min=0.05,
        epsilon_decay=0.995,
        seed=7,
    )
    agent = QLearningAgent(cfg)
    obs = _make_obs(free_beds=2, bed_capacity=10)
    s = discretize_observation(obs, bed_capacity=10)
    agent.q_table[s, 0] = 3.25
    agent.state_visits[s] = 8
    agent.env_steps = 15
    agent.train_steps = 15
    agent.decay_epsilon()

    ckpt_path = agent.save(tmp_path / "direct_q.npz")
    loaded = QLearningAgent.load(ckpt_path)

    assert isinstance(loaded, QLearningAgent)
    assert np.array_equal(loaded.q_table, agent.q_table)
    assert np.array_equal(loaded.state_visits, agent.state_visits)
    assert np.isclose(loaded.epsilon, agent.epsilon)
    assert loaded.env_steps == 15 and loaded.train_steps == 15
    assert loaded.rng.bit_generator.state == agent.rng.bit_generator.state

    mask = np.array([True, True, False, True], dtype=bool)
    assert loaded.select_action(obs, mask, bed_capacity=10, deterministic=True) == 0


def test_shared_m4_checkpoint_roundtrip(tmp_path: Path) -> None:
    ckpt_mod = pytest.importorskip(
        "medialloc.training.checkpoint",
        reason="M4 shared checkpoint module is not present on standalone feat/q-learning.",
    )
    cfg = QLearningConfig(
        alpha=0.1,
        gamma=0.99,
        epsilon_start=1.0,
        epsilon_min=0.05,
        epsilon_decay=0.995,
        seed=42,
    )
    agent = QLearningAgent(cfg)
    agent.q_table[12, 3] = -4.5
    agent.state_visits[12] = 6
    agent.env_steps = 20
    agent.train_steps = 20

    model_path = tmp_path / "expA_R1_seed42.npz"
    meta = ckpt_mod.build_checkpoint_metadata(
        algorithm="q_learning",
        reward_id="R1",
        experiment="A",
        training_run_seed=42,
        training_episodes_completed=5,
        training_steps=20,
        model_path=model_path,
        training_complete=True,
    )
    saved_model, saved_meta = ckpt_mod.save_checkpoint(agent, model_path, meta)
    assert saved_model.exists() and saved_meta.exists()

    loaded_agent, loaded_meta = ckpt_mod.load_checkpoint(
        saved_model, require_training_complete=True
    )
    assert isinstance(loaded_agent, QLearningAgent)
    assert loaded_meta.algorithm == "q_learning"
    assert loaded_meta.training_complete is True
    assert loaded_meta.training_run_seed == 42
    assert np.array_equal(loaded_agent.q_table, agent.q_table)
    assert np.array_equal(loaded_agent.state_visits, agent.state_visits)


# ---------------------------------------------------------------------------
# TEST 5 — Unseen-seed inference immutability
# ---------------------------------------------------------------------------


def test_unseen_seed_inference_immutability_and_manifest_contract(tmp_path: Path) -> None:
    pytest.importorskip(
        "medialloc.training._common",
        reason="M4 _common module is not present on standalone feat/q-learning.",
    )
    ckpt_mod = pytest.importorskip(
        "medialloc.training.checkpoint",
        reason="M4 checkpoint module is not present on standalone feat/q-learning.",
    )
    from medialloc.evaluation.evaluate_q_learning import evaluate_q_learning

    manifest_path = Path("data/scenario_manifests/test_manifest.json")
    if not manifest_path.exists():
        pytest.skip("test_manifest.json not found in workspace.")
    with manifest_path.open("r", encoding="utf-8") as handle:
        test_scenarios = json.load(handle)["scenarios"]
    target_seed = int(test_scenarios[0]["scenario_seed"])

    cfg = QLearningConfig(
        alpha=0.1,
        gamma=0.99,
        epsilon_start=1.0,
        epsilon_min=0.05,
        epsilon_decay=0.995,
        seed=42,
    )
    agent = QLearningAgent(cfg)
    agent.q_table[0, 3] = -1.25
    agent.state_visits[0] = 7
    q_before = agent.q_table.copy()
    visits_before = agent.state_visits.copy()

    model_path = tmp_path / "expA_R1_seed42_best.npz"
    meta = ckpt_mod.build_checkpoint_metadata(
        algorithm="q_learning",
        reward_id="R1",
        experiment="A",
        training_run_seed=42,
        training_episodes_completed=3,
        training_steps=10,
        model_path=model_path,
        training_complete=True,
    )
    saved_model, _ = ckpt_mod.save_checkpoint(agent, model_path, meta)

    # Bare unseen_seeds without manifest must fail early
    with pytest.raises(ValueError, match="manifest_path"):
        evaluate_q_learning(saved_model, unseen_seeds=[target_seed])

    # Manifest-backed test evaluation must succeed without modifying Q-table or visits
    result = evaluate_q_learning(
        saved_model,
        manifest_path=manifest_path,
        unseen_seeds=[target_seed],
        use_fallback=True,
        require_training_complete=True,
        seed_role="test",
    )
    assert result["num_scenarios"] == 1
    assert result["inference_steps"] > 0

    reloaded = QLearningAgent.load(saved_model)
    assert np.array_equal(reloaded.q_table, q_before)
    assert np.array_equal(reloaded.state_visits, visits_before)


# ---------------------------------------------------------------------------
# TEST 6 — Epsilon schedule
# ---------------------------------------------------------------------------


def test_epsilon_schedule_decays_once_per_episode_and_not_during_inference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = QLearningConfig(
        alpha=0.1,
        gamma=0.99,
        epsilon_start=1.0,
        epsilon_min=0.05,
        epsilon_decay=0.995,
        seed=42,
    )
    agent = QLearningAgent(cfg)
    for k in (1, 2, 3):
        eps = agent.decay_epsilon()
        assert np.isclose(eps, 1.0 * (0.995 ** k), atol=1e-12)

    pytest.importorskip(
        "medialloc.training._common",
        reason="M4 _common module is not present on standalone feat/q-learning.",
    )
    from medialloc.training.train_q_learning import QLearningTrainConfig, train_q_learning
    from medialloc.evaluation.evaluate_q_learning import evaluate_q_learning

    decay_calls: list[float] = []
    orig_decay = QLearningAgent.decay_epsilon

    def _tracked_decay(self: QLearningAgent) -> float:
        val = orig_decay(self)
        decay_calls.append(val)
        return val

    monkeypatch.setattr(QLearningAgent, "decay_epsilon", _tracked_decay)

    train_res = train_q_learning(
        QLearningTrainConfig(
            experiment="A",
            reward_id="R1",
            training_run_seed=42,
            num_episodes=3,
            eval_freq_episodes=3,
            output_dir=str(tmp_path / "models"),
            log_dir=str(tmp_path / "logs"),
            allow_unfrozen=True,
            smoke_test=True,
        ),
        q_learning_cfg=QLearningConfig(
            alpha=0.1,
            gamma=0.99,
            epsilon_start=1.0,
            epsilon_min=0.05,
            epsilon_decay=0.995,
            seed=42,
        ),
        env_factory=_TinyDeterministicEnv,
        validation_scenarios=[{"seed": 100001, "B": 10, "rho": 0.9}],
    )

    assert len(decay_calls) == 3
    for idx, val in enumerate(decay_calls, start=1):
        assert np.isclose(val, 1.0 * (0.995 ** idx), atol=1e-12)

    # Inference must never invoke decay_epsilon or modify epsilon
    eps_before = QLearningAgent.load(train_res["final_checkpoint_path"]).epsilon
    evaluate_q_learning(
        train_res["final_checkpoint_path"],
        env_factory=_TinyDeterministicEnv,
        scenarios=[{"seed": 200001, "B": 10, "rho": 0.9}],
        require_training_complete=True,
    )
    assert len(decay_calls) == 3
    eps_after = QLearningAgent.load(train_res["final_checkpoint_path"]).epsilon
    assert np.isclose(eps_after, eps_before, atol=1e-12)

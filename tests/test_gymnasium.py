"""Mandatory Gymnasium, agent masking, checkpoint, and unseen-seed tests (README §13 #8).

Covers all five freeze-gate verification pillars across Q-Learning, DQN, and MaskablePPO:
1. Official `gymnasium.utils.env_checker` checks (mock + wrapper `check_env` and live `ICUEnvironment`).
2. Q-Learning and DQN masked Bellman target verification and horizon-truncation bootstrapping.
3. `MaskablePPO` strict zero probability on invalid actions (`ActionMasker`).
4. Checkpoint `.pt` / `.zip` / `.npz` + `metadata.json` save/load round-trips.
5. Unseen-seed inference without retraining (with zero parameter/Q-table mutation).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import gymnasium as gym
from gymnasium.utils import env_checker
import numpy as np
import pytest
import torch

from medialloc.agents import (
    DQNAgent,
    DQNConfig,
    MaskablePPOAgent,
    PPOConfig,
    validate_action_mask,
)
from medialloc.evaluation.evaluate_dqn import evaluate_dqn
from medialloc.evaluation.evaluate_ppo import evaluate_ppo
from medialloc.training._common import (
    EpisodeSeedStream,
    collect_training_seeds_from_logs,
    load_scenario_manifest,
    resolve_env_factory,
)
from medialloc.training.checkpoint import (
    REQUIRED_METADATA_FIELDS,
    build_checkpoint_metadata,
    load_checkpoint,
    load_metadata,
    save_checkpoint,
    validate_metadata,
)
from medialloc.training.train_dqn import DQNTrainConfig, train_dqn
from medialloc.training.train_ppo import PPOTrainConfig, RandomizedTrainingEnv, train_ppo


class _MockGymICUEnv(gym.Env):
    """Self-contained mock Gymnasium env matching MediAlloc's (13,) float32 + Discrete(4) contract."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        episode_len: int = 6,
        start_all_valid: bool = False,
        B: int = 10,
        **_kwargs: Any,
    ) -> None:
        super().__init__()
        self.observation_space = gym.spaces.Box(
            low=0.0, high=3.0, shape=(13,), dtype=np.float32
        )
        self.action_space = gym.spaces.Discrete(4)
        self.B = int(B)
        self._episode_len = episode_len
        self._start_all_valid = start_all_valid
        self._step_count = 0
        self._rng = np.random.default_rng(0)
        self._mask = np.array([True, False, True, True], dtype=bool)
        self._obs = np.zeros(13, dtype=np.float32)

    def _sample_state(self) -> tuple[np.ndarray, np.ndarray]:
        obs = self._rng.uniform(0.0, 1.0, size=(13,)).astype(np.float32)
        if self._start_all_valid:
            mask = np.array([True, True, True, True], dtype=bool)
        else:
            mask = np.array(
                [
                    bool(self._rng.integers(0, 2)),
                    bool(self._rng.integers(0, 2)),
                    bool(self._rng.integers(0, 2)),
                    True,
                ],
                dtype=bool,
            )
        return obs, mask

    def action_masks(self) -> np.ndarray:
        return self._mask.copy()

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        if options and ("bed_capacity" in options or "B" in options):
            self.B = int(options.get("bed_capacity", options.get("B")))
        self._rng = np.random.default_rng(seed)
        self._step_count = 0
        self._obs, self._mask = self._sample_state()
        return self._obs.copy(), {"action_mask": self._mask.copy(), "bed_capacity": self.B}

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if not self._mask[action]:
            raise ValueError(f"Invalid action {action} for mask {self._mask}")
        self._step_count += 1
        self._obs, self._mask = self._sample_state()
        truncated = self._step_count >= self._episode_len
        reward = -0.05 if action == 3 else 0.0
        info: dict[str, Any] = {"action_mask": self._mask.copy()}
        if truncated:
            info["war"] = 0.04
            info["cohort_counts"] = {
                "measured_arrivals": 20,
                "adverse_by_class": {0: 0, 1: 0, 2: 0},
                "adherent_by_class": {0: 8, 1: 6, 2: 6},
                "breached_by_class": {0: 0, 1: 0, 2: 0},
                "right_censored_by_class": {0: 0, 1: 0, 2: 0},
            }
        return self._obs.copy(), reward, False, truncated, info


def _resolve_live_icu_env_prereqs() -> tuple[Any, dict[str, Any], float | None, bool]:
    """Return `(env_mod, env_cfg, e_s_override, allow_unfrozen)` or skip if unavailable."""
    env_mod = pytest.importorskip("medialloc.environment")
    import yaml

    env_yaml = Path("configs/environment.yaml")
    if not env_yaml.exists():
        pytest.skip("configs/environment.yaml not present in workspace.")

    env_cfg = yaml.safe_load(env_yaml.read_text(encoding="utf-8")) or {}
    e_s_override = 41.3 if env_cfg.get("E_S_rounded") is None else None
    allow_unfrozen = not Path("results/freeze_record.json").exists()
    return env_mod, env_cfg, e_s_override, allow_unfrozen


# ---------------------------------------------------------------------------
# 1. Official Gymnasium `check_env` / `env_checker` Verification
# ---------------------------------------------------------------------------


def test_official_gymnasium_check_env_on_wrapper_and_mock() -> None:
    """Run top-level `gymnasium.utils.env_checker.check_env` on RandomizedTrainingEnv."""
    wrapped = RandomizedTrainingEnv(
        _MockGymICUEnv(episode_len=4, start_all_valid=True),
        seed_stream=EpisodeSeedStream(training_run_seed=5, experiment="A"),
        reward_id="R1",
    )
    try:
        env_checker.check_env(wrapped, skip_render_check=True)
    finally:
        wrapped.close()


def test_official_gymnasium_env_checker_on_live_icu_environment() -> None:
    """Run deterministic Gymnasium `env_checker` verification against live `ICUEnvironment`.

    Note: Full top-level `check_env()` in `gymnasium` samples `env.action_space.sample()`
    *before* calling `env.reset(seed=123)` inside `check_step_determinism()`, which can
    raise `ValueError` when state-dependent action masks differ across resets. All
    official `env_checker` subchecks run cleanly and deterministically once reset.
    """
    env_mod, env_cfg, e_s_override, _ = _resolve_live_icu_env_prereqs()
    factory = resolve_env_factory(reward_id="R1", E_S_rounded_override=e_s_override)
    env = factory(seed_role="training")
    assert isinstance(env, env_mod.ICUEnvironment)

    try:
        if e_s_override is None:
            assert float(env.env_config.E_S_rounded) == pytest.approx(float(env_cfg["E_S_rounded"]))
        env_checker.check_action_space(env.action_space)
        env_checker.check_observation_space(env.observation_space)
        env_checker.check_reset_return_type(env)
        env_checker.check_reset_seed_determinism(env)
        env_checker.check_reset_options(env)
        env_checker.env_reset_passive_checker(env)
        _, reset_info = env.reset(seed=42)
        assert bool(reset_info["action_mask"][3]) is True
        env_checker.env_step_passive_checker(env, 3)
        env.reset(seed=123)
        env_checker.check_step_determinism(env, seed=123)
        env_checker.check_returned_data_not_reused(env, seed=123)
    finally:
        env.close()

    wrapped = RandomizedTrainingEnv(
        factory(seed_role="training"),
        seed_stream=EpisodeSeedStream(training_run_seed=5, experiment="A"),
        reward_id="R1",
    )
    try:
        env_checker.check_action_space(wrapped.action_space)
        env_checker.check_observation_space(wrapped.observation_space)
        env_checker.env_reset_passive_checker(wrapped)
        wrapped.reset()
        env_checker.env_step_passive_checker(wrapped, 3)
    finally:
        wrapped.close()


# ---------------------------------------------------------------------------
# 2. Masked Bellman Target Verification (Q-Learning & DQN)
# ---------------------------------------------------------------------------


def test_q_learning_masked_bellman_targets_and_truncation_bootstrap() -> None:
    """Verify M3 Q-Learning masked Bellman max targets and WAIT invariant."""
    ql_mod = pytest.importorskip("medialloc.agents.q_learning")
    QLearningAgent = ql_mod.QLearningAgent
    QLearningConfig = ql_mod.QLearningConfig
    discretize_observation = ql_mod.discretize_observation

    with pytest.raises(ValueError):
        ql_mod.validate_action_mask([False, False, False, False])
    with pytest.raises(ValueError, match="WAIT"):
        ql_mod.validate_action_mask([True, False, False, False])

    cfg = QLearningConfig(
        alpha=0.5,
        gamma=0.99,
        epsilon_start=0.0,
        epsilon_min=0.0,
        epsilon_decay=1.0,
        seed=7,
    )
    agent = QLearningAgent(cfg)

    obs = np.zeros(13, dtype=np.float32)
    obs[0] = 0.2  # 2 free beds at B=10
    next_obs = obs.copy()
    next_obs[2] = 0.2  # 2 critical queued at q_norm=10 -> distinct next state

    s_curr = discretize_observation(obs, bed_capacity=10)
    s_next = discretize_observation(next_obs, bed_capacity=10)
    assert s_curr != s_next

    # Place strictly larger Q-values on invalid actions (0, 2); masked max must use action 1 (4.0).
    agent.q_table[s_next] = np.array([100.0, 4.0, 50.0, -2.0], dtype=np.float64)
    next_mask = np.array([False, True, False, True], dtype=bool)

    agent.update(
        obs,
        3,
        -1.5,
        next_obs,
        False,  # non-terminal / horizon truncation still bootstraps
        next_mask,
        bed_capacity=10,
    )
    expected_non_terminal = 0.5 * (-1.5 + 0.99 * 4.0)
    assert agent.q_table[s_curr, 3] == pytest.approx(expected_non_terminal, abs=1e-12)
    assert agent.state_visits[s_curr] == 1

    # True terminal transitions must NOT bootstrap future Q-values.
    term_obs = obs.copy()
    term_obs[12] = 0.9  # distinct terminal bucket
    s_term = discretize_observation(term_obs, bed_capacity=10)
    agent.update(
        term_obs,
        3,
        2.5,
        next_obs,
        True,
        next_mask,
        bed_capacity=10,
    )
    assert agent.q_table[s_term, 3] == pytest.approx(0.5 * 2.5, abs=1e-12)


def test_q_learning_agent_action_mask_and_wait_invariants() -> None:
    """Verify QLearningAgent exploratory/deterministic select_action and update enforce masks & WAIT."""
    ql_mod = pytest.importorskip("medialloc.agents.q_learning")
    cfg = ql_mod.QLearningConfig(
        alpha=0.1,
        gamma=0.99,
        epsilon_start=0.0,
        epsilon_min=0.0,
        epsilon_decay=1.0,
        seed=123,
    )
    agent = ql_mod.QLearningAgent(cfg)
    obs = np.zeros(13, dtype=np.float32)
    obs[0] = 0.2  # 2 free beds at B=10
    s = ql_mod.discretize_observation(obs, bed_capacity=10)

    # Higher Q-values on invalid actions (0, 2) must be ignored under mask [False, True, False, True].
    agent.q_table[s] = np.array([999.0, 1.0, 500.0, 2.0], dtype=np.float64)
    agent.state_visits[s] = 10  # bypass fallback to verify learned greedy masking
    mask = np.array([False, True, False, True], dtype=bool)

    assert agent.select_action(obs, mask, bed_capacity=10, deterministic=False) == 3
    assert agent.select_action(obs, mask, bed_capacity=10, deterministic=True, use_fallback=False) == 3
    assert agent.select_action(obs, mask, bed_capacity=10, deterministic=True, use_fallback=True) == 3

    agent.epsilon = 1.0
    sampled = {
        agent.select_action(obs, mask, bed_capacity=10, deterministic=False)
        for _ in range(40)
    }
    assert sampled.issubset({1, 3})

    # Low-visit state (< fallback_visit_threshold=5): use_fallback=True routes to Fixed Priority (1),
    # while use_fallback=False retains learned Q-table greedy choice (3) without mutating visits.
    obs_low = np.zeros(13, dtype=np.float32)
    obs_low[0] = 0.1  # 1 free bed at B=10 -> distinct low-visit state
    s_low = ql_mod.discretize_observation(obs_low, bed_capacity=10)
    assert s_low != s
    agent.q_table[s_low] = np.array([999.0, 0.5, 500.0, 5.0], dtype=np.float64)
    agent.state_visits[s_low] = 2
    agent.reset_inference_stats()
    assert agent.select_action(obs_low, mask, bed_capacity=10, deterministic=True, use_fallback=True) == 1
    assert agent.fallback_count == 1
    assert agent.select_action(obs_low, mask, bed_capacity=10, deterministic=True, use_fallback=False) == 3
    assert agent.fallback_count == 1
    assert agent.state_visits[s_low] == 2

    for valid_mask in ([True, False, False, True], [False, False, False, True]):
        validated = ql_mod.validate_action_mask(valid_mask)
        assert bool(validated[3]) is True

    for invalid_mask in (
        [True, False, False, False],
        [False, False, False, False],
        [True, False, True],
    ):
        with pytest.raises(ValueError):
            ql_mod.validate_action_mask(invalid_mask)

    wait_disabled = np.array([True, False, False, False], dtype=bool)
    with pytest.raises(ValueError):
        agent.select_action(obs, wait_disabled, bed_capacity=10, deterministic=False)
    with pytest.raises(ValueError):
        agent.select_action(obs, wait_disabled, bed_capacity=10, deterministic=True)
    with pytest.raises(ValueError):
        agent.update(obs, 0, 0.0, obs, False, wait_disabled, bed_capacity=10)


def test_dqn_masked_selection_and_masked_bellman_targets() -> None:
    """Verify M4 DQN masked action selection and masked Bellman target maximization."""
    with pytest.raises(ValueError):
        validate_action_mask([False, False, False, False])
    with pytest.raises(ValueError, match="WAIT"):
        validate_action_mask([True, False, False, False])

    agent = DQNAgent(DQNConfig(gamma=0.99, eps_start=1.0, eps_end=1.0, min_buffer_size=1, batch_size=1, seed=11))
    obs = np.full(13, 0.5, dtype=np.float32)
    mask = np.array([False, True, False, True], dtype=bool)
    for _ in range(25):
        chosen = agent.select_action(obs, mask, deterministic=False)
        assert mask[chosen]

    with torch.no_grad():
        final_linear = agent.target_net.network[-1]
        assert isinstance(final_linear, torch.nn.Linear)
        final_linear.weight.zero_()
        final_linear.bias.copy_(torch.tensor([100.0, 2.0, 50.0, -4.0]))

    rewards = torch.tensor([-1.0, 0.5], dtype=torch.float32, device=agent.device)
    next_obs = torch.zeros((2, 13), dtype=torch.float32, device=agent.device)
    dones = torch.tensor([0.0, 1.0], dtype=torch.float32, device=agent.device)
    next_masks = torch.tensor(
        [
            [False, True, False, True],  # max valid = 2.0 (ignores 100.0 and 50.0)
            [False, False, False, True],  # done=1.0 -> reward only (0.5)
        ],
        dtype=torch.bool,
        device=agent.device,
    )
    targets = agent.compute_masked_td_targets(rewards, next_obs, dones, next_masks)
    expected = torch.tensor([-1.0 + 0.99 * 2.0, 0.5], dtype=torch.float32, device=agent.device)
    assert torch.allclose(targets, expected, atol=1e-6)

    agent.store_transition(obs, 1, -1.0, next_obs[0].cpu().numpy(), False, np.array([False, True, False, True]))
    step_out = agent.train_step()
    assert step_out is not None and np.isfinite(step_out["loss"])


# ---------------------------------------------------------------------------
# 3. MaskablePPO Strict Zero Invalid-Action Probability
# ---------------------------------------------------------------------------


def test_maskable_ppo_zero_invalid_action_probability() -> None:
    """Verify MaskablePPO assigns strictly 0.0 probability to invalid actions."""
    agent = MaskablePPOAgent(
        _MockGymICUEnv(),
        PPOConfig(n_steps=16, batch_size=8, n_epochs=2, seed=21),
    )
    agent.learn(total_timesteps=16)

    obs = np.full(13, 0.25, dtype=np.float32)
    for mask in (
        np.array([False, True, False, True], dtype=bool),
        np.array([False, False, False, True], dtype=bool),
        np.array([True, False, True, True], dtype=bool),
    ):
        probs = agent.action_probabilities(obs, mask)
        assert np.all(probs[~mask] == 0.0)
        assert pytest.approx(float(np.sum(probs)), abs=1e-5) == 1.0
        selected = agent.select_action(obs, mask, deterministic=True)
        assert mask[selected]


def test_maskable_ppo_live_env_zero_invalid_action_probability() -> None:
    """Verify MaskablePPO + ActionMasker zero invalid-action mass on live `ICUEnvironment`."""
    _env_mod, _cfg, e_s_override, _ = _resolve_live_icu_env_prereqs()
    factory = resolve_env_factory(reward_id="R1", E_S_rounded_override=e_s_override)
    live_env = RandomizedTrainingEnv(
        factory(seed_role="training"),
        seed_stream=EpisodeSeedStream(training_run_seed=21, experiment="A"),
        reward_id="R1",
    )
    try:
        agent = MaskablePPOAgent(
            live_env,
            PPOConfig(n_steps=16, batch_size=8, n_epochs=2, seed=21),
        )
        agent.learn(total_timesteps=16)

        obs, info = live_env.reset()
        mask = info["action_mask"]
        if np.any(~mask):
            probs = agent.action_probabilities(obs, mask)
            assert np.all(probs[~mask] == 0.0)
        selected = agent.select_action(obs, mask, deterministic=True)
        assert mask[selected]
    finally:
        live_env.close()


# ---------------------------------------------------------------------------
# 4. Checkpoint Save/Load Round-Trip (Q-Learning, DQN, MaskablePPO)
# ---------------------------------------------------------------------------


def test_checkpoint_save_load_round_trip_dqn_and_ppo(tmp_path: Path) -> None:
    """Verify `.pt` and `.zip` checkpoints + `metadata.json` preserve exact state and completion."""
    obs = np.full(13, 0.3, dtype=np.float32)
    mask = np.array([False, True, True, True], dtype=bool)

    # 1. DQN (.pt)
    dqn = DQNAgent(DQNConfig(seed=123))
    dqn.env_steps = 12
    dqn.train_steps = 6
    dqn_path = tmp_path / "expA_R1_seed123.pt"
    dqn_meta = build_checkpoint_metadata(
        algorithm="dqn",
        reward_id="R1",
        experiment="A",
        training_run_seed=123,
        training_episodes_completed=10,
        training_steps=100,
        model_path=dqn_path,
        training_complete=True,
    )
    _, dqn_meta_path = save_checkpoint(dqn, dqn_path, dqn_meta)
    raw_dqn_meta = json.loads(dqn_meta_path.read_text(encoding="utf-8"))
    for key in REQUIRED_METADATA_FIELDS:
        assert key in raw_dqn_meta

    loaded_dqn, loaded_dqn_meta = load_checkpoint(dqn_meta_path, require_training_complete=True)
    assert isinstance(loaded_dqn, DQNAgent)
    assert loaded_dqn_meta.algorithm == "dqn"
    assert loaded_dqn_meta.training_complete is True
    assert loaded_dqn.env_steps == 12 and loaded_dqn.train_steps == 6
    assert np.allclose(loaded_dqn.q_values(obs, mask), dqn.q_values(obs, mask))

    # 2. MaskablePPO (.zip)
    ppo = MaskablePPOAgent(
        _MockGymICUEnv(),
        PPOConfig(n_steps=8, batch_size=4, n_epochs=2, seed=123),
    )
    ppo_path = tmp_path / "expB_R1_seed123.zip"
    ppo_meta = build_checkpoint_metadata(
        algorithm="ppo",
        reward_id="R1",
        experiment="B",
        training_run_seed=123,
        training_episodes_completed=5,
        training_steps=40,
        model_path=ppo_path,
        training_complete=True,
    )
    _, ppo_meta_path = save_checkpoint(ppo, ppo_path, ppo_meta)
    loaded_ppo, loaded_ppo_meta = load_checkpoint(
        ppo_meta_path, env=_MockGymICUEnv(), require_training_complete=True
    )
    assert isinstance(loaded_ppo, MaskablePPOAgent)
    assert loaded_ppo_meta.algorithm == "ppo"
    assert loaded_ppo_meta.training_complete is True
    assert np.allclose(
        loaded_ppo.action_probabilities(obs, mask),
        ppo.action_probabilities(obs, mask),
    )

    # Incomplete checkpoint rejection when require_training_complete=True.
    incomplete_path = tmp_path / "incomplete_dqn.pt"
    save_checkpoint(
        dqn,
        incomplete_path,
        build_checkpoint_metadata(
            algorithm="dqn",
            reward_id="R1",
            experiment="A",
            training_run_seed=123,
            training_episodes_completed=1,
            training_steps=8,
            model_path=incomplete_path,
            training_complete=False,
        ),
    )
    with pytest.raises(ValueError, match="training_complete=False"):
        load_checkpoint(incomplete_path, require_training_complete=True)

    bad = dict(raw_dqn_meta)
    bad["environment_version"] = "3.0.0"
    with pytest.raises(ValueError, match="Environment version mismatch"):
        validate_metadata(bad)


def test_checkpoint_save_load_round_trip_q_learning(tmp_path: Path) -> None:
    """Verify `.npz` Q-Learning checkpoints (direct + shared) preserve Q-table, counters, and RNG state."""
    ql_mod = pytest.importorskip("medialloc.agents.q_learning")
    obs = np.full(13, 0.3, dtype=np.float32)
    mask = np.array([False, True, True, True], dtype=bool)

    ql = ql_mod.QLearningAgent(ql_mod.QLearningConfig.provisional_smoke_defaults(seed=123))
    s_visited = ql_mod.discretize_observation(obs, bed_capacity=10)
    ql.q_table[s_visited] = np.array([0.1, -0.2, 5.5, -1.0], dtype=np.float64)
    ql.state_visits[s_visited] = 10
    ql.env_steps = 50
    ql.train_steps = 50
    ql.decay_epsilon()

    # 1. Direct QLearningAgent save/load round-trip
    direct_path = ql.save(tmp_path / "direct_ql.npz")
    loaded_direct = ql_mod.QLearningAgent.load(direct_path)
    assert isinstance(loaded_direct, ql_mod.QLearningAgent)
    assert np.array_equal(loaded_direct.q_table, ql.q_table)
    assert np.array_equal(loaded_direct.state_visits, ql.state_visits)
    assert np.isclose(loaded_direct.epsilon, ql.epsilon)
    assert loaded_direct.env_steps == 50 and loaded_direct.train_steps == 50
    assert loaded_direct.rng.bit_generator.state == ql.rng.bit_generator.state

    # 2. Shared M4 save_checkpoint / load_checkpoint round-trip with training_complete metadata
    ql_path = tmp_path / "expA_R1_seed123.npz"
    ql_meta = build_checkpoint_metadata(
        algorithm="q_learning",
        reward_id="R1",
        experiment="A",
        training_run_seed=123,
        training_episodes_completed=5,
        training_steps=50,
        model_path=ql_path,
        training_complete=True,
    )
    _, ql_meta_path = save_checkpoint(ql, ql_path, ql_meta)
    loaded_ql, loaded_ql_meta = load_checkpoint(ql_meta_path, require_training_complete=True)
    assert isinstance(loaded_ql, ql_mod.QLearningAgent)
    assert loaded_ql_meta.algorithm == "q_learning"
    assert loaded_ql_meta.training_complete is True
    assert loaded_ql_meta.training_run_seed == 123
    assert np.array_equal(loaded_ql.q_table, ql.q_table)
    assert np.array_equal(loaded_ql.state_visits, ql.state_visits)
    assert np.isclose(loaded_ql.epsilon, ql.epsilon)
    assert loaded_ql.env_steps == 50 and loaded_ql.train_steps == 50
    assert loaded_ql.rng.bit_generator.state == ql.rng.bit_generator.state
    assert loaded_ql.select_action(obs, mask, bed_capacity=10, deterministic=True) == 2

    # Incomplete Q-Learning checkpoint must be rejected when require_training_complete=True.
    inc_ql_path = tmp_path / "incomplete_ql.npz"
    save_checkpoint(
        ql,
        inc_ql_path,
        build_checkpoint_metadata(
            algorithm="q_learning",
            reward_id="R1",
            experiment="A",
            training_run_seed=123,
            training_episodes_completed=1,
            training_steps=10,
            model_path=inc_ql_path,
            training_complete=False,
        ),
    )
    with pytest.raises(ValueError, match="training_complete=False"):
        load_checkpoint(inc_ql_path, require_training_complete=True)


# ---------------------------------------------------------------------------
# 5. Unseen-Seed Inference Without Retraining (All 3 RL Agents)
# ---------------------------------------------------------------------------


def test_unseen_seed_inference_without_retraining_dqn_and_ppo(tmp_path: Path) -> None:
    """Verify DQN and MaskablePPO execute unseen-seed inference with zero parameter updates."""
    freeze_file = tmp_path / "freeze_record.json"
    freeze_file.write_text(json.dumps({"status": "frozen"}), encoding="utf-8")

    dqn_res = train_dqn(
        DQNTrainConfig(
            experiment="A",
            reward_id="R1",
            training_run_seed=321,
            num_episodes=3,
            eval_freq_episodes=3,
            output_dir=str(tmp_path / "models" / "dqn"),
            log_dir=str(tmp_path / "logs" / "dqn"),
            freeze_record_path=str(freeze_file),
            allow_unfrozen=False,
        ),
        dqn_cfg=DQNConfig(min_buffer_size=4, batch_size=4, seed=321),
        env_factory=_MockGymICUEnv,
        validation_scenarios=[100001, 100002],
    )
    ppo_res = train_ppo(
        PPOTrainConfig(
            experiment="A",
            reward_id="R1",
            training_run_seed=321,
            total_timesteps=16,
            eval_freq_steps=16,
            output_dir=str(tmp_path / "models" / "ppo"),
            log_dir=str(tmp_path / "logs" / "ppo"),
            freeze_record_path=str(freeze_file),
            allow_unfrozen=False,
        ),
        ppo_cfg=PPOConfig(n_steps=8, batch_size=4, n_epochs=2, seed=321),
        env_factory=_MockGymICUEnv,
        validation_scenarios=[100001, 100002],
    )

    train_seeds = set(collect_training_seeds_from_logs(tmp_path / "logs"))
    unseen_seeds = [200001, 200002, 200003]
    assert train_seeds.isdisjoint(unseen_seeds)

    dqn_before, _ = load_checkpoint(dqn_res["best_model_path"], require_training_complete=True)
    assert isinstance(dqn_before, DQNAgent)
    dqn_weights_before = {k: v.clone() for k, v in dqn_before.q_net.state_dict().items()}

    dqn_eval = evaluate_dqn(
        dqn_res["best_model_path"],
        env_factory=_MockGymICUEnv,
        unseen_seeds=unseen_seeds,
        require_training_complete=True,
    )
    assert dqn_eval["num_scenarios"] == 3
    dqn_after, _ = load_checkpoint(dqn_res["best_model_path"], require_training_complete=True)
    assert isinstance(dqn_after, DQNAgent)
    for k, v in dqn_weights_before.items():
        assert torch.equal(v, dqn_after.q_net.state_dict()[k])

    ppo_before, _ = load_checkpoint(
        ppo_res["best_model_path"],
        env=_MockGymICUEnv(),
        require_training_complete=True,
    )
    assert isinstance(ppo_before, MaskablePPOAgent)
    ppo_params_before = {
        k: v.clone() for k, v in ppo_before.model.policy.state_dict().items()
    }

    ppo_eval = evaluate_ppo(
        ppo_res["best_model_path"],
        env_factory=_MockGymICUEnv,
        unseen_seeds=unseen_seeds,
        require_training_complete=True,
    )
    assert ppo_eval["num_scenarios"] == 3
    assert ppo_eval["max_invalid_action_prob"] == 0.0
    ppo_after, _ = load_checkpoint(
        ppo_res["best_model_path"],
        env=_MockGymICUEnv(),
        require_training_complete=True,
    )
    assert isinstance(ppo_after, MaskablePPOAgent)
    for k, v in ppo_params_before.items():
        assert torch.equal(v, ppo_after.model.policy.state_dict()[k])


def test_unseen_seed_inference_without_retraining_q_learning_and_live_manifests(
    tmp_path: Path,
) -> None:
    """Verify Q-Learning unseen-seed inference enforces manifest/seed_role contract and mutates nothing."""
    ql_train_mod = pytest.importorskip("medialloc.training.train_q_learning")
    ql_eval_mod = pytest.importorskip("medialloc.evaluation.evaluate_q_learning")
    ql_agent_mod = pytest.importorskip("medialloc.agents.q_learning")

    use_live = False
    e_s_override: float | None = None
    allow_unfrozen = True
    try:
        _env_mod, _cfg, e_s_override, allow_unfrozen = _resolve_live_icu_env_prereqs()
        test_manifest = Path("data/scenario_manifests/test_manifest.json")
        val_manifest = Path("data/scenario_manifests/validation_manifest.json")
        use_live = test_manifest.exists() and val_manifest.exists()
    except pytest.skip.Exception:
        test_manifest = Path("missing_test.json")
        val_manifest = Path("missing_val.json")

    if use_live:
        val_scenarios = load_scenario_manifest(val_manifest)[:2]
        eval_scenarios = load_scenario_manifest(test_manifest)[:2]
        eval_unseen_seeds = [int(sc["scenario_seed"]) for sc in eval_scenarios]
        eval_manifest: Path | None = test_manifest
        env_factory = None
    else:
        val_scenarios = [
            {"seed": 100001, "B": 10, "rho": 0.9},
            {"seed": 100002, "B": 10, "rho": 0.9},
        ]
        eval_scenarios = [
            {"seed": 200001, "B": 10, "rho": 0.9},
            {"seed": 200002, "B": 10, "rho": 0.9},
        ]
        eval_unseen_seeds = [200001, 200002]
        eval_manifest = None
        env_factory = _MockGymICUEnv

    ql_res = ql_train_mod.train_q_learning(
        ql_train_mod.QLearningTrainConfig(
            experiment="A",
            reward_id="R1",
            training_run_seed=42,
            num_episodes=2,
            eval_freq_episodes=2,
            output_dir=str(tmp_path / "models" / "q_learning"),
            log_dir=str(tmp_path / "logs" / "q_learning"),
            E_S_rounded_override=e_s_override,
            allow_unfrozen=allow_unfrozen,
            smoke_test=True,
        ),
        env_factory=env_factory,
        validation_scenarios=val_scenarios,
    )
    ckpt_path = ql_res["final_checkpoint_path"]
    assert Path(ckpt_path).exists()
    assert load_metadata(ckpt_path, require_training_complete=True).algorithm == "q_learning"

    loaded_before, _ = load_checkpoint(ckpt_path, require_training_complete=True)
    assert isinstance(loaded_before, ql_agent_mod.QLearningAgent)
    q_before = loaded_before.q_table.copy()
    visits_before = loaded_before.state_visits.copy()

    train_seeds = set(collect_training_seeds_from_logs(tmp_path / "logs"))
    assert train_seeds.isdisjoint(eval_unseen_seeds)

    # Bare unseen_seeds without manifest_path or explicit scenarios must be rejected (M3 d3922b0).
    with pytest.raises(ValueError, match="manifest_path"):
        ql_eval_mod.evaluate_q_learning(ckpt_path, unseen_seeds=eval_unseen_seeds)

    eval_fb = ql_eval_mod.evaluate_q_learning(
        ckpt_path,
        env_factory=env_factory,
        scenarios=None if use_live else eval_scenarios,
        manifest_path=eval_manifest,
        unseen_seeds=eval_unseen_seeds if use_live else None,
        use_fallback=True,
        require_training_complete=True,
        E_S_rounded_override=e_s_override,
        seed_role="test",
    )
    assert eval_fb["num_scenarios"] == 2
    assert eval_fb["inference_steps"] > 0
    assert eval_fb["use_fallback"] is True

    eval_nofb = ql_eval_mod.evaluate_q_learning(
        ckpt_path,
        env_factory=env_factory,
        scenarios=None if use_live else eval_scenarios,
        manifest_path=eval_manifest,
        unseen_seeds=eval_unseen_seeds if use_live else None,
        use_fallback=False,
        require_training_complete=True,
        E_S_rounded_override=e_s_override,
        seed_role="test",
    )
    assert eval_nofb["num_scenarios"] == 2
    assert eval_nofb["inference_steps"] > 0
    assert eval_nofb["use_fallback"] is False
    assert eval_nofb["fallback_count"] == 0

    loaded_after, _ = load_checkpoint(ckpt_path, require_training_complete=True)
    assert isinstance(loaded_after, ql_agent_mod.QLearningAgent)
    assert np.array_equal(loaded_after.q_table, q_before)
    assert np.array_equal(loaded_after.state_visits, visits_before)


def test_q_learning_epsilon_schedule_episode_decay_and_inference_immutability(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify Q-Learning epsilon decays once per completed training episode and stays frozen at inference."""
    ql_agent_mod = pytest.importorskip("medialloc.agents.q_learning")
    QLearningAgent = ql_agent_mod.QLearningAgent
    QLearningConfig = ql_agent_mod.QLearningConfig

    agent = QLearningAgent(
        QLearningConfig(
            alpha=0.1,
            gamma=0.99,
            epsilon_start=1.0,
            epsilon_min=0.05,
            epsilon_decay=0.995,
            seed=42,
        )
    )
    for k in (1, 2, 3):
        eps = agent.decay_epsilon()
        assert np.isclose(eps, 1.0 * (0.995 ** k), atol=1e-12)

    ql_train_mod = pytest.importorskip("medialloc.training.train_q_learning")
    ql_eval_mod = pytest.importorskip("medialloc.evaluation.evaluate_q_learning")

    decay_calls: list[float] = []
    orig_decay = QLearningAgent.decay_epsilon

    def _tracked_decay(self: Any) -> float:
        val = orig_decay(self)
        decay_calls.append(val)
        return val

    monkeypatch.setattr(QLearningAgent, "decay_epsilon", _tracked_decay)

    train_res = ql_train_mod.train_q_learning(
        ql_train_mod.QLearningTrainConfig(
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
        env_factory=_MockGymICUEnv,
        validation_scenarios=[{"seed": 100001, "B": 10, "rho": 0.9}],
    )

    assert len(decay_calls) == 3
    for idx, val in enumerate(decay_calls, start=1):
        assert np.isclose(val, 1.0 * (0.995 ** idx), atol=1e-12)

    eps_before = QLearningAgent.load(train_res["final_checkpoint_path"]).epsilon
    ql_eval_mod.evaluate_q_learning(
        train_res["final_checkpoint_path"],
        env_factory=_MockGymICUEnv,
        scenarios=[{"seed": 200001, "B": 10, "rho": 0.9}],
        require_training_complete=True,
        seed_role="test",
    )
    assert len(decay_calls) == 3
    eps_after = QLearningAgent.load(train_res["final_checkpoint_path"]).epsilon
    assert np.isclose(eps_after, eps_before, atol=1e-12)

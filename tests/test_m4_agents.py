"""Unit and integration tests for Member 4 RL agents, checkpointing, and runners."""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import gymnasium as gym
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
from medialloc.training._common import EpisodeSeedStream, ensure_freeze_gate
from medialloc.training.checkpoint import (
    REQUIRED_METADATA_FIELDS,
    build_checkpoint_metadata,
    load_checkpoint,
    save_checkpoint,
    validate_metadata,
)

class _BaseMockMediAllocEnv(gym.Env):
    """Lightweight mock Gymnasium env honoring MediAlloc's (13,) + Discrete(4) contract."""

    metadata = {"render_modes": []}

    def __init__(self, episode_len: int = 8, start_all_valid: bool = False) -> None:
        super().__init__()
        self.observation_space = gym.spaces.Box(
            low=0.0, high=3.0, shape=(13,), dtype=np.float32
        )
        self.action_space = gym.spaces.Discrete(4)
        self._episode_len = episode_len
        self._start_all_valid = start_all_valid
        self._step_count = 0
        self._rng = np.random.default_rng(0)
        self._mask = np.array([True, False, True, True], dtype=bool)
        self._obs = np.zeros(13, dtype=np.float32)

    def _sample_state(self) -> tuple[np.ndarray, np.ndarray]:
        obs = self._rng.uniform(0.0, 1.0, size=(13,)).astype(np.float32)
        mask = np.array(
            [
                bool(self._rng.integers(0, 2)),
                bool(self._rng.integers(0, 2)),
                bool(self._rng.integers(0, 2)),
                True,  # WAIT is always valid
            ],
            dtype=bool,
        )
        return obs, mask

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict | None = None,
    ) -> tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        self._rng = np.random.default_rng(seed)
        self._step_count = 0
        self._obs, self._mask = self._sample_state()
        if self._start_all_valid:
            self._mask = np.array([True, True, True, True], dtype=bool)
        return self._obs.copy(), {"action_mask": self._mask.copy()}

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict]:
        if not self._mask[action]:
            raise ValueError(f"Invalid action {action} for mask {self._mask}")
        self._step_count += 1
        self._obs, self._mask = self._sample_state()
        truncated = self._step_count >= self._episode_len
        reward = -0.05 if action == 3 else 0.0
        info = {"action_mask": self._mask.copy()}
        if truncated:
            info["war"] = 0.04
        return self._obs.copy(), reward, False, truncated, info


class MockMediAllocEnv(_BaseMockMediAllocEnv):
    """Mock env exposing action_masks() as well as info['action_mask']."""

    def action_masks(self) -> np.ndarray:
        return self._mask.copy()


def _require_run_wave() -> Any:
    """Import `medialloc.training.run_wave`, skipping only the caller when absent."""
    return pytest.importorskip(
        "medialloc.training.run_wave",
        reason="medialloc.training.run_wave is not available in this workspace",
    )


def test_action_mask_validation() -> None:
    with pytest.raises(ValueError):
        validate_action_mask([False, False, False, False])
    with pytest.raises(ValueError, match="WAIT"):
        validate_action_mask([True, False, False, False])
    with pytest.raises(ValueError):
        validate_action_mask([True, False, True])
    arr = validate_action_mask([1, 0, 0, 1])
    assert arr.dtype == bool
    assert arr.tolist() == [True, False, False, True]


def test_dqn_masked_selection_and_masked_bellman_targets() -> None:
    agent = DQNAgent(DQNConfig(gamma=0.99, eps_start=1.0, eps_end=1.0, seed=11))
    obs = np.ones(13, dtype=np.float32) * 0.5
    mask = np.array([False, True, False, True], dtype=bool)

    for _ in range(25):
        action = agent.select_action(obs, mask, deterministic=False)
        assert mask[action]

    # Force target network output biases to [100.0, 2.0, 50.0, -4.0] so invalid actions
    # have strictly larger Q-values than valid actions; masked Bellman must ignore them.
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
            [False, True, False, True],  # max valid target Q = 2.0 (ignores 100.0, 50.0)
            [False, False, False, True],  # done=1.0 -> target equals reward 0.5
        ],
        dtype=torch.bool,
        device=agent.device,
    )

    targets = agent.compute_masked_td_targets(rewards, next_obs, dones, next_masks)
    expected = torch.tensor([-1.0 + 0.99 * 2.0, 0.5], dtype=torch.float32, device=agent.device)
    assert torch.allclose(targets, expected, atol=1e-6)


def test_maskable_ppo_zero_invalid_action_probability() -> None:
    agent = MaskablePPOAgent(
        MockMediAllocEnv(),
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


def test_checkpoint_metadata_schema_and_round_trip(tmp_path: Path) -> None:
    obs = np.full(13, 0.3, dtype=np.float32)
    mask = np.array([False, True, True, True], dtype=bool)

    dqn = DQNAgent(DQNConfig(seed=123))
    dqn_path = tmp_path / "expA_R1_seed123.pt"
    dqn_meta = build_checkpoint_metadata(
        algorithm="dqn",
        reward_id="R1",
        experiment="A",
        training_run_seed=123,
        training_episodes_completed=50,
        training_steps=400,
        model_path=dqn_path,
    )
    _, dqn_meta_path = save_checkpoint(dqn, dqn_path, dqn_meta)

    raw_meta = json.loads(dqn_meta_path.read_text(encoding="utf-8"))
    for key in REQUIRED_METADATA_FIELDS:
        assert key in raw_meta
    assert raw_meta["trained_beds"] == [8, 10, 12]
    assert raw_meta["validated_beds"] == [8, 9, 10, 11, 12]

    loaded_dqn, _ = load_checkpoint(dqn_meta_path)
    assert isinstance(loaded_dqn, DQNAgent)
    assert np.allclose(loaded_dqn.q_values(obs, mask), dqn.q_values(obs, mask))

    ppo = MaskablePPOAgent(
        MockMediAllocEnv(),
        PPOConfig(n_steps=8, batch_size=4, n_epochs=2, seed=123),
    )
    ppo_path = tmp_path / "expB_R1_seed123.zip"
    ppo_meta = build_checkpoint_metadata(
        algorithm="ppo",
        reward_id="R1",
        experiment="B",
        training_run_seed=123,
        training_episodes_completed=10,
        training_steps=80,
        model_path=ppo_path,
    )
    assert ppo_meta.rho_train_max == 1.0
    _, ppo_meta_path = save_checkpoint(ppo, ppo_path, ppo_meta)
    loaded_ppo, _ = load_checkpoint(ppo_meta_path, env=MockMediAllocEnv())
    assert isinstance(loaded_ppo, MaskablePPOAgent)
    assert loaded_ppo.select_action(obs, mask, deterministic=True) == ppo.select_action(
        obs, mask, deterministic=True
    )

    bad = dict(raw_meta)
    bad["environment_version"] = "3.0.0"
    with pytest.raises(ValueError, match="Environment version mismatch"):
        validate_metadata(bad)


def test_episode_seed_stream_and_freeze_gate(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Mandatory Freeze Gate"):
        ensure_freeze_gate(tmp_path / "missing_freeze.json", allow_unfrozen=False)

    stream_a = EpisodeSeedStream(training_run_seed=77, experiment="A", excluded_seeds={5, 10, 100001})
    specs = [stream_a.next_episode_spec() for _ in range(30)]
    seeds = [s["seed"] for s in specs]
    assert len(set(seeds)) == len(seeds)
    assert all(0 <= s <= 99_999 for s in seeds)
    assert all(s not in {5, 10, 100001} for s in seeds)
    assert all(s["bed_capacity"] in (8, 10, 12) for s in specs)
    assert all(0.5 <= s["rho"] <= 1.3 for s in specs)

    stream_b = EpisodeSeedStream(training_run_seed=77, experiment="B")
    specs_b = [stream_b.next_episode_spec() for _ in range(30)]
    assert all(0.5 <= s["rho"] <= 1.0 for s in specs_b)


def _build_valid_freeze_fixture(tmp_path: Path) -> tuple[Path, Path, dict[str, Any]]:
    """Build a valid certified freeze_record.json + calibration_report.json pair for unit tests."""
    import hashlib
    import subprocess

    commit_sha = "0" * 40
    if Path(".git").exists():
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and len(proc.stdout.strip()) == 40:
            commit_sha = proc.stdout.strip()

    cal_manifest_path = tmp_path / "calibration_manifest.json"
    cal_manifest = {
        "manifest_id": "cal_test_v1",
        "scenarios": [
            {"scenario_id": "c1", "scenario_seed": 300001},
            {"scenario_id": "c2", "scenario_seed": 300002},
        ],
    }
    cal_manifest_path.write_text(json.dumps(cal_manifest), encoding="utf-8")

    cal_report_path = tmp_path / "calibration_report.json"
    cal_report = {
        "status": "passed",
        "calibration_manifest_id": "cal_test_v1",
        "calibration_seeds": [300001, 300002],
        "acceptance": {"passed": True},
        "parameters": {
            "E_S_rounded": 41.301977,
            "calibrated_p0_k": {
                "critical": 0.0070256488,
                "urgent": 0.0035128244,
                "standard": 0.0017564122,
            },
            "T_haz_k": {"critical": 12.0, "urgent": 24.0, "standard": 48.0},
        },
    }
    cal_report_path.write_text(json.dumps(cal_report), encoding="utf-8")

    dqn_bytes = Path("src/medialloc/agents/dqn.py").read_bytes()
    freeze_payload: dict[str, Any] = {
        "freeze_certified": True,
        "frozen_integration_commit_sha": commit_sha,
        "calibration_manifest_id": "cal_test_v1",
        "calibration_manifest_path": str(cal_manifest_path),
        "calibration_report_path": str(cal_report_path),
        "calibration_seeds": [300001, 300002],
        "E_S_rounded": 41.301977,
        "seed_isolation": {"fully_isolated": True},
        "environment_parameters": {
            "p0_k": {
                "critical": 0.0070256488,
                "urgent": 0.0035128244,
                "standard": 0.0017564122,
            },
            "T_haz_k": {"critical": 12.0, "urgent": 24.0, "standard": 48.0},
        },
        "calibration_results": {"acceptance": {"passed": True}},
        "source_hashes": {
            "src/medialloc/agents/dqn.py": hashlib.sha256(dqn_bytes).hexdigest(),
        },
        "artifact_hashes": {
            "calibration_manifest_sha256": hashlib.sha256(
                cal_manifest_path.read_bytes()
            ).hexdigest(),
            "calibration_report_sha256": hashlib.sha256(
                cal_report_path.read_bytes()
            ).hexdigest(),
        },
    }
    freeze_file = tmp_path / "freeze_record.json"
    freeze_file.write_text(json.dumps(freeze_payload), encoding="utf-8")
    return freeze_file, cal_report_path, freeze_payload


def test_wave_training_and_unseen_seed_inference_without_retraining(
    tmp_path: Path,
) -> None:
    run_wave = _require_run_wave().run_wave

    freeze_file, cal_report_file, _ = _build_valid_freeze_fixture(tmp_path)

    results = run_wave(
        1,
        config_path=None,
        config_override={
            "dqn": {
                "num_episodes": 4,
                "eval_freq_episodes": 2,
                "min_buffer_size": 4,
                "batch_size": 4,
            },
            "ppo": {
                "total_timesteps": 16,
                "eval_freq_steps": 8,
                "n_steps": 8,
                "batch_size": 4,
                "n_epochs": 2,
            },
        },
        algorithms=["dqn", "ppo"],
        seeds=[321],
        env_factory=MockMediAllocEnv,
        validation_scenarios=[101, 102],
        freeze_record_path=freeze_file,
        calibration_report_path=cal_report_file,
        output_root=tmp_path / "models",
        log_root=tmp_path / "logs",
        allow_unfrozen=False,
    )
    assert len(results) == 2
    dqn_res, ppo_res = results

    assert Path(dqn_res["log_csv"]).exists()
    assert Path(ppo_res["log_csv"]).exists()
    assert dqn_res["best_model_path"] is not None
    assert ppo_res["best_model_path"] is not None

    dqn_eval = evaluate_dqn(
        dqn_res["best_model_path"],
        env_factory=MockMediAllocEnv,
        unseen_seeds=[9001, 9002, 9003],
        require_training_complete=True,
    )
    assert dqn_eval["num_scenarios"] == 3

    ppo_eval = evaluate_ppo(
        ppo_res["best_model_path"],
        env_factory=MockMediAllocEnv,
        unseen_seeds=[9001, 9002, 9003],
        require_training_complete=True,
    )
    assert ppo_eval["num_scenarios"] == 3
    assert ppo_eval["max_invalid_action_prob"] == 0.0


def test_truncation_bootstrap_info_mask_and_log_overwrite(tmp_path: Path) -> None:
    from medialloc.training._common import run_episode
    from medialloc.training.train_dqn import DQNTrainConfig, train_dqn
    from medialloc.training.train_ppo import PPOTrainConfig, RandomizedTrainingEnv, train_ppo

    # 1. Truncated episodes (terminated=False, truncated=True) must NOT set done=True in on_step.
    observed_terminated: list[bool] = []
    env = MockMediAllocEnv(episode_len=4)
    run_episode(
        env,
        policy_fn=lambda _o, m: int(np.flatnonzero(m)[0]),
        seed=5,
        on_step=lambda _o, _a, _r, _no, term, _nm, _info: observed_terminated.append(term),
    )
    assert observed_terminated == [False, False, False, False]

    # 2. Info-only env (without action_masks() method) works inside RandomizedTrainingEnv.
    class InfoOnlyEnv(_BaseMockMediAllocEnv):
        pass

    assert not hasattr(InfoOnlyEnv, "action_masks")
    wrapped = RandomizedTrainingEnv(
        InfoOnlyEnv(episode_len=4),
        seed_stream=EpisodeSeedStream(training_run_seed=9, experiment="A"),
        reward_id="R1",
    )
    wrapped.reset()
    mask = wrapped.action_masks()
    assert mask.shape == (4,) and mask.dtype == bool

    # 3. Unknown YAML config keys are ignored cleanly; invalid gamma rejected.
    cfg = DQNConfig.from_dict({"learning_rate": 1e-3, "extra_yaml_note": "ignored"})
    assert cfg.learning_rate == 1e-3
    ppo_cfg = PPOConfig.from_dict({"n_steps": 8, "extra_yaml_note": "ignored"})
    assert ppo_cfg.n_steps == 8

    bad_meta = build_checkpoint_metadata(
        algorithm="dqn",
        reward_id="R1",
        experiment="A",
        training_run_seed=1,
        training_episodes_completed=1,
        training_steps=1,
        model_path=tmp_path / "m.pt",
    ).to_dict()
    bad_meta["gamma"] = 1.5
    with pytest.raises(ValueError, match="gamma"):
        validate_metadata(bad_meta)

    # 4. Re-running train_dqn / train_ppo overwrites stale episode CSV logs instead of appending.
    for _ in range(2):
        dqn_out = train_dqn(
            DQNTrainConfig(
                training_run_seed=17,
                num_episodes=2,
                eval_freq_episodes=2,
                output_dir=str(tmp_path / "dqn_m"),
                log_dir=str(tmp_path / "dqn_l"),
                allow_unfrozen=True,
            ),
            dqn_cfg=DQNConfig(min_buffer_size=4, batch_size=4),
            env_factory=lambda: MockMediAllocEnv(episode_len=4),
        )
    dqn_lines = Path(dqn_out["log_csv"]).read_text(encoding="utf-8").strip().splitlines()
    assert len(dqn_lines) == 3  # header + 2 episodes (not 4)

    for _ in range(2):
        ppo_out = train_ppo(
            PPOTrainConfig(
                training_run_seed=17,
                total_timesteps=8,
                eval_freq_steps=8,
                output_dir=str(tmp_path / "ppo_m"),
                log_dir=str(tmp_path / "ppo_l"),
                allow_unfrozen=True,
            ),
            ppo_cfg=PPOConfig(n_steps=8, batch_size=4, n_epochs=2),
            env_factory=lambda: InfoOnlyEnv(episode_len=4),
        )
    ppo_lines = Path(ppo_out["log_csv"]).read_text(encoding="utf-8").strip().splitlines()
    assert len(ppo_lines) == 3  # header + 2 episodes (not 4)


def test_tensorboard_and_gymnasium_checker(tmp_path: Path) -> None:
    from gymnasium.utils.env_checker import check_env
    from medialloc.training.train_dqn import DQNTrainConfig, train_dqn
    from medialloc.training.train_ppo import PPOTrainConfig, RandomizedTrainingEnv, train_ppo

    # 1. RandomizedTrainingEnv passes official Gymnasium env_checker.
    wrapped = RandomizedTrainingEnv(
        MockMediAllocEnv(episode_len=4, start_all_valid=True),
        seed_stream=EpisodeSeedStream(training_run_seed=5, experiment="A"),
        reward_id="R1",
    )
    check_env(wrapped, skip_render_check=True)

    # 2. Optional TensorBoard logging writes event files for both DQN and PPO.
    tb_root = tmp_path / "tb"
    train_dqn(
        DQNTrainConfig(
            training_run_seed=99,
            num_episodes=2,
            eval_freq_episodes=2,
            output_dir=str(tmp_path / "dqn_m"),
            log_dir=str(tmp_path / "dqn_l"),
            tensorboard_log=str(tb_root / "dqn"),
            allow_unfrozen=True,
        ),
        dqn_cfg=DQNConfig(min_buffer_size=4, batch_size=4),
        env_factory=lambda: MockMediAllocEnv(episode_len=4),
        validation_scenarios=[101],
    )
    train_ppo(
        PPOTrainConfig(
            training_run_seed=99,
            total_timesteps=16,
            eval_freq_steps=16,
            output_dir=str(tmp_path / "ppo_m"),
            log_dir=str(tmp_path / "ppo_l"),
            tensorboard_log=str(tb_root / "ppo"),
            allow_unfrozen=True,
        ),
        ppo_cfg=PPOConfig(n_steps=8, batch_size=4, n_epochs=2),
        env_factory=lambda: MockMediAllocEnv(episode_len=4),
    )
    assert any((tb_root / "dqn").rglob("events.out.tfevents.*"))
    assert any((tb_root / "ppo").rglob("events.out.tfevents.*"))


def test_run_wave_benchmark_throughput() -> None:
    benchmark_throughput = _require_run_wave().benchmark_throughput

    # Throughput benchmark reports positive steps/sec across env, DQN, and PPO.
    bench = benchmark_throughput(
        env_factory=lambda: MockMediAllocEnv(episode_len=8),
        env_steps=64,
        dqn_steps=64,
        ppo_steps=32,
        seed=5,
    )
    assert bench["env_steps_per_sec"] > 0
    assert bench["dqn_steps_per_sec"] > 0
    assert bench["ppo_steps_per_sec"] > 0


def _write_m1_m2_contract_fixtures(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Create shared manifest, bounded scenario config, and calibration report fixtures."""
    manifest_file = tmp_path / "val.json"
    manifest_file.write_text(
        json.dumps(
            {
                "manifest_id": "validation_manifest_v1",
                "scenarios": [{"scenario_seed": 100001, "bed_capacity": 8, "workload_rho": 0.6}],
            }
        ),
        encoding="utf-8",
    )
    sc_cfg = tmp_path / "scenarios.yaml"
    sc_cfg.write_text(
        "training_seed_min: 10\ntraining_seed_max: 25\ncalibration_seed_min: 300\ncalibration_seed_max: 399\n",
        encoding="utf-8",
    )
    cal_file = tmp_path / "cal.json"
    cal_file.write_text(json.dumps({"calibration_seeds": [12, 13, 14]}), encoding="utf-8")
    return manifest_file, sc_cfg, cal_file


def test_m1_m2_contract_alignment_helpers(tmp_path: Path) -> None:
    import sys
    import types
    from medialloc.training._common import (
        CALIBRATION_ESTIMATOR_SEED,
        build_training_seed_stream,
        collect_calibration_seeds,
        collect_training_seeds_from_logs,
        evaluate_on_scenarios,
        export_training_seed_inventory,
        load_calibration_seed_bounds,
        load_manifest_id,
        load_training_seed_bounds,
        resolve_env_factory,
    )
    from medialloc.training.checkpoint import load_metadata
    from medialloc.training.train_dqn import DQNTrainConfig, train_dqn
    from medialloc.training.train_ppo import PPOTrainConfig, RandomizedTrainingEnv, train_ppo

    # 1. resolve_env_factory recognizes `make_env`/`ICUEnvironment` and forwards kwargs + seed_role cleanly.
    class FakeICUEnvironment(MockMediAllocEnv):
        def __init__(
            self,
            reward_id: str = "R1",
            B: int | None = None,
            rho: float | None = None,
            E_S_rounded_override: float | None = None,
            manifest_path: str | Path | None = None,
            seed_role: str | None = None,
        ):
            super().__init__(episode_len=4)
            self.reward_id = reward_id
            self.B = B
            self.rho = rho
            self.E_S_rounded_override = E_S_rounded_override
            self.manifest_path = manifest_path
            self.seed_role = seed_role

    fake_mod = types.ModuleType("medialloc.environment")
    fake_mod.ICUEnvironment = FakeICUEnvironment  # type: ignore[attr-defined]
    prev = sys.modules.get("medialloc.environment")
    sys.modules["medialloc.environment"] = fake_mod
    try:
        factory = resolve_env_factory(reward_id="R2", E_S_rounded_override=41.3, seed_role="calibration")
        inst = factory(B=10, rho=0.9)
        assert isinstance(inst, FakeICUEnvironment)
        assert inst.reward_id == "R2"
        assert inst.B == 10 and inst.rho == 0.9
        assert inst.E_S_rounded_override == 41.3
        assert inst.seed_role == "calibration"
    finally:
        if prev is None:
            sys.modules.pop("medialloc.environment", None)
        else:
            sys.modules["medialloc.environment"] = prev

    # 2. evaluate_on_scenarios supports M2 keys without manifest, and forwards manifest_path + seed_role when given.
    seen_calls: list[tuple[int | None, float | None, str | Path | None, str | None]] = []

    def _m2_factory(
        B: int | None = None,
        rho: float | None = None,
        manifest_path: str | Path | None = None,
        seed_role: str | None = None,
    ) -> MockMediAllocEnv:
        seen_calls.append((B, rho, manifest_path, seed_role))
        return MockMediAllocEnv(episode_len=4)

    summary = evaluate_on_scenarios(
        policy_fn=lambda _o, m: int(np.flatnonzero(m)[0]),
        env_factory=_m2_factory,
        scenarios=[{"scenario_seed": 100001, "bed_capacity": 8, "workload_rho": 0.6}],
    )
    assert summary["num_scenarios"] == 1
    assert seen_calls[-1] == (8, 0.6, None, None)
    assert summary["episodes"][0]["seed"] == 100001

    manifest_file, sc_cfg, cal_file = _write_m1_m2_contract_fixtures(tmp_path)
    summary_manifest = evaluate_on_scenarios(
        policy_fn=lambda _o, m: int(np.flatnonzero(m)[0]),
        env_factory=_m2_factory,
        scenarios=[{"scenario_seed": 100001, "bed_capacity": 8, "workload_rho": 0.6}],
        manifest_path=manifest_file,
        seed_role="validation",
    )
    assert summary_manifest["num_scenarios"] == 1
    assert seen_calls[-1] == (None, None, manifest_file, "validation")
    assert load_manifest_id(manifest_file, "fallback") == "validation_manifest_v1"

    # 3. Bounded EpisodeSeedStream guarantees within-run uniqueness + calibration exclusion + YAML bounds.
    assert load_training_seed_bounds(sc_cfg) == (10, 25)
    assert load_calibration_seed_bounds(sc_cfg) == (300, 399)
    overlap_cfg = tmp_path / "overlap_scenarios.yaml"
    overlap_cfg.write_text(
        "training_seed_min: 0\ntraining_seed_max: 350000\ncalibration_seed_min: 300000\ncalibration_seed_max: 399999\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="overlaps"):
        build_training_seed_stream(training_run_seed=5, experiment="A", scenarios_config_path=overlap_cfg)

    assert collect_calibration_seeds(cal_file) == {12, 13, 14}
    built_stream, b_min, b_max = build_training_seed_stream(
        training_run_seed=5,
        experiment="A",
        scenarios_config_path=sc_cfg,
        calibration_report_path=cal_file,
    )
    assert (b_min, b_max) == (10, 25)
    assert CALIBRATION_ESTIMATOR_SEED in built_stream.excluded_seeds

    small_stream = EpisodeSeedStream(
        training_run_seed=5,
        seed_min=10,
        seed_max=20,
        excluded_seeds={12, 13, 14},
    )
    drawn = [small_stream.next_episode_spec()["seed"] for _ in range(8)]
    assert len(set(drawn)) == 8
    assert all(10 <= s <= 20 and s not in {12, 13, 14} for s in drawn)

    # RandomizedTrainingEnv.reset(seed=...) preserves seed_min/seed_max/excluded_seeds.
    wrapped = RandomizedTrainingEnv(
        MockMediAllocEnv(episode_len=4),
        seed_stream=small_stream,
        reward_id="R1",
    )
    wrapped.reset(seed=99)
    assert wrapped.seed_stream.seed_min == 10
    assert wrapped.seed_stream.seed_max == 20
    assert wrapped.seed_stream.excluded_seeds == {12, 13, 14}
    assert 10 <= wrapped.drawn_seeds[-1] <= 20 and wrapped.drawn_seeds[-1] not in {12, 13, 14}

    # 4. Seed inventory export + manifest_id recording in DQN & PPO training.
    inv_path = export_training_seed_inventory(drawn, tmp_path / "inv" / "run_seed_inventory.json")
    assert inv_path.exists()
    assert collect_training_seeds_from_logs(tmp_path / "inv") == sorted(drawn)

    dqn_res = train_dqn(
        DQNTrainConfig(
            training_run_seed=42,
            num_episodes=2,
            eval_freq_episodes=2,
            output_dir=str(tmp_path / "dqn_m"),
            log_dir=str(tmp_path / "dqn_l"),
            validation_manifest_path=str(manifest_file),
            scenarios_config_path=str(sc_cfg),
            calibration_report_path=str(cal_file),
            allow_unfrozen=True,
        ),
        dqn_cfg=DQNConfig(min_buffer_size=4, batch_size=4),
        env_factory=lambda: MockMediAllocEnv(episode_len=4),
    )
    assert Path(dqn_res["seed_inventory_path"]).exists()
    assert load_metadata(dqn_res["final_metadata_path"]).validation_manifest_id == "validation_manifest_v1"

    ppo_res = train_ppo(
        PPOTrainConfig(
            training_run_seed=42,
            total_timesteps=8,
            eval_freq_steps=8,
            output_dir=str(tmp_path / "ppo_m"),
            log_dir=str(tmp_path / "ppo_l"),
            validation_manifest_path=str(manifest_file),
            scenarios_config_path=str(sc_cfg),
            calibration_report_path=str(cal_file),
            allow_unfrozen=True,
        ),
        ppo_cfg=PPOConfig(n_steps=8, batch_size=4, n_epochs=2),
        env_factory=lambda: MockMediAllocEnv(episode_len=4),
    )
    assert Path(ppo_res["seed_inventory_path"]).exists()
    assert load_metadata(ppo_res["final_metadata_path"]).validation_manifest_id == "validation_manifest_v1"


def test_run_wave_yaml_cleaning_and_calibration_isolation(tmp_path: Path) -> None:
    from medialloc.training._common import collect_training_seeds_from_logs

    run_wave_mod = _require_run_wave()
    _clean_yaml_algo_section = run_wave_mod._clean_yaml_algo_section
    run_wave = run_wave_mod.run_wave

    # 1. _clean_yaml_algo_section drops Member 1's `null` stubs and maps key aliases.
    cleaned = _clean_yaml_algo_section(
        {"hidden_sizes": [128, 128], "learning_rate": None, "replay_buffer_size": None, "gamma": 0.99},
        {"hidden_sizes": "hidden_dims", "replay_buffer_size": "buffer_capacity"},
    )
    assert cleaned == {"hidden_dims": [128, 128], "gamma": 0.99}

    # 2. run_wave forwards custom calibration_report_path so excluded seeds stay disjoint.
    manifest_file, sc_cfg, cal_file = _write_m1_m2_contract_fixtures(tmp_path)
    wave_res = run_wave(
        1,
        config_path=None,
        config_override={
            "episode_budget_wave1": 2,
            "dqn": {"eval_freq_episodes": 2, "min_buffer_size": 4, "batch_size": 4},
            "ppo": {"total_timesteps": 8, "eval_freq_steps": 8, "n_steps": 8, "batch_size": 4, "n_epochs": 2},
        },
        algorithms=["dqn", "ppo"],
        seeds=[42],
        env_factory=lambda: MockMediAllocEnv(episode_len=4),
        validation_scenarios=[{"scenario_seed": 100001, "bed_capacity": 8, "workload_rho": 0.6}],
        validation_manifest_path=manifest_file,
        scenarios_config_path=sc_cfg,
        calibration_report_path=cal_file,
        output_root=tmp_path / "wave_m",
        log_root=tmp_path / "wave_l",
        allow_unfrozen=True,
    )
    assert len(wave_res) == 2
    wave_seeds = collect_training_seeds_from_logs(tmp_path / "wave_l")
    assert all(10 <= s <= 25 and s not in {12, 13, 14} for s in wave_seeds)


def _load_live_env_test_context() -> tuple[Any, dict[str, Any], float | None, bool, Path, Path, list[dict[str, Any] | int]]:
    """Skip unless live `medialloc.environment` and `configs/environment.yaml` are present."""
    env_mod = pytest.importorskip("medialloc.environment")
    import yaml
    from medialloc.training._common import load_scenario_manifest

    env_yaml = Path("configs/environment.yaml")
    if not env_yaml.exists():
        pytest.skip("configs/environment.yaml not present in workspace.")

    env_cfg = yaml.safe_load(env_yaml.read_text(encoding="utf-8")) or {}
    e_s_override = 41.3 if env_cfg.get("E_S_rounded") is None else None
    allow_unfrozen = not Path("results/freeze_record.json").exists()
    val_manifest = Path("data/scenario_manifests/validation_manifest.json")
    test_manifest = Path("data/scenario_manifests/test_manifest.json")
    val_subset: list[dict[str, Any] | int] = (
        load_scenario_manifest(val_manifest)[:2] if val_manifest.exists() else [101]
    )
    return env_mod, env_cfg, e_s_override, allow_unfrozen, val_manifest, test_manifest, val_subset


def _verify_calibration_and_manifest_disjointness(
    val_json: dict[str, Any],
    test_json: dict[str, Any],
    training_seeds: list[int],
    *,
    calibration_artifacts: tuple[str | Path, ...] = (
        "results/freeze_record.json",
        "results/calibration_report.json",
    ),
) -> bool:
    """Run strict disjointness validation when calibration seeds exist, or warn when unverified.

    Returns ``True`` only when calibration seeds are non-empty and
    ``validate_manifest_disjointness(..., require_full_isolation=True)`` succeeds.
    Returns ``False`` when isolation is **unverified** (empty calibration inventory or
    unavailable ``medialloc.evaluation.calibrate``) — never an approval, and a
    ``False`` result must never qualify for final freeze.
    """
    from medialloc.training._common import collect_calibration_seeds

    cal_seeds = sorted(collect_calibration_seeds(*calibration_artifacts))
    if not cal_seeds:
        # Preserve M2's strict non-empty guard while explicitly reporting unverified calibration disjointness.
        warnings.warn(
            "Calibration seed inventory is empty; skipping "
            "validate_manifest_disjointness check so calibration "
            "disjointness remains unverified until calibration runs.",
            UserWarning,
            stacklevel=2,
        )
        return False

    try:
        from medialloc.evaluation.calibrate import validate_manifest_disjointness
    except ImportError:
        warnings.warn(
            "medialloc.evaluation.calibrate is unavailable; manifest and "
            "calibration seed disjointness remains unverified.",
            UserWarning,
            stacklevel=2,
        )
        return False

    report = validate_manifest_disjointness(
        val_json,
        test_json,
        training_seeds=training_seeds,
        calibration_seeds=cal_seeds,
        require_full_isolation=True,
    )
    assert report.fully_isolated is True
    return True


def test_real_icu_environment_integration(tmp_path: Path) -> None:
    """Real ICUEnvironment integration test (auto-runs once feat/env is available)."""
    from medialloc.agents import resolve_action_mask
    from medialloc.training._common import (
        collect_calibration_seeds,
        collect_training_seeds_from_logs,
        load_scenario_manifest,
        resolve_env_factory,
    )
    from medialloc.training.checkpoint import load_metadata
    from medialloc.training.train_dqn import DQNTrainConfig, train_dqn
    from medialloc.training.train_ppo import PPOTrainConfig, train_ppo

    env_mod, env_cfg, e_s_override, allow_unfrozen, val_manifest, test_manifest, val_subset = (
        _load_live_env_test_context()
    )

    # 1. resolve_env_factory() resolves Member 1's actual ICUEnvironment + deterministic env_checker invariants.
    from gymnasium.utils import env_checker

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
        env.reset(seed=42)
        env_checker.env_step_passive_checker(env, 3)
        env.reset(seed=123)
        env_checker.check_step_determinism(env, seed=123)
        env_checker.check_returned_data_not_reused(env, seed=123)
        # 2. reset(seed=..., options=...), (13,) float32 obs, (4,) bool mask, and 5-tuple step().
        obs, reset_info = env.reset(
            seed=42,
            options={"bed_capacity": 8, "rho": 0.65, "reward_id": "R2"},
        )
        assert obs.shape == (13,) and obs.dtype == np.float32
        assert reset_info["bed_capacity"] == 8
        assert abs(float(reset_info["workload_rho"]) - 0.65) < 1e-9
        assert reset_info["reward_id"] == "R2"

        mask = resolve_action_mask(env, info=reset_info)
        assert mask.shape == (4,) and mask.dtype == bool and bool(mask[3]) is True
        action = int(np.flatnonzero(mask)[0])
        step_out = env.step(action)
        assert len(step_out) == 5
        next_obs, reward, terminated, truncated, step_info = step_out
        assert next_obs.shape == (13,) and next_obs.dtype == np.float32
        assert isinstance(reward, float)
        assert isinstance(terminated, bool) and isinstance(truncated, bool)
        assert "action_mask" in step_info

        # Training role must reject calibration seeds and the reserved estimator seed (340001).
        import inspect

        if "seed_role" in inspect.signature(env_mod.ICUEnvironment.__init__).parameters:
            with pytest.raises(ValueError):
                env.reset(seed=300001)
            with pytest.raises(ValueError):
                env.reset(seed=340001)
            cal_env = factory(seed_role="calibration")
            try:
                cal_obs, _ = cal_env.reset(seed=300001)
                assert cal_obs.shape == (13,) and cal_obs.dtype == np.float32
                with pytest.raises(ValueError):
                    cal_env.reset(seed=340001)
                with pytest.raises(ValueError):
                    cal_env.reset(seed=42)
            finally:
                cal_env.close()
    finally:
        env.close()

    # 3. Short DQN smoke-training session on real ICUEnvironment.
    dqn_res = train_dqn(
        DQNTrainConfig(
            experiment="A",
            reward_id="R1",
            training_run_seed=42,
            num_episodes=2,
            eval_freq_episodes=2,
            output_dir=str(tmp_path / "models" / "dqn"),
            log_dir=str(tmp_path / "logs" / "dqn"),
            E_S_rounded_override=e_s_override,
            allow_unfrozen=True,
        ),
        dqn_cfg=DQNConfig(min_buffer_size=16, batch_size=16, seed=42),
        validation_scenarios=val_subset,
    )
    assert dqn_res["episodes_completed"] == 2
    assert Path(dqn_res["seed_inventory_path"]).exists()

    # 4. Short MaskablePPO smoke-training session on real ICUEnvironment + ActionMasker.
    ppo_res = train_ppo(
        PPOTrainConfig(
            experiment="A",
            reward_id="R1",
            training_run_seed=42,
            total_timesteps=32,
            eval_freq_steps=32,
            output_dir=str(tmp_path / "models" / "ppo"),
            log_dir=str(tmp_path / "logs" / "ppo"),
            E_S_rounded_override=e_s_override,
            allow_unfrozen=True,
        ),
        ppo_cfg=PPOConfig(n_steps=16, batch_size=8, n_epochs=2, seed=42),
        validation_scenarios=val_subset,
    )
    assert ppo_res["training_steps"] >= 32
    assert Path(ppo_res["seed_inventory_path"]).exists()
    if dqn_res["best_validation_summary"] is not None:
        assert "cohort_metrics_available" in dqn_res["best_validation_summary"]
        if dqn_res["best_validation_summary"]["cohort_metrics_available"]:
            assert "pooled_war" in dqn_res["best_validation_summary"]
            assert dqn_res["selection_status"] in ("selected_feasible_best", "fallback_best_infeasible")
    if ppo_res["best_validation_summary"] is not None:
        assert "cohort_metrics_available" in ppo_res["best_validation_summary"]
        if ppo_res["best_validation_summary"]["cohort_metrics_available"]:
            assert "pooled_war" in ppo_res["best_validation_summary"]
            assert ppo_res["selection_status"] in ("selected_feasible_best", "fallback_best_infeasible")

    # 5. Seed inventory bounds + disjointness against Member 2 manifests & calibration seeds.
    all_train_seeds = collect_training_seeds_from_logs(tmp_path / "logs")
    assert len(all_train_seeds) >= 2
    assert all(0 <= s <= 99_999 for s in all_train_seeds)

    if val_manifest.exists() and test_manifest.exists():
        val_json = json.loads(val_manifest.read_text(encoding="utf-8"))
        test_json = json.loads(test_manifest.read_text(encoding="utf-8"))
        _verify_calibration_and_manifest_disjointness(val_json, test_json, all_train_seeds)

        # 6. Manifest-based evaluation & manifest_id verification.
        assert load_metadata(dqn_res["best_model_path"]).validation_manifest_id == val_json["manifest_id"]
        assert load_metadata(ppo_res["best_model_path"]).validation_manifest_id == val_json["manifest_id"]
        dqn_eval = evaluate_dqn(
            dqn_res["best_model_path"],
            scenarios=load_scenario_manifest(val_manifest)[:2],
            manifest_path=val_manifest,
            E_S_rounded_override=e_s_override,
            seed_role="validation",
            require_training_complete=True,
        )
        ppo_eval = evaluate_ppo(
            ppo_res["best_model_path"],
            scenarios=load_scenario_manifest(test_manifest)[:2],
            manifest_path=test_manifest,
            E_S_rounded_override=e_s_override,
            seed_role="test",
            require_training_complete=True,
        )
        assert dqn_eval["num_scenarios"] == 2
        assert dqn_eval["bed_utilization_available"] is True
        assert 0.0 <= float(dqn_eval["pooled_bed_utilization_pct"]) <= 100.0
        assert ppo_eval["num_scenarios"] == 2
        assert ppo_eval["bed_utilization_available"] is True
        assert 0.0 <= float(ppo_eval["pooled_bed_utilization_pct"]) <= 100.0
        assert ppo_eval["max_invalid_action_prob"] == 0.0

        # Also verify --manifest + --seeds subset evaluation cleanly resolves manifest entries.
        first_test_seed = int(load_scenario_manifest(test_manifest)[0]["scenario_seed"])
        ppo_sub_eval = evaluate_ppo(
            ppo_res["best_model_path"],
            manifest_path=test_manifest,
            unseen_seeds=[first_test_seed],
            E_S_rounded_override=e_s_override,
            require_training_complete=True,
        )
        assert ppo_sub_eval["num_scenarios"] == 1
        assert ppo_sub_eval["episodes"][0]["scenario_seed"] == first_test_seed


def test_real_icu_environment_run_wave_integration(tmp_path: Path) -> None:
    """Real ICUEnvironment + run_wave integration test (requires feat/env and run_wave.py)."""
    import yaml
    from medialloc.training._common import load_scenario_manifest

    _env_mod, _env_cfg, e_s_override, allow_unfrozen, val_manifest, test_manifest, val_subset = (
        _load_live_env_test_context()
    )
    run_wave_mod = _require_run_wave()
    run_wave = run_wave_mod.run_wave
    benchmark_throughput = run_wave_mod.benchmark_throughput

    # 1. Strict null YAML guard against live configs/experiments.yaml.
    exp_cfg_path = Path("configs/experiments.yaml")
    if exp_cfg_path.exists():
        exp_raw = yaml.safe_load(exp_cfg_path.read_text(encoding="utf-8")) or {}
        if exp_raw.get("episode_budget_wave1") is None:
            with pytest.raises(ValueError, match="episode_budget_wave1"):
                run_wave(
                    1,
                    config_path=exp_cfg_path,
                    algorithms=["dqn"],
                    allow_unfrozen=True,
                    smoke_test=False,
                )

    # 2. Live throughput benchmark on ICUEnvironment (with optional M3 Q-Learning when present).
    try:
        from medialloc.agents.q_learning import QLearningAgent
        from medialloc.evaluation.evaluate_q_learning import evaluate_q_learning
    except ImportError:
        QLearningAgent = None  # type: ignore[assignment]
        evaluate_q_learning = None  # type: ignore[assignment]

    if QLearningAgent is not None and evaluate_q_learning is not None and val_manifest.exists() and test_manifest.exists():
        wave_out = run_wave(
            1,
            config_path=None,
            config_override={
                "episode_budget_wave1": 2,
                "dqn": {"eval_freq_episodes": 2, "min_buffer_size": 16, "batch_size": 16},
                "ppo": {"total_timesteps": 32, "eval_freq_steps": 32, "n_steps": 16, "batch_size": 8, "n_epochs": 2},
            },
            seeds=[42],
            validation_scenarios=val_subset,
            output_root=tmp_path / "m3_wave_models",
            log_root=tmp_path / "m3_wave_logs",
            E_S_rounded_override=e_s_override,
            allow_unfrozen=True,
            smoke_test=True,
        )
        assert [r["algorithm"] for r in wave_out] == ["q_learning", "dqn", "ppo"]
        ql_res = wave_out[0]
        loaded_ql, ql_meta = load_checkpoint(
            ql_res["final_checkpoint_path"], require_training_complete=True
        )
        assert isinstance(loaded_ql, QLearningAgent)
        assert ql_meta.algorithm == "q_learning"
        ql_eval = evaluate_q_learning(
            ql_res["final_checkpoint_path"],
            scenarios=load_scenario_manifest(test_manifest)[:2],
            manifest_path=test_manifest,
            seed_role="test",
            E_S_rounded_override=e_s_override,
            require_training_complete=True,
        )
        assert ql_eval["num_scenarios"] == 2

        live_bench = benchmark_throughput(
            env_steps=8,
            dqn_steps=8,
            ppo_steps=8,
            ql_steps=8,
            E_S_rounded_override=e_s_override,
        )
        assert live_bench["q_learning_steps_per_sec"] > 0
    else:
        live_bench = benchmark_throughput(
            env_steps=8,
            dqn_steps=8,
            ppo_steps=8,
            E_S_rounded_override=e_s_override,
        )
        assert live_bench["dqn_steps_per_sec"] > 0
        assert live_bench["ppo_steps_per_sec"] > 0


def test_m3_q_learning_checkpoint_and_wave_bridge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Standalone unit test for Request M3-4: .npz load_checkpoint + run_wave q_learning dispatch."""
    import dataclasses
    import sys
    import types

    run_wave = _require_run_wave().run_wave

    @dataclasses.dataclass
    class _FakeQLConfig:
        alpha: float | None = None
        gamma: float = 0.99
        epsilon_start: float | None = None
        epsilon_min: float | None = None
        epsilon_decay: float | None = None
        fallback_visit_threshold: int = 5
        queue_norm_const: float = 10.0
        seed: int | None = None

        @classmethod
        def from_dict(cls, data: dict) -> "_FakeQLConfig":
            return cls(**data)

        @classmethod
        def provisional_smoke_defaults(cls, **kwargs) -> "_FakeQLConfig":
            return cls(alpha=0.1, epsilon_start=1.0, epsilon_min=0.05, epsilon_decay=0.995, **kwargs)

    class _FakeQLAgent:
        def __init__(self, marker: str = "ok") -> None:
            self.marker = marker

        def save(self, path: str | Path) -> Path:
            target = Path(path)
            if target.suffix != ".npz":
                target = target.with_suffix(".npz")
            target.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(target, q_table=np.zeros((2, 4)))
            return target

        @classmethod
        def load(cls, path: str | Path) -> "_FakeQLAgent":
            with np.load(Path(path), allow_pickle=False) as archive:
                assert "q_table" in archive
            return cls(marker=Path(path).name)

    @dataclasses.dataclass
    class _FakeQLTrainConfig:
        experiment: str = "A"
        reward_id: str = "R1"
        training_run_seed: int = 123
        num_episodes: int | None = None
        eval_freq_episodes: int = 100
        wave: int = 1
        output_dir: str = "models/q_learning"
        log_dir: str = "results/logs/q_learning"
        experiments_config_path: str = "configs/experiments.yaml"
        freeze_record_path: str = "results/freeze_record.json"
        calibration_report_path: str = "results/calibration_report.json"
        scenarios_config_path: str = "configs/scenarios.yaml"
        validation_manifest_path: str = "data/scenario_manifests/validation_manifest.json"
        test_manifest_path: str = "data/scenario_manifests/test_manifest.json"
        validation_manifest_id: str = "val_manifest_v1"
        test_manifest_id: str = "test_manifest_v1"
        E_S_rounded_override: float | None = None
        allow_unfrozen: bool = False
        smoke_test: bool = False

    captured_calls: list[tuple[_FakeQLTrainConfig, _FakeQLConfig | None]] = []

    def _fake_train_ql(cfg: _FakeQLTrainConfig, q_learning_cfg=None, **_kwargs) -> dict:
        captured_calls.append((cfg, q_learning_cfg))
        return {"algorithm": "q_learning", "training_run_seed": cfg.training_run_seed}

    fake_agent_mod = types.ModuleType("medialloc.agents.q_learning")
    fake_agent_mod.QLearningConfig = _FakeQLConfig  # type: ignore[attr-defined]
    fake_agent_mod.QLearningAgent = _FakeQLAgent  # type: ignore[attr-defined]

    fake_train_mod = types.ModuleType("medialloc.training.train_q_learning")
    fake_train_mod.QLearningTrainConfig = _FakeQLTrainConfig  # type: ignore[attr-defined]
    fake_train_mod.train_q_learning = _fake_train_ql  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "medialloc.agents.q_learning", fake_agent_mod)
    monkeypatch.setitem(sys.modules, "medialloc.training.train_q_learning", fake_train_mod)

    # 1. Checkpoint save & .npz load_checkpoint dispatch for algorithm='q_learning'.
    ql_model_path = tmp_path / "ql" / "expA_R1_seed123.npz"
    ql_meta = build_checkpoint_metadata(
        algorithm="q_learning",
        reward_id="R1",
        experiment="A",
        training_run_seed=123,
        training_episodes_completed=5,
        training_steps=20,
        model_path=ql_model_path,
    )
    saved_model, _ = save_checkpoint(_FakeQLAgent(), ql_model_path, ql_meta)
    loaded, loaded_meta = load_checkpoint(saved_model)
    assert isinstance(loaded, _FakeQLAgent)
    assert loaded.marker == "expA_R1_seed123.npz"
    assert loaded_meta.algorithm == "q_learning"

    # 2. run_wave dispatches 'q_learning' cleanly, drops unknown YAML keys, and forwards smoke_test.
    wave_res = run_wave(
        1,
        config_path=None,
        config_override={
            "episode_budget_wave1": 3,
            "q_learning": {
                "alpha": None,
                "fallback_visit_threshold": 7,
                "extra_unused_key": "ignored",
            },
        },
        algorithms=["q_learning"],
        seeds=[42],
        calibration_report_path=tmp_path / "custom_cal.json",
        output_root=tmp_path / "models",
        log_root=tmp_path / "logs",
        allow_unfrozen=True,
        smoke_test=True,
    )
    assert wave_res == [{"algorithm": "q_learning", "training_run_seed": 42}]
    train_cfg, ql_cfg = captured_calls[0]
    assert train_cfg.num_episodes == 3
    assert train_cfg.smoke_test is True
    assert train_cfg.calibration_report_path == str(tmp_path / "custom_cal.json")
    assert Path(train_cfg.output_dir).name == "q_learning"
    assert ql_cfg is not None and ql_cfg.alpha == 0.1 and ql_cfg.fallback_visit_threshold == 7


def test_pooled_cohort_metrics_and_sla_guardrail(tmp_path: Path) -> None:
    """Verify pooled WAR/SLA math, README §10.2 SLA guardrail, and feasible-over-infeasible ranking."""
    from medialloc.training._common import (
        annotate_validation_selection,
        check_sla_guardrail,
        evaluate_on_scenarios,
        selection_score,
    )
    from medialloc.training.train_dqn import DQNTrainConfig, train_dqn

    class _LedgerMockEnv(MockMediAllocEnv):
        def __init__(self, cohort_counts: dict | None = None, **kwargs) -> None:
            super().__init__(episode_len=2, start_all_valid=True, **kwargs)
            self._cohort_counts = cohort_counts or {
                "measured_arrivals": 20,
                "adverse_by_class": {0: 1, 1: 0, 2: 0},
                "adherent_by_class": {0: 9, 1: 5, 2: 5},
                "breached_by_class": {0: 1, 1: 0, 2: 0},
                "right_censored_by_class": {0: 0, 1: 0, 2: 0},
            }

        def step(self, action: int):
            obs, reward, term, trunc, info = super().step(action)
            if trunc:
                info["war"] = 0.15
                info["sla_critical"] = 0.90
                info["sla_urgent"] = 1.00
                info["sla_standard"] = 1.00
                info["cohort_counts"] = self._cohort_counts
            return obs, reward, term, trunc, info

    # 1. Heterogeneous scenario cohorts pool exact numerator/denominator counts.
    counts_iter = iter(
        [
            {
                "measured_arrivals": 10,
                "adverse_by_class": {0: 1, 1: 0, 2: 0},  # weighted = 3
                "adherent_by_class": {0: 4, 1: 3, 2: 3},
                "breached_by_class": {0: 0, 1: 0, 2: 0},
                "right_censored_by_class": {0: 0, 1: 0, 2: 0},
            },
            {
                "measured_arrivals": 30,
                "adverse_by_class": {0: 0, 1: 2, 2: 1},  # weighted = 2*2 + 1 = 5
                "adherent_by_class": {0: 4, 1: 7, 2: 12},
                "breached_by_class": {0: 2, 1: 3, 2: 0},
                "right_censored_by_class": {0: 0, 1: 0, 2: 0},
            },
        ]
    )
    summary = evaluate_on_scenarios(
        policy_fn=lambda _o, m: int(np.flatnonzero(m)[0]),
        env_factory=lambda: _LedgerMockEnv(cohort_counts=next(counts_iter)),
        scenarios=[101, 102],
    )
    assert summary["cohort_metrics_available"] is True
    assert summary["n_measured_arrivals"] == 40
    assert summary["pooled_war"] == pytest.approx((3.0 + 5.0) / 40.0)
    assert summary["pooled_sla"]["critical"] == pytest.approx(8.0 / 10.0)
    assert summary["pooled_sla"]["urgent"] == pytest.approx(10.0 / 13.0)
    assert summary["pooled_sla"]["standard"] == pytest.approx(15.0 / 15.0)

    # 2. Guardrail enforces 5 pp floor per class and ranks feasible > infeasible even at higher WAR.
    baseline_sla = {"critical": 0.90, "urgent": 0.80, "standard": 0.70}
    infeasible_low_war = {
        "mean_return": -1.0,
        "pooled_war": 0.05,
        "pooled_sla": {"critical": 0.84, "urgent": 0.90, "standard": 0.90},
    }
    feasible_higher_war = {
        "mean_return": -5.0,
        "pooled_war": 0.20,
        "pooled_sla": {"critical": 0.85, "urgent": 0.75, "standard": 0.66},
    }
    g_bad = check_sla_guardrail(infeasible_low_war, baseline_sla)
    g_good = check_sla_guardrail(feasible_higher_war, baseline_sla)
    assert g_bad == (False, {"critical": False, "urgent": True, "standard": True})
    assert g_good == (True, {"critical": True, "urgent": True, "standard": True})
    assert selection_score(feasible_higher_war, baseline_sla=baseline_sla) > selection_score(
        infeasible_low_war, baseline_sla=baseline_sla
    )
    assert annotate_validation_selection(feasible_higher_war, baseline_sla=baseline_sla)["selection_status"] == "selected_feasible_best"
    assert annotate_validation_selection(infeasible_low_war, baseline_sla=baseline_sla)["selection_status"] == "fallback_best_infeasible"

    # 3. End-to-end train_dqn records Fixed Priority validation + feasible selection metadata.
    dqn_out = train_dqn(
        DQNTrainConfig(
            training_run_seed=42,
            num_episodes=2,
            eval_freq_episodes=2,
            output_dir=str(tmp_path / "m"),
            log_dir=str(tmp_path / "l"),
            allow_unfrozen=True,
        ),
        dqn_cfg=DQNConfig(min_buffer_size=4, batch_size=4, seed=42),
        env_factory=lambda: _LedgerMockEnv(),
        validation_scenarios=[101, 102],
    )
    assert dqn_out["best_checkpoint_feasible"] is True
    assert dqn_out["selection_status"] == "selected_feasible_best"
    assert dqn_out["fixed_priority_validation"]["cohort_metrics_available"] is True


def test_m4_manifest_subset_seed_role_and_pooled_utilization(tmp_path: Path) -> None:
    """Verify M4 manifest+seeds subsetting, bare-unseen rejection, and capacity-weighted utilization."""
    from medialloc.training._common import (
        compute_pooled_bed_utilization,
        evaluate_on_scenarios,
        resolve_eval_scenarios,
    )

    # 1. DQNAgent.q_values() rejects NaN / Inf observations fail-fast.
    dqn = DQNAgent(DQNConfig(seed=7))
    bad_obs = np.zeros(13, dtype=np.float32)
    bad_obs[0] = np.nan
    with pytest.raises(ValueError, match="NaN or Inf"):
        dqn.q_values(bad_obs)

    # 2. resolve_eval_scenarios() filters manifest subsets when both manifest_path and unseen_seeds are given.
    manifest_file = tmp_path / "test_manifest.json"
    manifest_file.write_text(
        json.dumps(
            {
                "manifest_id": "test_manifest_v1",
                "scenarios": [
                    {
                        "scenario_id": "s1",
                        "bed_capacity": 8,
                        "workload_rho": 0.6,
                        "scenario_seed": 200001,
                        "burn_in_hours": 168,
                        "measured_hours": 336,
                    },
                    {
                        "scenario_id": "s2",
                        "bed_capacity": 12,
                        "workload_rho": 1.2,
                        "scenario_seed": 200002,
                        "burn_in_hours": 168,
                        "measured_hours": 336,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    subset = resolve_eval_scenarios(manifest_path=manifest_file, unseen_seeds=[200002])
    assert len(subset) == 1
    assert isinstance(subset[0], dict) and subset[0]["scenario_seed"] == 200002
    with pytest.raises(ValueError, match="not found in manifest"):
        resolve_eval_scenarios(manifest_path=manifest_file, unseen_seeds=[299999])
    with pytest.raises(ValueError, match="integers"):
        resolve_eval_scenarios(manifest_path=manifest_file, unseen_seeds=[True])  # type: ignore[list-item]

    # 3. evaluate_dqn / evaluate_ppo reject bare unseen_seeds when env_factory=None (live ICUEnvironment),
    # and default seed_role='evaluation' when manifest_path is supplied.
    with pytest.raises(ValueError, match="manifest_path"):
        evaluate_dqn(tmp_path / "unused.pt", unseen_seeds=[200001])
    with pytest.raises(ValueError, match="manifest_path"):
        evaluate_ppo(tmp_path / "unused.zip", unseen_seeds=[200001])

    dqn_path = tmp_path / "m4_dqn.pt"
    dqn_meta = build_checkpoint_metadata(
        algorithm="dqn",
        reward_id="R1",
        experiment="A",
        training_run_seed=42,
        training_episodes_completed=1,
        training_steps=8,
        model_path=dqn_path,
    )
    save_checkpoint(dqn, dqn_path, dqn_meta)

    seen_roles: list[str | None] = []

    def _manifest_role_factory(
        manifest_path: str | Path | None = None,
        seed_role: str | None = None,
    ) -> MockMediAllocEnv:
        seen_roles.append(seed_role)
        return MockMediAllocEnv(episode_len=4)

    dqn_sub_eval = evaluate_dqn(
        dqn_path,
        env_factory=_manifest_role_factory,
        manifest_path=manifest_file,
        unseen_seeds=[200002],
    )
    assert dqn_sub_eval["num_scenarios"] == 1
    assert dqn_sub_eval["episodes"][0]["scenario_seed"] == 200002
    assert seen_roles == ["evaluation"]

    # 4. Capacity-weighted pooled bed utilization validation & evaluation wiring.
    with pytest.raises(ValueError, match="out of bounds"):
        compute_pooled_bed_utilization([([9], 8)], measured_hours=1)
    util_res = compute_pooled_bed_utilization(
        [([4, 4], 8), ([6, 6], 12)],
        measured_hours=2,
    )
    assert util_res["available"] is True
    assert util_res["pooled_bed_utilization_pct"] == pytest.approx(50.0)

    class _OccupancyMockEnv(MockMediAllocEnv):
        def __init__(self, b_cap: int) -> None:
            super().__init__(episode_len=2, start_all_valid=True)
            self.B = b_cap
            self.hourly_occupancies = [b_cap // 2] * 336

    occ_eval = evaluate_on_scenarios(
        policy_fn=lambda _o, m: int(np.flatnonzero(m)[0]),
        env_factory=lambda B=8, rho=0.6: _OccupancyMockEnv(int(B)),
        scenarios=[
            {"seed": 101, "B": 8, "rho": 0.6},
            {"seed": 102, "B": 12, "rho": 0.9},
        ],
    )
    assert occ_eval["bed_utilization_available"] is True
    assert occ_eval["pooled_bed_utilization_pct"] == pytest.approx(50.0)
    assert occ_eval["total_occupied_bed_hours"] == (4 + 6) * 336
    assert occ_eval["total_available_bed_hours"] == (8 + 12) * 336

    no_occ_eval = evaluate_on_scenarios(
        policy_fn=lambda _o, m: int(np.flatnonzero(m)[0]),
        env_factory=lambda: MockMediAllocEnv(episode_len=2),
        scenarios=[101],
    )
    assert no_occ_eval["bed_utilization_available"] is False
    assert no_occ_eval["pooled_bed_utilization_pct"] is None


def test_run_wave_yaml_null_guards_and_ql_benchmark(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify run_wave DEFAULT_SEEDS, YAML null-stub rejection, deep merge, and Q-Learning benchmark."""
    import dataclasses
    import sys
    import types

    run_wave_mod = _require_run_wave()
    DEFAULT_SEEDS = run_wave_mod.DEFAULT_SEEDS
    run_wave = run_wave_mod.run_wave
    benchmark_throughput = run_wave_mod.benchmark_throughput

    assert DEFAULT_SEEDS == (42, 123, 7)

    # 1. run_wave rejects unfilled null stubs in an active YAML file unless smoke_test=True,
    # and deep-merges partial overrides without dropping sibling YAML keys.
    exp_yaml = tmp_path / "experiments.yaml"
    exp_yaml.write_text(
        "\n".join(
            [
                "wave1_training_run_seeds: [42]",
                "episode_budget_wave1: null",
                "dqn:",
                "  hidden_sizes: [64, 64]",
                "  learning_rate: null",
                "  gamma: 0.99",
                "ppo:",
                "  learning_rate: null",
                "  gamma: 0.99",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="episode_budget_wave1"):
        run_wave(
            1,
            config_path=exp_yaml,
            algorithms=["dqn"],
            env_factory=lambda: MockMediAllocEnv(episode_len=2),
            allow_unfrozen=True,
            smoke_test=False,
        )
    with pytest.raises(ValueError, match="learning_rate"):
        run_wave(
            1,
            config_path=exp_yaml,
            config_override={"episode_budget_wave1": 2},
            algorithms=["dqn"],
            env_factory=lambda: MockMediAllocEnv(episode_len=2),
            allow_unfrozen=True,
            smoke_test=False,
        )

    smoke_res = run_wave(
        1,
        config_path=exp_yaml,
        config_override={"dqn": {"num_episodes": 2, "eval_freq_episodes": 2, "min_buffer_size": 4, "batch_size": 4}},
        algorithms=["dqn"],
        env_factory=lambda: MockMediAllocEnv(episode_len=2),
        output_root=tmp_path / "models",
        log_root=tmp_path / "logs",
        allow_unfrozen=True,
        smoke_test=True,
    )
    assert len(smoke_res) == 1
    assert smoke_res[0]["episodes_completed"] == 2
    assert "seed42" in smoke_res[0]["run_stem"]

    # Deep merge preserved `hidden_sizes: [64, 64]` from YAML while merging `num_episodes`.
    loaded_smoke, _ = load_checkpoint(smoke_res[0]["final_model_path"])
    assert isinstance(loaded_smoke, DQNAgent)
    assert loaded_smoke.config.hidden_dims == (64, 64)

    # 2. benchmark_throughput() includes optional Q-Learning steps/sec when M3's module is present.
    @dataclasses.dataclass
    class _BenchQLConfig:
        seed: int | None = None

        @classmethod
        def provisional_smoke_defaults(cls, seed: int | None = None) -> "_BenchQLConfig":
            return cls(seed=seed)

    class _BenchQLAgent:
        def __init__(self, cfg: _BenchQLConfig) -> None:
            self.cfg = cfg

        def select_action(self, obs, mask, *, bed_capacity: int, deterministic: bool = False) -> int:
            return int(np.flatnonzero(mask)[0])

        def update(self, obs, action, reward, next_obs, terminated, next_mask, *, bed_capacity: int) -> dict[str, float]:
            return {"abs_td_error": 0.0}

        def decay_epsilon(self) -> float:
            return 0.99

    fake_ql = types.ModuleType("medialloc.agents.q_learning")
    fake_ql.QLearningConfig = _BenchQLConfig  # type: ignore[attr-defined]
    fake_ql.QLearningAgent = _BenchQLAgent  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "medialloc.agents.q_learning", fake_ql)

    ql_bench = benchmark_throughput(
        env_factory=lambda: MockMediAllocEnv(episode_len=4),
        env_steps=16,
        dqn_steps=16,
        ppo_steps=16,
        ql_steps=16,
        seed=42,
    )
    assert ql_bench["q_learning_steps_per_sec"] > 0
    assert ql_bench["est_minutes_per_600k_q_learning_steps"] >= 0


def test_calibration_disjointness_empty_inventory_warns_without_invoking_validator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Empty calibration inventory emits UserWarning and never invokes validate_manifest_disjointness."""
    import sys
    import types

    called: list[dict[str, Any]] = []

    def _forbidden_validator(*args: Any, **kwargs: Any) -> Any:
        called.append({"args": args, "kwargs": kwargs})
        raise AssertionError("validate_manifest_disjointness must not be called for empty calibration seeds.")

    fake_cal_mod = types.ModuleType("medialloc.evaluation.calibrate")
    fake_cal_mod.validate_manifest_disjointness = _forbidden_validator  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "medialloc.evaluation.calibrate", fake_cal_mod)

    empty_cal = tmp_path / "empty_cal.json"
    empty_cal.write_text(json.dumps({"calibration_seeds": []}), encoding="utf-8")

    with pytest.warns(UserWarning, match="Calibration seed inventory is empty"):
        verified = _verify_calibration_and_manifest_disjointness(
            {"manifest_id": "val", "scenarios": []},
            {"manifest_id": "test", "scenarios": []},
            [1, 2, 3],
            calibration_artifacts=(tmp_path / "missing_freeze.json", empty_cal),
        )

    assert verified is False
    assert called == []


def test_calibration_disjointness_non_empty_inventory_enforces_full_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Non-empty calibration inventory enforces require_full_isolation=True and propagates failures."""
    import sys
    import types

    cal_file = tmp_path / "calibration_report.json"
    cal_file.write_text(json.dumps({"calibration_seeds": [300001, 300002]}), encoding="utf-8")
    val_json = {"manifest_id": "val", "scenarios": [{"scenario_seed": 100001}]}
    test_json = {"manifest_id": "test", "scenarios": [{"scenario_seed": 200001}]}

    recorded_calls: list[dict[str, Any]] = []

    class _Report:
        def __init__(self, fully_isolated: bool) -> None:
            self.fully_isolated = fully_isolated

    def _passing_validator(
        v: dict[str, Any],
        t: dict[str, Any],
        *,
        training_seeds: list[int],
        calibration_seeds: list[int],
        require_full_isolation: bool = False,
    ) -> _Report:
        recorded_calls.append(
            {
                "val": v,
                "test": t,
                "training_seeds": training_seeds,
                "calibration_seeds": calibration_seeds,
                "require_full_isolation": require_full_isolation,
            }
        )
        return _Report(fully_isolated=True)

    fake_cal_mod = types.ModuleType("medialloc.evaluation.calibrate")
    fake_cal_mod.validate_manifest_disjointness = _passing_validator  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "medialloc.evaluation.calibrate", fake_cal_mod)

    verified = _verify_calibration_and_manifest_disjointness(
        val_json,
        test_json,
        [10, 20],
        calibration_artifacts=(cal_file,),
    )
    assert verified is True
    assert len(recorded_calls) == 1
    assert recorded_calls[0]["calibration_seeds"] == [300001, 300002]
    assert recorded_calls[0]["training_seeds"] == [10, 20]
    assert recorded_calls[0]["require_full_isolation"] is True

    # Isolation failure via fully_isolated=False must propagate as AssertionError.
    fake_cal_mod.validate_manifest_disjointness = (  # type: ignore[attr-defined]
        lambda *_a, **_kw: _Report(fully_isolated=False)
    )
    with pytest.raises(AssertionError):
        _verify_calibration_and_manifest_disjointness(
            val_json,
            test_json,
            [10, 20],
            calibration_artifacts=(cal_file,),
        )

    # Isolation failure via ValueError (e.g. seed collision) must propagate rather than be swallowed.
    def _failing_validator(*_a: Any, **_kw: Any) -> _Report:
        raise ValueError("Training seeds overlap with calibration seeds: [300001]")

    fake_cal_mod.validate_manifest_disjointness = _failing_validator  # type: ignore[attr-defined]
    with pytest.raises(ValueError, match="overlap with calibration seeds"):
        _verify_calibration_and_manifest_disjointness(
            val_json,
            test_json,
            [300001],
            calibration_artifacts=(cal_file,),
        )


def test_calibration_disjointness_non_empty_inventory_missing_calibrate_warns_unverified(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Non-empty calibration seeds with unimportable calibrate module warn as unverified and return False."""
    import sys

    cal_file = tmp_path / "calibration_report.json"
    cal_file.write_text(json.dumps({"calibration_seeds": [300001, 300002]}), encoding="utf-8")
    val_json = {"manifest_id": "val", "scenarios": [{"scenario_seed": 100001}]}
    test_json = {"manifest_id": "test", "scenarios": [{"scenario_seed": 200001}]}

    # Simulate medialloc.evaluation.calibrate being unavailable -> raises ModuleNotFoundError (ImportError).
    monkeypatch.setitem(sys.modules, "medialloc.evaluation.calibrate", None)

    with pytest.warns(UserWarning, match="remains unverified") as recorded_warnings:
        verified = _verify_calibration_and_manifest_disjointness(
            val_json,
            test_json,
            [10, 20],
            calibration_artifacts=(cal_file,),
        )

    assert verified is False
    assert len(recorded_warnings) == 1
    msg = str(recorded_warnings[0].message)
    assert "medialloc.evaluation.calibrate is unavailable" in msg
    assert "unverified" in msg
    assert "fully_isolated" not in msg and "approved" not in msg.lower()


def test_hardened_freeze_gate_validation_and_smoke_restriction(tmp_path: Path) -> None:
    """Verify hardened freeze gate rejects uncertified, mismatched, or non-smoke bypass runs."""
    freeze_file, cal_report_file, base_payload = _build_valid_freeze_fixture(tmp_path)

    # 1. Valid certified freeze record passes
    loaded = ensure_freeze_gate(
        freeze_file,
        allow_unfrozen=False,
        calibration_report_path=cal_report_file,
        calibration_manifest_path=base_payload["calibration_manifest_path"],
    )
    assert loaded is not None and loaded["freeze_certified"] is True

    # 2. allow_unfrozen=True is rejected outside smoke tests
    with pytest.raises(ValueError, match="restricted to smoke tests"):
        ensure_freeze_gate(tmp_path / "missing.json", allow_unfrozen=True, is_smoke_test=False)

    # 3. Missing freeze_certified=True is rejected
    bad_cert = dict(base_payload, freeze_certified=False)
    bad_file = tmp_path / "bad_cert.json"
    bad_file.write_text(json.dumps(bad_cert), encoding="utf-8")
    with pytest.raises(ValueError, match="freeze_certified"):
        ensure_freeze_gate(bad_file, calibration_report_path=cal_report_file)

    # 4. Source SHA-256 mismatch is rejected
    bad_src = dict(base_payload)
    bad_src["source_hashes"] = {"src/medialloc/agents/dqn.py": "f" * 64}
    bad_src_file = tmp_path / "bad_src.json"
    bad_src_file.write_text(json.dumps(bad_src), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        ensure_freeze_gate(bad_src_file, calibration_report_path=cal_report_file)

    # 5. Calibrated p0_k parity mismatch against calibration_report.json is rejected
    bad_p0 = json.loads(json.dumps(base_payload))
    bad_p0["environment_parameters"]["p0_k"]["critical"] = 0.02
    bad_p0_file = tmp_path / "bad_p0.json"
    bad_p0_file.write_text(json.dumps(bad_p0), encoding="utf-8")
    with pytest.raises(ValueError, match="p0_k.critical"):
        ensure_freeze_gate(
            bad_p0_file,
            calibration_report_path=cal_report_file,
            calibration_manifest_path=base_payload["calibration_manifest_path"],
        )

    # 6. Invalid commit SHA format is rejected
    bad_sha = dict(base_payload, frozen_integration_commit_sha="not-a-sha")
    bad_sha_file = tmp_path / "bad_sha.json"
    bad_sha_file.write_text(json.dumps(bad_sha), encoding="utf-8")
    with pytest.raises(ValueError, match="frozen_integration_commit_sha"):
        ensure_freeze_gate(bad_sha_file, calibration_report_path=cal_report_file)

    # 7. Exact raw-byte SHA-256 is enforced (CRLF vs LF line-ending difference is rejected)
    import hashlib

    crlf_root = tmp_path / "crlf_repo"
    (crlf_root / "src" / "medialloc" / "agents").mkdir(parents=True, exist_ok=True)
    text_file = crlf_root / "src" / "medialloc" / "agents" / "dqn.py"
    text_file.write_bytes(b"line1\r\nline2\r\n")
    lf_hash = hashlib.sha256(b"line1\nline2\n").hexdigest()
    crlf_hash = hashlib.sha256(b"line1\r\nline2\r\n").hexdigest()
    crlf_payload = json.loads(json.dumps(base_payload))
    crlf_payload["source_hashes"] = {"src/medialloc/agents/dqn.py": lf_hash}
    crlf_freeze = tmp_path / "crlf_freeze.json"
    crlf_freeze.write_text(json.dumps(crlf_payload), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        ensure_freeze_gate(
            crlf_freeze,
            allow_unfrozen=False,
            repo_root=crlf_root,
            calibration_report_path=cal_report_file,
            calibration_manifest_path=base_payload["calibration_manifest_path"],
            verify_git_commit=False,
        )
    crlf_payload["source_hashes"] = {"src/medialloc/agents/dqn.py": crlf_hash}
    crlf_freeze.write_text(json.dumps(crlf_payload), encoding="utf-8")
    assert (
        ensure_freeze_gate(
            crlf_freeze,
            allow_unfrozen=False,
            repo_root=crlf_root,
            calibration_report_path=cal_report_file,
            calibration_manifest_path=base_payload["calibration_manifest_path"],
            verify_git_commit=False,
        )
        is not None
    )

    # 8. Missing source or artifact files are never silently skipped
    missing_src = json.loads(json.dumps(base_payload))
    missing_src["source_hashes"] = {"src/medialloc/does_not_exist.py": "a" * 64}
    missing_src_file = tmp_path / "missing_src.json"
    missing_src_file.write_text(json.dumps(missing_src), encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="does_not_exist.py"):
        ensure_freeze_gate(
            missing_src_file,
            allow_unfrozen=False,
            calibration_report_path=cal_report_file,
            calibration_manifest_path=base_payload["calibration_manifest_path"],
        )

    missing_art = json.loads(json.dumps(crlf_payload))
    missing_art["artifact_hashes"]["environment_config_sha256"] = "b" * 64
    missing_art_file = tmp_path / "missing_art.json"
    missing_art_file.write_text(json.dumps(missing_art), encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="environment_config_sha256"):
        ensure_freeze_gate(
            missing_art_file,
            allow_unfrozen=False,
            repo_root=crlf_root,
            calibration_report_path=cal_report_file,
            calibration_manifest_path=base_payload["calibration_manifest_path"],
            environment_config_path=tmp_path / "missing_env.yaml",
            verify_git_commit=False,
        )

    # 9. Explicit smoke test with allow_unfrozen=True ignores an unrelated certified freeze record
    assert (
        ensure_freeze_gate(
            missing_src_file,
            allow_unfrozen=True,
            is_smoke_test=True,
            calibration_report_path=cal_report_file,
        )
        is None
    )

    # 10. Regression coverage for absolute Windows paths and repo_root-relative paths
    from pathlib import PureWindowsPath
    from medialloc.training._common import _normalize_repo_relpath, _resolve_repo_path

    win_abs_backslash = r"C:\Users\tester\AppData\Local\Temp\cal_manifest.json"
    win_abs_slash = "C:/Users/tester/AppData/Local/Temp/cal_manifest.json"
    norm_bs = _normalize_repo_relpath(win_abs_backslash)
    norm_sl = _normalize_repo_relpath(win_abs_slash)
    assert PureWindowsPath(str(norm_bs)).is_absolute()
    assert PureWindowsPath(str(norm_sl)).is_absolute()

    isolated_repo = tmp_path / "isolated_repo"
    (isolated_repo / "src" / "medialloc" / "agents").mkdir(parents=True, exist_ok=True)
    rel_src_file = isolated_repo / "src" / "medialloc" / "agents" / "dqn.py"
    rel_src_file.write_bytes(b"exact-bytes-check\n")
    rel_src_hash = hashlib.sha256(b"exact-bytes-check\n").hexdigest()

    assert _resolve_repo_path(win_abs_backslash, isolated_repo) == Path(win_abs_backslash)
    assert _resolve_repo_path(r"src\medialloc\agents\dqn.py", isolated_repo) == rel_src_file

    abs_artifacts_dir = tmp_path / "external_abs_artifacts"
    abs_artifacts_dir.mkdir(parents=True, exist_ok=True)
    abs_manifest = abs_artifacts_dir / "calibration_manifest.json"
    abs_report = abs_artifacts_dir / "calibration_report.json"
    abs_manifest.write_text(Path(base_payload["calibration_manifest_path"]).read_text(encoding="utf-8"), encoding="utf-8")
    abs_report.write_text(cal_report_file.read_text(encoding="utf-8"), encoding="utf-8")

    mixed_payload = json.loads(json.dumps(base_payload))
    mixed_payload["calibration_manifest_path"] = str(abs_manifest)
    mixed_payload["calibration_report_path"] = str(abs_report)
    mixed_payload["source_hashes"] = {r"src\medialloc\agents\dqn.py": rel_src_hash}
    mixed_payload["artifact_hashes"] = {
        "calibration_manifest_sha256": hashlib.sha256(abs_manifest.read_bytes()).hexdigest(),
        "calibration_report_sha256": hashlib.sha256(abs_report.read_bytes()).hexdigest(),
    }
    mixed_freeze = tmp_path / "mixed_paths_freeze.json"
    mixed_freeze.write_text(json.dumps(mixed_payload), encoding="utf-8")

    # Resolving without path overrides uses absolute JSON paths directly and relative source against repo_root
    verified_mixed = ensure_freeze_gate(
        mixed_freeze,
        allow_unfrozen=False,
        repo_root=isolated_repo,
        verify_git_commit=False,
    )
    assert verified_mixed is not None and verified_mixed["freeze_certified"] is True

"""Masked Proximal Policy Optimization (MaskablePPO) wrapper for MediAlloc."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Callable

import gymnasium as gym
import numpy as np
import torch
from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker

from medialloc.agents._mask_utils import resolve_action_mask, validate_action_mask


@dataclass
class PPOConfig:
    """Configuration for sb3-contrib MaskablePPO."""

    gamma: float = 0.99
    learning_rate: float = 3e-4
    n_steps: int = 2048
    batch_size: int = 64
    n_epochs: int = 10
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    net_arch: tuple[int, ...] = (128, 128)
    tensorboard_log: str | None = None
    device: str = "auto"
    verbose: int = 0
    seed: int | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a JSON-friendly dictionary."""
        data = asdict(self)
        data["net_arch"] = list(self.net_arch)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PPOConfig:
        """Reconstruct a PPOConfig from a dictionary, ignoring unknown extra keys."""
        known = {f.name for f in fields(cls)}
        normalized = {k: v for k, v in data.items() if k in known}
        if "net_arch" in normalized:
            normalized["net_arch"] = tuple(normalized["net_arch"])
        return cls(**normalized)


def wrap_with_action_masker(
    env: gym.Env,
    mask_fn: Callable[[gym.Env], np.ndarray] | None = None,
) -> ActionMasker:
    """Wrap an environment with sb3-contrib's ActionMasker."""
    if isinstance(env, ActionMasker):
        return env
    resolved_fn = mask_fn or (lambda target_env: resolve_action_mask(target_env))
    return ActionMasker(env, resolved_fn)


class MaskablePPOAgent:
    """Wrapper around `sb3_contrib.MaskablePPO` enforcing strict action masking."""

    def __init__(
        self,
        env: gym.Env | None = None,
        config: PPOConfig | None = None,
        mask_fn: Callable[[gym.Env], np.ndarray] | None = None,
        model: MaskablePPO | None = None,
    ) -> None:
        self.config = config or PPOConfig()
        self.env = wrap_with_action_masker(env, mask_fn=mask_fn) if env is not None else None

        if model is not None:
            self.model = model
            return

        if self.env is None:
            raise ValueError("Either `env` or an already loaded `model` must be provided.")

        arch = list(self.config.net_arch)
        self.model = MaskablePPO(
            policy="MlpPolicy",
            env=self.env,
            learning_rate=self.config.learning_rate,
            n_steps=self.config.n_steps,
            batch_size=self.config.batch_size,
            n_epochs=self.config.n_epochs,
            gamma=self.config.gamma,
            gae_lambda=self.config.gae_lambda,
            clip_range=self.config.clip_range,
            ent_coef=self.config.ent_coef,
            vf_coef=self.config.vf_coef,
            max_grad_norm=self.config.max_grad_norm,
            tensorboard_log=self.config.tensorboard_log,
            policy_kwargs={"net_arch": {"pi": arch, "vf": arch}},
            verbose=self.config.verbose,
            seed=self.config.seed,
            device=self.config.device,
        )

    def learn(
        self,
        total_timesteps: int,
        callback: Any = None,
        reset_num_timesteps: bool = True,
        tb_log_name: str = "MaskablePPO",
        progress_bar: bool = False,
    ) -> MaskablePPOAgent:
        """Train the MaskablePPO policy for `total_timesteps` environment steps."""
        self.model.learn(
            total_timesteps=total_timesteps,
            callback=callback,
            reset_num_timesteps=reset_num_timesteps,
            tb_log_name=tb_log_name,
            progress_bar=progress_bar,
        )
        return self

    def select_action(
        self,
        obs: np.ndarray,
        action_mask: np.ndarray,
        deterministic: bool = True,
    ) -> int:
        """Select a valid action given observation and action mask."""
        mask = validate_action_mask(action_mask)
        action, _ = self.model.predict(
            np.asarray(obs, dtype=np.float32),
            deterministic=deterministic,
            action_masks=mask,
        )
        action_int = int(action)
        if not mask[action_int]:
            raise RuntimeError(
                f"MaskablePPO selected invalid action {action_int} under mask {mask}."
            )
        return action_int

    @torch.no_grad()
    def action_probabilities(
        self,
        obs: np.ndarray,
        action_mask: np.ndarray,
    ) -> np.ndarray:
        """Return masked action probabilities for verifying invalid actions have 0.0 mass."""
        mask = validate_action_mask(action_mask)
        obs_arr = np.asarray(obs, dtype=np.float32)
        obs_tensor, _ = self.model.policy.obs_to_tensor(obs_arr)
        distribution = self.model.policy.get_distribution(
            obs_tensor, action_masks=mask[np.newaxis, :]
        )
        probs = distribution.distribution.probs.squeeze(0).cpu().numpy()
        return probs

    def save(self, path: str | Path) -> Path:
        """Save the MaskablePPO model to a `.zip` file."""
        target_path = Path(path)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        # MaskablePPO.save appends `.zip` if not present; normalize to return exact file path.
        self.model.save(target_path)
        return target_path if target_path.suffix == ".zip" else target_path.with_suffix(".zip")

    @classmethod
    def load(
        cls,
        path: str | Path,
        env: gym.Env | None = None,
        mask_fn: Callable[[gym.Env], np.ndarray] | None = None,
        device: str = "auto",
        config: PPOConfig | None = None,
    ) -> MaskablePPOAgent:
        """Load a saved MaskablePPO `.zip` checkpoint for inference or continued training."""
        wrapped_env = (
            wrap_with_action_masker(env, mask_fn=mask_fn) if env is not None else None
        )
        loaded_model = MaskablePPO.load(Path(path), env=wrapped_env, device=device)
        return cls(
            env=wrapped_env,
            config=config or PPOConfig(device=device),
            mask_fn=mask_fn,
            model=loaded_model,
        )

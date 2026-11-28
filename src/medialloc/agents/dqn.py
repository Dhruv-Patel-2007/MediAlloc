"""Masked Deep Q-Network (DQN) agent for MediAlloc (Specification v3.3.2)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from medialloc.agents._mask_utils import validate_action_mask


@dataclass
class DQNConfig:
    """Configuration for the masked DQN agent."""

    obs_dim: int = 13
    action_dim: int = 4
    hidden_dims: tuple[int, ...] = (128, 128)
    gamma: float = 0.99
    learning_rate: float = 3e-4
    batch_size: int = 64
    buffer_capacity: int = 100_000
    min_buffer_size: int = 1_000
    target_update_freq: int = 500
    tau: float = 1.0
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay_steps: int = 50_000
    max_grad_norm: float = 10.0
    loss_fn: Literal["smooth_l1", "mse"] = "smooth_l1"
    device: str = "auto"
    seed: int | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a JSON/checkpoint-friendly dictionary."""
        data = asdict(self)
        data["hidden_dims"] = list(self.hidden_dims)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DQNConfig:
        """Reconstruct a DQNConfig from a dictionary, ignoring unknown extra keys."""
        known = {f.name for f in fields(cls)}
        normalized = {k: v for k, v in data.items() if k in known}
        if "hidden_dims" in normalized:
            normalized["hidden_dims"] = tuple(normalized["hidden_dims"])
        return cls(**normalized)


class QNetwork(nn.Module):
    """Feed-forward Q-network mapping 13D observations to 4 action Q-values."""

    def __init__(
        self,
        obs_dim: int = 13,
        action_dim: int = 4,
        hidden_dims: tuple[int, ...] = (128, 128),
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        in_dim = obs_dim
        for width in hidden_dims:
            layers.append(nn.Linear(in_dim, width))
            layers.append(nn.ReLU())
            in_dim = width
        layers.append(nn.Linear(in_dim, action_dim))
        self.network = nn.Sequential(*layers)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Compute unmasked Q-values for a batch of observations."""
        return self.network(obs)


class ReplayBuffer:
    """Fixed-capacity ring buffer storing masked transitions."""

    def __init__(
        self,
        capacity: int,
        obs_dim: int = 13,
        action_dim: int = 4,
        seed: int | None = None,
    ) -> None:
        if capacity <= 0:
            raise ValueError(f"Replay buffer capacity must be positive, got {capacity}.")
        self.capacity = capacity
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self._rng = np.random.default_rng(seed)

        self._obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self._actions = np.zeros((capacity,), dtype=np.int64)
        self._rewards = np.zeros((capacity,), dtype=np.float32)
        self._next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self._dones = np.zeros((capacity,), dtype=np.float32)
        self._next_masks = np.zeros((capacity, action_dim), dtype=bool)

        self._ptr = 0
        self._size = 0

    def __len__(self) -> int:
        return self._size

    def add(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
        next_action_mask: np.ndarray,
    ) -> None:
        """Store a single transition along with next-state valid-action mask."""
        valid_next_mask = validate_action_mask(next_action_mask, self.action_dim)
        self._obs[self._ptr] = np.asarray(obs, dtype=np.float32)
        self._actions[self._ptr] = int(action)
        self._rewards[self._ptr] = float(reward)
        self._next_obs[self._ptr] = np.asarray(next_obs, dtype=np.float32)
        self._dones[self._ptr] = float(done)
        self._next_masks[self._ptr] = valid_next_mask

        self._ptr = (self._ptr + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def sample(
        self,
        batch_size: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, ...]:
        """Sample a minibatch of transitions on the requested Torch device."""
        if self._size < batch_size:
            raise ValueError(
                f"Cannot sample {batch_size} transitions from buffer of size {self._size}."
            )
        indices = self._rng.integers(0, self._size, size=batch_size)
        return (
            torch.as_tensor(self._obs[indices], dtype=torch.float32, device=device),
            torch.as_tensor(self._actions[indices], dtype=torch.int64, device=device),
            torch.as_tensor(self._rewards[indices], dtype=torch.float32, device=device),
            torch.as_tensor(self._next_obs[indices], dtype=torch.float32, device=device),
            torch.as_tensor(self._dones[indices], dtype=torch.float32, device=device),
            torch.as_tensor(self._next_masks[indices], dtype=torch.bool, device=device),
        )


def _resolve_device(device: str | torch.device) -> torch.device:
    if isinstance(device, torch.device):
        return device
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


class DQNAgent:
    """Masked DQN agent with replay buffer, target network, and masked Bellman updates."""

    def __init__(self, config: DQNConfig | None = None) -> None:
        self.config = config or DQNConfig()
        self.device = _resolve_device(self.config.device)

        if self.config.seed is not None:
            torch.manual_seed(self.config.seed)
        self._rng = np.random.default_rng(self.config.seed)

        self.q_net = QNetwork(
            obs_dim=self.config.obs_dim,
            action_dim=self.config.action_dim,
            hidden_dims=self.config.hidden_dims,
        ).to(self.device)
        self.target_net = QNetwork(
            obs_dim=self.config.obs_dim,
            action_dim=self.config.action_dim,
            hidden_dims=self.config.hidden_dims,
        ).to(self.device)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.target_net.eval()

        self.optimizer = torch.optim.Adam(
            self.q_net.parameters(), lr=self.config.learning_rate
        )
        self.replay_buffer = ReplayBuffer(
            capacity=self.config.buffer_capacity,
            obs_dim=self.config.obs_dim,
            action_dim=self.config.action_dim,
            seed=self.config.seed,
        )

        self.env_steps = 0
        self.train_steps = 0

    @property
    def epsilon(self) -> float:
        """Current exploration rate under linear schedule."""
        if self.config.eps_decay_steps <= 0:
            return self.config.eps_end
        progress = min(1.0, self.env_steps / float(self.config.eps_decay_steps))
        return self.config.eps_start + progress * (
            self.config.eps_end - self.config.eps_start
        )

    @torch.no_grad()
    def q_values(
        self,
        obs: np.ndarray,
        action_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """Compute Q-values for a single observation, optionally masking invalid actions."""
        obs_arr = np.asarray(obs, dtype=np.float32)
        if obs_arr.shape != (self.config.obs_dim,):
            raise ValueError(
                f"Expected observation of shape ({self.config.obs_dim},), got {obs_arr.shape}."
            )
        if not np.all(np.isfinite(obs_arr)):
            raise ValueError("Observation contains NaN or Inf values.")
        obs_tensor = torch.as_tensor(obs_arr, dtype=torch.float32, device=self.device).unsqueeze(0)
        q_vals = self.q_net(obs_tensor).squeeze(0).cpu().numpy()
        if action_mask is not None:
            mask = validate_action_mask(action_mask, self.config.action_dim)
            q_vals = np.where(mask, q_vals, -np.inf)
        return q_vals

    def select_action(
        self,
        obs: np.ndarray,
        action_mask: np.ndarray,
        deterministic: bool = False,
    ) -> int:
        """Select a valid action using masked epsilon-greedy or greedy decoding."""
        mask = validate_action_mask(action_mask, self.config.action_dim)
        if not deterministic and self._rng.random() < self.epsilon:
            valid_actions = np.flatnonzero(mask)
            return int(self._rng.choice(valid_actions))

        masked_q = self.q_values(obs, action_mask=mask)
        if not np.all(np.isfinite(masked_q[mask])):
            raise RuntimeError(f"Non-finite Q-values encountered on valid actions: {masked_q}")
        action = int(np.argmax(masked_q))
        if not mask[action]:
            raise RuntimeError(f"DQN selected invalid action {action} under mask {mask}.")
        return action

    def store_transition(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
        next_action_mask: np.ndarray,
    ) -> None:
        """Record a transition in replay memory and advance environment step count."""
        self.replay_buffer.add(
            obs=obs,
            action=action,
            reward=reward,
            next_obs=next_obs,
            done=done,
            next_action_mask=next_action_mask,
        )
        self.env_steps += 1

    @torch.no_grad()
    def compute_masked_td_targets(
        self,
        rewards: torch.Tensor,
        next_obs: torch.Tensor,
        dones: torch.Tensor,
        next_action_masks: torch.Tensor,
    ) -> torch.Tensor:
        """Compute masked Bellman targets: r + gamma * (1 - d) * max_{a' valid} Q_target(s', a')."""
        next_q = self.target_net(next_obs)
        masked_next_q = next_q.masked_fill(~next_action_masks, float("-inf"))
        max_next_q = masked_next_q.max(dim=1).values
        return rewards + self.config.gamma * (1.0 - dones) * max_next_q

    def _sync_target_network(self) -> None:
        if self.config.tau >= 1.0:
            if self.train_steps % self.config.target_update_freq == 0:
                self.target_net.load_state_dict(self.q_net.state_dict())
            return

        tau = self.config.tau
        for target_param, online_param in zip(
            self.target_net.parameters(), self.q_net.parameters()
        ):
            target_param.data.mul_(1.0 - tau).add_(online_param.data, alpha=tau)

    def train_step(self) -> dict[str, float] | None:
        """Run one gradient update when enough transitions have been collected."""
        if len(self.replay_buffer) < max(
            self.config.min_buffer_size, self.config.batch_size
        ):
            return None

        obs, actions, rewards, next_obs, dones, next_masks = self.replay_buffer.sample(
            self.config.batch_size, self.device
        )

        q_pred = self.q_net(obs).gather(1, actions.unsqueeze(1)).squeeze(1)
        targets = self.compute_masked_td_targets(rewards, next_obs, dones, next_masks)

        if self.config.loss_fn == "mse":
            loss = F.mse_loss(q_pred, targets)
        else:
            loss = F.smooth_l1_loss(q_pred, targets)

        self.optimizer.zero_grad()
        loss.backward()
        grad_norm = float(
            nn.utils.clip_grad_norm_(self.q_net.parameters(), self.config.max_grad_norm)
        )
        self.optimizer.step()

        self.train_steps += 1
        self._sync_target_network()

        return {
            "loss": float(loss.item()),
            "mean_q": float(q_pred.mean().item()),
            "mean_target": float(targets.mean().item()),
            "grad_norm": grad_norm,
            "epsilon": float(self.epsilon),
        }

    def state_dict(self) -> dict[str, Any]:
        """Return full serializable agent state for checkpointing."""
        return {
            "config": self.config.to_dict(),
            "q_net_state_dict": self.q_net.state_dict(),
            "target_net_state_dict": self.target_net.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "env_steps": self.env_steps,
            "train_steps": self.train_steps,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore weights, optimizer state, and step counters from a checkpoint dict."""
        self.q_net.load_state_dict(state["q_net_state_dict"])
        self.target_net.load_state_dict(state["target_net_state_dict"])
        if "optimizer_state_dict" in state:
            self.optimizer.load_state_dict(state["optimizer_state_dict"])
        self.env_steps = int(state.get("env_steps", 0))
        self.train_steps = int(state.get("train_steps", 0))

    def save(self, path: str | Path) -> Path:
        """Save agent weights and configuration to a `.pt` checkpoint file."""
        target_path = Path(path)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), target_path)
        return target_path

    @classmethod
    def load(
        cls,
        path: str | Path,
        device: str | torch.device = "auto",
    ) -> DQNAgent:
        """Load a saved DQNAgent checkpoint from disk."""
        resolved_device = _resolve_device(device)
        checkpoint = torch.load(Path(path), map_location=resolved_device, weights_only=False)
        config = DQNConfig.from_dict(checkpoint["config"])
        config.device = str(resolved_device)
        agent = cls(config=config)
        agent.load_state_dict(checkpoint)
        return agent

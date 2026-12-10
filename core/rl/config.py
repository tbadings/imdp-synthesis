import logging
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Sequence

logger = logging.getLogger(__name__)


@dataclass
class RLConfig:
    """Configuration settings for RL training and state space tube construction."""

    # Algorithm selection
    rl_algo: str = "ppo"  # "ppo" or "sac"

    # Reward function
    goal_reward: float = 10.0
    unsafe_penalty: float = -1.0
    out_of_bounds_penalty: float = -1.0
    distance_cost: float | Sequence[float] = 0.0
    per_step_cost: float = 0.0
    proximity_penalty: float = 0.0
    proximity_dims: Sequence[int] = ()
    # Distance (in state units) from the boundaries and obstacles within which the proximity penalty applies: it is
    # proximity_penalty * max(1 - d / proximity_range, 0)
    proximity_range: float = 1.0
    # Multi-agent benchmarks (whose model lists each agent's position dimensions in POSITION_DIMS): penalty for agents
    # flying close to each other, separation_penalty * max(1 - d / separation_range, 0) per step, with d the distance
    # between the positions of the two closest agents. 0 disables it.
    separation_penalty: float = 0.0
    separation_range: float = 1.0
    # Multi-agent benchmarks, training only: a step that ends with the two closest agents less than collision_distance
    # apart (Euclidean distance of their positions) counts as a collision. It gets collision_penalty and ends the
    # episode. The spec, the evaluation rollouts (and so the tube) and the abstraction are unaffected. 0 disables it.
    collision_distance: float = 0.0
    collision_penalty: float = -1.0

    # Rollouts
    max_steps: int = 128
    eval_steps: int | None = None
    eval_episodes: int = 25000
    # Evaluation rollouts start uniformly in the cell of x0, widened by this fraction of a cell on each side
    reset_margin: float = 0.1
    # Fraction of *training* episodes that start in that same region around x0 (the others start uniformly in the
    # state space)
    x0_start_fraction: float = 0.0

    # Common & PPO Hyperparameters
    total_timesteps: int = 200000
    learning_rate: float = 3e-4
    ent_coef: float = 0.02
    rl_batch_size: int = 128
    n_steps: int = 128
    n_envs: int = 32
    update_epochs: int = 10
    clip_eps: float = 0.2
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    gamma: float = 0.99
    gae_lambda: float = 0.95
    adam_eps: float = 1e-5
    pi_arch: Sequence[int] = (64, 64)
    vf_arch: Sequence[int] = (64, 64)

    # SAC Specific Hyperparameters
    buffer_size: int = 262144
    sac_batch_size: int = 512
    warmup_steps: int = 65536
    tau: float = 0.01

    # Tube around RL rollouts
    RL_actions_per_state: int = 3
    tube_method: str = "inflation"  # "inflation" or "smart"
    inflation_rate: Sequence[tuple[int, int]] | None = None
    smart_tube_rate: float = 0.75

    # Output and artifact paths
    output_dir: str | Path | None = None
    # Live learning curve: after every training chunk, rewrite rl_learning_curve.{png,csv} in output_dir (see
    # core/rl/learning_curve.py). It does not change the trained policy.
    plot_learning_curve: bool = False

    @property
    def rollout_steps(self) -> int:
        return self.eval_steps if self.eval_steps is not None else self.max_steps


RL_FIELDS = tuple(f.name for f in fields(RLConfig))


def resolve_rl_config(model, args) -> RLConfig:
    """Merge model.rl_config with CLI argument overrides."""
    base_cfg = getattr(model, "rl_config", None) or RLConfig()
    overrides = {name: getattr(args, name) for name in RL_FIELDS if getattr(args, name, None) is not None}

    raw_inf = overrides.get("inflation_rate")
    if raw_inf is not None and not (isinstance(raw_inf, (list, tuple)) and raw_inf and isinstance(raw_inf[0], tuple)):
        dim = model.n
        if len(raw_inf) == dim:
            overrides["inflation_rate"] = tuple((-abs(int(v)), abs(int(v))) for v in raw_inf)
        elif len(raw_inf) == 2 * dim:
            overrides["inflation_rate"] = tuple((int(raw_inf[2 * i]), int(raw_inf[2 * i + 1])) for i in range(dim))
        elif len(raw_inf) == 1:
            overrides["inflation_rate"] = tuple((-abs(int(raw_inf[0])), abs(int(raw_inf[0]))) for _ in range(dim))
        else:
            raise ValueError(f"Expected 1, {dim}, or {2 * dim} values for --inflation_rate, got {len(raw_inf)}")

    resolved = replace(base_cfg, **overrides)
    logger.info("Resolved RL config (algorithm: %s): %s", resolved.rl_algo, resolved)
    return resolved

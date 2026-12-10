from typing import NamedTuple
import jax
import jax.numpy as jnp
import numpy as np

from core.abstraction.partition import cell_range
from core.box import Box, as_boxes

from .config import RLConfig


class EnvState(NamedTuple):
    state: jnp.ndarray
    obs: jnp.ndarray
    steps: jnp.ndarray


# How an episode ends: the keys of the step info that flag it (at most one per step; the first three in the reward's
# order of priority)
EPISODE_OUTCOMES = ("goal", "unsafe", "out_of_bounds", "timeout")


def episode_outcome_counts(info) -> dict:
    """Number of the parallel environments whose episode ended in each way at this step, as episodes_<outcome>."""
    return {f"episodes_{outcome}": jnp.sum(info[outcome], dtype=jnp.int32) for outcome in EPISODE_OUTCOMES}


def _in_boxes_jnp(state: jnp.ndarray, boxes: jnp.ndarray) -> jnp.ndarray:
    """Check if state(s) [..., D] fall inside any box [N, 2, D]. Vectorized and branch-free."""
    if boxes.shape[0] == 0:
        return jnp.zeros(state.shape[:-1], dtype=bool)
    in_each = jnp.all((state[..., None, :] >= boxes[:, 0, :]) & (state[..., None, :] <= boxes[:, 1, :]), axis=-1)
    return jnp.any(in_each, axis=-1)


class BenchmarkEnv:
    """Gymnax-compatible vectorized environment wrapper for benchmark models."""

    def __init__(self, model, cfg: RLConfig):
        self.model = model
        self.cfg = cfg
        self.obs_dim = model.n
        self.action_dim = model.p

        # Domain bounds and grid setup
        self.obs_low = np.asarray(model.state_space.lower, dtype=np.float32)
        self.obs_high = np.asarray(model.state_space.upper, dtype=np.float32)
        self.u_min = np.asarray(model.input_space.lower, dtype=np.float32)
        self.u_max = np.asarray(model.input_space.upper, dtype=np.float32)

        self.number_per_dim = np.asarray(model.state_grid, dtype=np.int64)
        self.bin_widths = (self.obs_high - self.obs_low) / self.number_per_dim

        # Specifications, as arrays of shape [num_boxes, 2, n]
        self.goal = Box.stack(model.goal, self.obs_dim).astype(np.float32)
        self.critical = Box.stack(model.critical, self.obs_dim).astype(np.float32)

        # Distance normalization span
        goal_lo = self.goal[0, 0] if len(self.goal) else np.zeros(self.obs_dim, dtype=np.float32)
        goal_hi = self.goal[0, 1] if len(self.goal) else np.zeros(self.obs_dim, dtype=np.float32)
        span = np.maximum(self.obs_high - goal_hi, goal_lo - self.obs_low)
        self.distance_span = np.where(span > 0, span, 1.0).astype(np.float32)
        self.distance_weights = np.broadcast_to(np.asarray(cfg.distance_cost, dtype=np.float32), (self.obs_dim,))

        # Reset regions, one per box of the initial states x0 (shape [boxes, n]): the cells that overlap the box (for a
        # single initial state, its cell), widened by reset_margin of a cell on each side. For a single x0 on a grid
        # line, this lookup can pick the cell below the one the partition picks (on Dubins3D/4D it does, in the
        # angle); both cells contain x0.
        eps = cfg.reset_margin * self.bin_widths
        reset_low, reset_high = [], []
        for box in as_boxes(model.x0):
            first, last = cell_range((box.lower - self.obs_low) / self.bin_widths,
                                     (box.upper - self.obs_low) / self.bin_widths, box.upper > box.lower)
            cell_lb = self.obs_low + first * self.bin_widths
            cell_ub = self.obs_low + last * self.bin_widths + self.bin_widths
            reset_low.append(np.clip(cell_lb - eps, self.obs_low, self.obs_high))
            reset_high.append(np.clip(cell_ub + eps, self.obs_low, self.obs_high))
        self.reset_low, self.reset_high = np.array(reset_low), np.array(reset_high)

        # JAX arrays for JIT execution
        self.obs_low_jnp = jnp.asarray(self.obs_low)
        self.obs_high_jnp = jnp.asarray(self.obs_high)
        self.u_min_jnp = jnp.asarray(self.u_min)
        self.u_max_jnp = jnp.asarray(self.u_max)
        self.goal_jnp = jnp.asarray(self.goal)
        self.critical_jnp = jnp.asarray(self.critical)
        self.bin_widths_jnp = jnp.asarray(self.bin_widths)
        self.number_per_dim_jnp = jnp.asarray(self.number_per_dim, dtype=jnp.int32)
        self.goal_lo_jnp = jnp.asarray(goal_lo)
        self.goal_hi_jnp = jnp.asarray(goal_hi)
        self.distance_span_jnp = jnp.asarray(self.distance_span)
        self.distance_weights_jnp = jnp.asarray(self.distance_weights)

        self.reset_low_jnp = jnp.asarray(self.reset_low)
        self.reset_high_jnp = jnp.asarray(self.reset_high)

        prox_dims = cfg.proximity_dims or tuple(range(self.obs_dim))
        self.prox_dims_jnp = jnp.asarray(prox_dims, dtype=jnp.int32)
        self.obs_low_prox_jnp = self.obs_low_jnp[self.prox_dims_jnp]
        self.obs_high_prox_jnp = self.obs_high_jnp[self.prox_dims_jnp]
        if self.critical.shape[0] > 0:
            self.crit_low_prox_jnp = self.critical_jnp[:, 0, :][:, self.prox_dims_jnp]
            self.crit_high_prox_jnp = self.critical_jnp[:, 1, :][:, self.prox_dims_jnp]
        else:
            self.crit_low_prox_jnp = jnp.zeros((0, len(prox_dims)), dtype=jnp.float32)
            self.crit_high_prox_jnp = jnp.zeros((0, len(prox_dims)), dtype=jnp.float32)

        # Position dimensions of each agent ([agents, dims]), for the separation penalty and the collision check (None
        # when both are off)
        self.agent_position_dims_jnp = None
        if cfg.separation_penalty or cfg.collision_distance > 0:
            position_dims = getattr(model, "POSITION_DIMS", None)
            if position_dims is None or len(position_dims) < 2:
                raise ValueError("separation_penalty and collision_distance need a benchmark with several agents, "
                                 "whose position dimensions the model lists in POSITION_DIMS.")
            self.agent_position_dims_jnp = jnp.asarray(position_dims, dtype=jnp.int32)

    def normalize_obs(self, state: jnp.ndarray) -> jnp.ndarray:
        """Scale continuous state to [-1, 1]."""
        return 2.0 * (state - self.obs_low_jnp) / (self.obs_high_jnp - self.obs_low_jnp) - 1.0

    def scale_action(self, norm_action: jnp.ndarray) -> jnp.ndarray:
        """Scale normalized action [-1, 1] to [u_min, u_max]."""
        act_clipped = jnp.clip(norm_action, -1.0, 1.0)
        return self.u_min_jnp + 0.5 * (act_clipped + 1.0) * (self.u_max_jnp - self.u_min_jnp)

    def distance_to_goal(self, state: jnp.ndarray) -> jnp.ndarray:
        offset = state - jnp.clip(state, self.goal_lo_jnp, self.goal_hi_jnp)
        return jnp.linalg.norm(self.distance_weights_jnp * offset / self.distance_span_jnp, axis=-1)

    def min_distance_to_boundary(self, state: jnp.ndarray) -> jnp.ndarray:
        """Compute minimum Euclidean distance to boundaries and obstacles over proximity_dims."""
        s = state[..., self.prox_dims_jnp]
        d_b = jnp.min(jnp.minimum(s - self.obs_low_prox_jnp, self.obs_high_prox_jnp - s), axis=-1)
        d_b = jnp.maximum(d_b, 0.0)
        if self.critical.shape[0] == 0:
            return d_b
        s_exp = jnp.expand_dims(s, axis=-2)
        delta = jnp.maximum(0.0, jnp.maximum(self.crit_low_prox_jnp - s_exp, s_exp - self.crit_high_prox_jnp))
        crit_dist = jnp.min(jnp.linalg.norm(delta, axis=-1), axis=-1)
        return jnp.minimum(d_b, crit_dist)

    def min_agent_distance(self, state: jnp.ndarray) -> jnp.ndarray:
        """Distance between the positions of the two closest agents (needs agent_position_dims_jnp)."""
        positions = state[..., self.agent_position_dims_jnp]  # [..., agents, dims]
        distances = jnp.linalg.norm(positions[..., :, None, :] - positions[..., None, :, :], axis=-1)
        agents = self.agent_position_dims_jnp.shape[0]
        return jnp.min(jnp.where(jnp.eye(agents, dtype=bool), jnp.inf, distances), axis=(-2, -1))


    def reset_region(self, rng: jax.Array) -> tuple[jnp.ndarray, jnp.ndarray, jax.Array]:
        """
        Bounds (low, high) of the reset region of a box of x0 chosen uniformly at random, and the key to sample in it.
        With a single box, that box is taken and the key is returned unused.
        """
        if len(self.reset_low) == 1:
            return self.reset_low_jnp[0], self.reset_high_jnp[0], rng
        rng, rng_box = jax.random.split(rng)
        box = jax.random.randint(rng_box, (), 0, len(self.reset_low))
        return self.reset_low_jnp[box], self.reset_high_jnp[box], rng

    def sample_start(self, rng: jax.Array) -> jnp.ndarray:
        """
        Start state of a training episode: with probability cfg.x0_start_fraction uniform in the start region
        around x0 (as for the evaluation rollouts), otherwise uniform in the state space.
        """
        if self.cfg.x0_start_fraction <= 0:
            return jax.random.uniform(rng, (self.obs_dim,), minval=self.obs_low_jnp, maxval=self.obs_high_jnp)
        rng_choice, rng_state = jax.random.split(rng)
        from_x0 = jax.random.uniform(rng_choice) < self.cfg.x0_start_fraction
        reset_low, reset_high, rng_state = self.reset_region(rng_state)
        low = jnp.where(from_x0, reset_low, self.obs_low_jnp)
        high = jnp.where(from_x0, reset_high, self.obs_high_jnp)
        return jax.random.uniform(rng_state, (self.obs_dim,), minval=low, maxval=high)

    def reset(self, rng_batch: jax.Array) -> tuple[jnp.ndarray, EnvState]:
        """Vectorized reset over parallel environments."""
        def _single_reset(rng):
            state = self.sample_start(rng)
            norm_obs = self.normalize_obs(state)
            return norm_obs, EnvState(state=state, obs=norm_obs, steps=jnp.array(0, dtype=jnp.int32))

        return jax.vmap(_single_reset)(rng_batch)

    def step(self, rng_batch, env_state: EnvState, action: jnp.ndarray):
        """Vectorized step over parallel environments."""
        def _single_step(rng, s, norm_act):
            physical_act = self.scale_action(norm_act)
            rng_noise, rng_reset = jax.random.split(rng)
            noise = self.model.noise.sample_jax(rng_noise)
            next_state = self.model.step(s.state, physical_act, noise)
            steps = s.steps + 1

            in_goal = _in_boxes_jnp(next_state, self.goal_jnp)
            in_critical = _in_boxes_jnp(next_state, self.critical_jnp)
            out_of_bounds = jnp.any(next_state < self.obs_low_jnp) | jnp.any(next_state > self.obs_high_jnp)

            dist = self.distance_to_goal(next_state)
            min_dist = self.min_distance_to_boundary(next_state)
            proximity_penalty = self.cfg.proximity_penalty * jnp.maximum(1.0 - min_dist / self.cfg.proximity_range, 0.0)

            step_reward = -self.cfg.per_step_cost - dist - proximity_penalty
            if self.cfg.separation_penalty:  # (without it, the reward compiles exactly as before)
                closeness = jnp.maximum(1.0 - self.min_agent_distance(next_state) / self.cfg.separation_range, 0.0)
                step_reward = step_reward - self.cfg.separation_penalty * closeness
            if self.cfg.collision_distance > 0:
                # Training only: agents closer than collision_distance collide (evaluate() does not use step())
                collided = self.min_agent_distance(next_state) < self.cfg.collision_distance
                reward = jnp.select(
                    [in_goal, in_critical, collided, out_of_bounds],
                    [self.cfg.goal_reward, self.cfg.unsafe_penalty, self.cfg.collision_penalty,
                     self.cfg.out_of_bounds_penalty],
                    default=step_reward,
                )
                # A collision counts as unsafe in the episode outcomes (training statistics)
                in_critical = in_critical | collided
            else:
                reward = jnp.select(
                    [in_goal, in_critical, out_of_bounds],
                    [self.cfg.goal_reward, self.cfg.unsafe_penalty, self.cfg.out_of_bounds_penalty],
                    default=step_reward,
                )

            terminated = in_goal | in_critical | out_of_bounds
            truncated = steps >= self.cfg.max_steps
            done = terminated | truncated

            reset_state = self.sample_start(rng_reset)
            final_state = jnp.where(done, reset_state, next_state)
            final_steps = jnp.where(done, 0, steps)
            final_obs = self.normalize_obs(final_state)

            next_s = EnvState(state=final_state, obs=final_obs, steps=final_steps)
            info = {
                "terminated": terminated,
                "next_obs": self.normalize_obs(next_state),
                # How the episode ended, if it did (EPISODE_OUTCOMES)
                "goal": in_goal,
                "unsafe": in_critical & ~in_goal,
                "out_of_bounds": out_of_bounds & ~(in_goal | in_critical),
                "timeout": truncated & ~terminated,
            }
            return final_obs, next_s, reward, done, info

        return jax.vmap(_single_step)(rng_batch, env_state, action)

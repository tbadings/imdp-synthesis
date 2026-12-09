"""
Live learning curve of RL training, on with RLConfig.plot_learning_curve (--plot_learning_curve; off by default).

After every training chunk, LearningCurve.add records one point: the chunk's mean training metrics (reward per step,
losses, entropy, ...), how the training episodes that ended during the chunk ended, and how deterministic rollouts of
the current policy from x0 end. Those rollouts are the ones of BaseRL.evaluate (actions of the cell centres, snapped to
the discrete actions, from the same start region), only fewer, and they use the same random numbers at every point, so
the points differ by the policy alone. LearningCurve.save rewrites rl_learning_curve.png and rl_learning_curve.csv in
the output directory. BaseRL._run_training calls it right after it dispatches the next chunk, so that the drawing
overlaps with training.
"""
import csv
import itertools
import logging
import math
import os
from pathlib import Path
from time import time

import jax
import jax.numpy as jnp
import matplotlib as mpl
import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import LogFormatter

from core.abstraction.partition import input_grid_points

from .base import _visited_rollout_cells
from .env import EPISODE_OUTCOMES, _in_boxes_jnp

logger = logging.getLogger(__name__)

X0_ROLLOUTS = 1000  # Rollouts from x0 per point (at most cfg.eval_episodes)

# Text inks, recessive axes and grid, two categorical series, and a colour and label per episode outcome
INK, INK2, AXIS, GRID = "#191919", "#666666", "#c2c2c2", "#e7e7e7"
SERIES = ("#257de0", "#f47230")
OUTCOME_STYLE = {
    "goal": ("goal", "#0aac23"),
    "unsafe": ("unsafe", "#dc3c3d"),
    "out_of_bounds": ("out of bounds", "#f18a59"),
    "timeout": ("time-out", "#8c8c8c"),
}
# Panel titles of the algorithms' metrics; those in LOG_SCALE get a log y-axis
METRIC_TITLES = {
    "actor_loss": "Actor loss",
    "critic_loss": "Critic loss",
    "entropy": "Policy entropy",
    "approx_kl": "Approximate KL divergence",
    "q": "Mean Q-value",
    "alpha": "Entropy temperature α",
}
LOG_SCALE = {"critic_loss", "approx_kl", "alpha"}
NCOLS = 5
RC = {
    "font.size": 8, "axes.titlesize": 9.5, "axes.titlelocation": "left", "axes.titlecolor": INK,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "legend.fontsize": 7.5, "legend.frameon": False,
}


def _x0_rollouts(agent, episodes, seed):
    """
    Deterministic rollouts from x0 exactly as in BaseRL.evaluate, but compiled once, with the policy parameters as an
    argument. Returns a function of the parameters that gives, per rollout: the start state, the trace, whether the
    rollout had ended before each step, and how it ended (an index into EPISODE_OUTCOMES).
    """
    env = agent.env
    discrete_actions = jnp.asarray(np.array(list(itertools.product(*input_grid_points(env.model))), dtype=np.float32))
    action_span = env.u_max_jnp - env.u_min_jnp

    def single(params, rng):
        rng_init, rng_steps = jax.random.split(rng)
        reset_low, reset_high, rng_init = env.reset_region(rng_init)
        init_state = jax.random.uniform(rng_init, (env.obs_dim,), minval=reset_low, maxval=reset_high)

        def step(carry, key):
            state, done = carry
            cell = jnp.clip((state - env.obs_low_jnp) // env.bin_widths_jnp, 0, env.number_per_dim_jnp - 1)
            centre = env.obs_low_jnp + (cell + 0.5) * env.bin_widths_jnp
            action = env.scale_action(agent._policy_apply(params, env.normalize_obs(centre)))
            action = discrete_actions[jnp.argmin(jnp.sum(((action - discrete_actions) / action_span) ** 2, axis=-1))]
            next_state = env.model.step(state, action, env.model.noise.sample_jax(key))
            ended = (_in_boxes_jnp(next_state, env.goal_jnp) | _in_boxes_jnp(next_state, env.critical_jnp)
                     | jnp.any((next_state < env.obs_low_jnp) | (next_state > env.obs_high_jnp)))
            return (jnp.where(done, state, next_state), done | ended), (next_state, done)

        (final_state, _), (trace, was_done) = jax.lax.scan(
            step, (init_state, False), jax.random.split(rng_steps, agent.cfg.rollout_steps))
        # A rollout stays in the state it ended in; classify it in the reward's order of priority
        in_goal = _in_boxes_jnp(final_state, env.goal_jnp)
        unsafe = _in_boxes_jnp(final_state, env.critical_jnp)
        out_of_bounds = jnp.any((final_state < env.obs_low_jnp) | (final_state > env.obs_high_jnp))
        outcome = jnp.select([in_goal, unsafe, out_of_bounds], [0, 1, 2], default=3)
        return init_state, trace, was_done, outcome

    rngs = jax.random.split(jax.random.PRNGKey(seed), episodes)
    rollouts = jax.jit(jax.vmap(single, in_axes=(None, 0)))
    return lambda params: [np.asarray(x) for x in rollouts(params, rngs)]


def _replace_file(path, write):
    """Write a file through a temporary file, so that a viewer never reads it half-written."""
    tmp = path.with_name(f".{path.name}.tmp")
    write(tmp)
    os.replace(tmp, path)


class LearningCurve:
    """Learning curve of one training run, written to <output_dir>/rl_learning_curve.{png,csv}."""

    def __init__(self, agent, total_steps, policy_params, seed):
        if policy_params is None:
            raise ValueError("The learning curve needs policy_params to get the policy from the runner state.")
        cfg = agent.cfg
        self.env = agent.env
        self.policy_params = policy_params
        self.total_steps = total_steps
        self.n_rollouts = min(X0_ROLLOUTS, cfg.eval_episodes)
        self.rollouts = _x0_rollouts(agent, self.n_rollouts, seed)
        out_dir = Path(cfg.output_dir or "output")
        out_dir.mkdir(parents=True, exist_ok=True)
        self.png_path = out_dir / "rl_learning_curve.png"
        self.csv_path = out_dir / "rl_learning_curve.csv"
        self.title = f"{type(self.env.model).__name__}, {str(cfg.rl_algo).upper()}, seed {seed}"
        self.rows = []
        self.algo_metrics = []
        self.saved_rows = 0
        self.t_start = time()
        logger.info("Learning curve: %s (rewritten after every training chunk)", self.png_path)

    def add(self, steps, chunk_metrics, runner_state):
        """Record the point after `steps` environment steps, from a chunk's metrics and the runner state after it."""
        metrics = {k: np.asarray(v) for k, v in chunk_metrics.items()}
        if not self.algo_metrics:  # in the order of METRIC_TITLES (JAX returns the keys sorted)
            names = [k for k in metrics if k != "reward" and not k.startswith("episodes_")]
            self.algo_metrics = [k for k in METRIC_TITLES if k in names] + [k for k in names if k not in METRIC_TITLES]
        chunk_steps = steps - (self.rows[-1]["steps"] if self.rows else 0)
        row = {"steps": steps, "time": round(time() - self.t_start, 2)}

        # Training: means over the chunk's updates, and how the episodes that ended during the chunk ended
        row.update({k: float(np.mean(v)) for k, v in metrics.items() if not k.startswith("episodes_")})
        ended = {o: int(np.sum(metrics.get(f"episodes_{o}", 0))) for o in EPISODE_OUTCOMES}
        n_ended = sum(ended.values())
        row["train_episodes"] = n_ended
        row.update({f"train_{o}_pct": 100 * n / n_ended if n_ended else math.nan for o, n in ended.items()})
        row["train_episode_length"] = chunk_steps / n_ended if n_ended else math.nan

        # Deterministic rollouts of the current policy from x0
        init_states, traces, was_done, outcome = self.rollouts(self.policy_params(runner_state))
        counts = np.bincount(outcome, minlength=len(EPISODE_OUTCOMES))
        row.update({f"x0_{o}_pct": 100 * c / self.n_rollouts for o, c in zip(EPISODE_OUTCOMES, counts)})
        reached = outcome == 0
        steps_taken = np.sum(~was_done, axis=1)  # including the step that ended the rollout
        row["x0_steps_to_goal"] = float(np.median(steps_taken[reached])) if reached.any() else math.nan
        row["x0_cells_visited"] = len(_visited_rollout_cells(init_states, traces, was_done, self.env))
        self.rows.append(row)

    def save(self):
        """Rewrite the figure and the CSV, if there are new points."""
        if len(self.rows) == self.saved_rows:
            return
        self.saved_rows = len(self.rows)
        _replace_file(self.csv_path, self._write_csv)
        with mpl.rc_context(RC):
            fig = self._figure()
            _replace_file(self.png_path, lambda path: fig.savefig(path, format="png", dpi=100))

    def _write_csv(self, path):
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(self.rows[0]))
            writer.writeheader()
            writer.writerows(self.rows)

    def _panels(self):
        """Per panel: title, its series as (legend label or None, key), and whether its y-axis is a percentage/log."""
        last = self.rows[-1]
        to_goal = "-" if math.isnan(last["x0_steps_to_goal"]) else f"{last['x0_steps_to_goal']:.0f}"
        outcome_series = lambda prefix: [
            (f"{OUTCOME_STYLE[o][0]} {last[f'{prefix}_{o}_pct']:.1f}%", f"{prefix}_{o}_pct") for o in EPISODE_OUTCOMES]
        panels = [
            (f"Training reward per step: {last['reward']:.3g}", [(None, "reward")], None),
            (f"Training episodes ended ({last['train_episodes']:,} in the last chunk)", outcome_series("train"), "pct"),
            (f"{self.n_rollouts:,} rollouts from x0 ended", outcome_series("x0"), "pct"),
            (f"Cells visited by the rollouts from x0: {last['x0_cells_visited']:,}", [(None, "x0_cells_visited")], None),
            ("Episode length (steps)", [(f"training episodes, mean {last['train_episode_length']:.1f}",
                                         "train_episode_length"),
                                        (f"x0 rollouts to the goal, median {to_goal}", "x0_steps_to_goal")], None),
        ]
        panels += [(f"{METRIC_TITLES.get(k, k)}: {last[k]:.3g}", [(None, k)], "log" if k in LOG_SCALE else None)
                   for k in self.algo_metrics]
        return panels

    def _figure(self):
        panels = self._panels()
        nrows = math.ceil(len(panels) / NCOLS)
        fig = Figure(figsize=(3.4 * NCOLS, 3.0 * nrows + 0.6), layout="constrained")
        axes = list(fig.subplots(nrows, NCOLS, squeeze=False).flat)
        x = np.array([row["steps"] for row in self.rows]) / 1e6
        for ax, (title, series, scale) in zip(axes, panels):
            for i, (label, key) in enumerate(series):
                y = np.array([row[key] for row in self.rows], dtype=float)
                if scale == "log":
                    y[~(y > 0)] = np.nan
                outcome = key.removeprefix("train_").removeprefix("x0_").removesuffix("_pct")
                color = OUTCOME_STYLE[outcome][1] if scale == "pct" else SERIES[i]
                ax.plot(x, y, color=color, lw=1.5, label=label, solid_capstyle="round")
                ax.plot(x[-1:], y[-1:], "o", color=color, ms=3.5)  # the latest point (and the only one at first)
            if scale == "pct":
                ax.set_ylim(-4, 104)
            elif scale == "log" and np.any([row[key] > 0 for row in self.rows]):
                ax.set_yscale("log")
                # Plain numbers; minor ticks labelled only when the axis spans about a decade or less
                ax.yaxis.set_major_formatter(LogFormatter())
                ax.yaxis.set_minor_formatter(LogFormatter(labelOnlyBase=False, minor_thresholds=(1, 0.4)))
            if any(label for label, _ in series):
                ax.legend(loc="best")
            ax.set_title(title)
            ax.set_xlim(0, self.total_steps / 1e6)
        for ax in axes[len(panels):]:  # the panels left over in the last row
            ax.set_visible(False)

        last = self.rows[-1]
        fig.suptitle(f"{self.title}: {last['steps'] / 1e6:.2f}M of {self.total_steps / 1e6:.2f}M steps "
                     f"({last['time']:.0f} s)", x=0.005, ha="left", color=INK, fontsize=11, fontweight="bold")
        fig.supxlabel("Environment steps (millions). Training metrics are means over each chunk; the rollouts from x0 "
                      "follow the deterministic policy at the cell centres, snapped to the discrete actions, as for "
                      "the tube.", color=INK2, fontsize=8)
        return fig

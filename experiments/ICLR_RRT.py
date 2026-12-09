"""
Experiment: exploratory comparison to RRT-based tube construction (appendix of the paper).

Kinodynamic RRT (Main_SVMDP.py --rrt, core/rrt.py) replaces RL for finding the active states: the tube is every cell
within a radius beta (in cells, per dimension) of the planned path, with all discrete actions enabled. Runs Quadcopter2D
(called Quadcopter4D in the paper) and Dubins4D for several radii over 5 seeds, logged to experiments/RRT. The RRT tree
depends only on the seed, not on the radius.

`python experiments/ICLR_RRT.py` runs the experiment; `python experiments/ICLR_RRT.py --table [LOG_DIR]` only writes
the two tables of the paper (tab:rrt-drone4d and tab:rrt-dubins4d, to tables_RRT/rrt.tex) from the run summaries in
LOG_DIR (default experiments/RRT), and copies the RRT trees of seed 0 for fig:RRT to figures_RRT/. The RL rows of the
tables come from the runs of experiment Q1 (experiments/Q1).
"""

import ast
import shutil
import sys
from collections import defaultdict
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from statistics import mean, median

from experiment_runs import ROOT, load_benchmark, options, read_runs, run_queue
from ICLR_Q1 import LOG_DIR as Q1_LOG_DIR, probability

# The settings of the RRT (the --rrt_* options other than the tube radius), as in the paper
RRT_SETTINGS = {
    "rrt_iterations": 15000,
    "rrt_step_horizon": 1,
    "rrt_control_samples": 16,
    "rrt_parent_candidates": 16,
    "rrt_goal_bias": 0.1,
    "rrt_time_weight": 0.01,
    "rrt_clearance": [2],
}

# Per benchmark: its label in the paper, the LaTeX label of its table and the file name of its RRT figure (both as in
# the paper, which still uses the old name Drone4D in them), and the tube radii (the state inflation beta)
BENCHMARKS = {
    "Quadcopter2D": {
        "label": "Quadcopter4D", "table": "tab:rrt-drone4d", "figure": "Drone4D_RRT.pdf",
        "radii": [(4, 2, 4, 2), (5, 3, 5, 3), (6, 4, 6, 4), (7, 5, 7, 5), (8, 6, 8, 6)],
    },
    "Dubins4D": {
        "label": "Dubins4D", "table": "tab:rrt-dubins4d", "figure": "Dubins4D_RRT.pdf",
        "radii": [(5, 5, 5, 5), (6, 6, 6, 6), (7, 7, 7, 7), (8, 8, 8, 8), (9, 9, 9, 9), (10, 10, 10, 10)],
    },
}

# Maximum number of DP iterations of the synthesis (--dp_max_iterations; default 10000)
DP_MAX_ITERATIONS = 500

# Folder of the runs' output folders, relative to the repository root
OUTPUT_ROOT = "experiments/RRT"
# Arguments shared by all runs
COMMON_ARGS = ["--solver", "jax", "--output_root", OUTPUT_ROOT, "--rrt", "--dp_max_iterations", DP_MAX_ITERATIONS,
               *(arg for name, value in RRT_SETTINGS.items()
                 for arg in (f"--{name}", *(value if isinstance(value, list) else [value])))]

# To run particular benchmarks, simply change the selection below
RUN_BENCHMARKS = list(BENCHMARKS)
SEEDS = range(5)
# The seed whose RRT trees are the figures of the paper (fig:RRT)
FIGURE_SEED = 0


def run_args(model: str, radius: tuple, seed: int) -> list:
    return ["--model", model, *COMMON_ARGS, "--rrt_tube_radius", *radius, "--seed", seed]


# ---------------------------------------------------------------------------------------------
# Tables tab:rrt-drone4d and tab:rrt-dubins4d of the paper, and the figures of fig:RRT
# ---------------------------------------------------------------------------------------------

LOG_DIR = ROOT / OUTPUT_ROOT
TABLE = ROOT / "tables_RRT" / "rrt.tex"
FIGURES = ROOT / "figures_RRT"
DASH = r"\text{--}"
METHODS = {"ppo": "RL (PPO)", "sac": "RL (SAC)"}

HEADER = r"""\begin{table}[b!]

\setlength{\tabcolsep}{5.5pt}
\renewcommand{\arraystretch}{0.8}

    \centering
    \caption{Results for kinodynamic RRT and our RL-based approach on LABEL. Abstraction sizes are averages over NUM_SEEDS seeds; the reach-avoid probabilities are the minimum, median, and maximum over the seeds, rounded down.}
    \label{TABLE}
    \small
    \begin{tabular}{@{}llrrrrrrr@{}}
        \toprule
        \textbf{Method}
        & \textbf{State-inflation} ($\beta$)
        & \textbf{Trajectories}
        & \multicolumn{3}{c}{\textbf{Abstraction size}}
        & \multicolumn{3}{c}{\textbf{Reach-avoid prob.} $\satprob^\star_{s_0}$} \\
        \cmidrule(lr){4-6} \cmidrule(lr){7-9}
        & & & $|\S|$ & $|\A(s)|$ & $|\S| \cdot |\A(s)|$
        & Min & Median & Max \\
        \midrule"""

FOOTER = r"""        \bottomrule
    \end{tabular}
\end{table}
"""


def scientific(value, decimals: int) -> str:
    """E.g. $4.66 \\times 10^{4}$ (mantissa rounded half up to `decimals` decimals)."""
    exponent = len(str(int(value))) - 1 if value >= 1 else 0
    mantissa = Decimal(value).scaleb(-exponent).quantize(Decimal(1).scaleb(-decimals), rounding=ROUND_HALF_UP)
    if mantissa == 10:
        exponent, mantissa = exponent + 1, mantissa / 10
    return f"${mantissa} \\times 10^{{{exponent}}}$"


def beta(radius) -> str:
    return "$(" + ",".join(str(r) for r in radius) + ")$"


def thousands(value: int) -> str:
    return "$" + f"{value:,}".replace(",", r"\,") + "$" if value >= 10000 else str(value)


# Cells of a row without runs: the three abstraction sizes and the three bounds
NO_RUNS = [DASH] * 6


def _cells(runs: list[dict], decimals: int) -> list[str]:
    """
    Abstraction size and bound of a row: the means of the sizes over the runs (seeds; mantissas with `decimals`
    decimals), and the minimum, median, and maximum of the bounds, with three decimals rounded down (as in Table 1).
    """
    actions = {int(run["abstraction_actions"]) for run in runs}
    bounds = [float(run["optimal_value"]) for run in runs]
    return [scientific(mean(int(run["abstraction_states"]) for run in runs), decimals),
            str(actions.pop()) if len(actions) == 1 else f"{mean(int(r['abstraction_actions']) for r in runs):.1f}",
            scientific(mean(int(run["abstraction_state-actions"]) for run in runs), decimals),
            *(probability(f(bounds)) for f in (min, median, max))]


def _is_experiment_run(run: dict, defaults) -> bool:
    """Whether an RRT run has the settings of this experiment (RRT_SETTINGS, DP_MAX_ITERATIONS; everything else
    default). Runs from before --dp_max_iterations existed ran up to 10000 iterations, so they do not count."""
    return all(run[name] == str(value) for name, value in RRT_SETTINGS.items()) and run.get(
        "dp_max_iterations") == str(DP_MAX_ITERATIONS) and all(
        run[name] == str(getattr(defaults, name)) for name in ("satprob", "epsilon", "noise_distr", "damping",
                                                               "model_version"))


def _rl_rows(name: str, q1_runs: list[dict], warnings: list) -> list[str]:
    """The RL rows of a table: per algorithm, its Q1 runs over the seeds (with the benchmark's rl_config), see _cells."""
    from core.rl.config import resolve_rl_config  # experiment_runs made the repository importable
    defaults = options("--model", name)
    cfg = resolve_rl_config(load_benchmark("--model", name), defaults)
    runs = defaultdict(dict)  # runs[algo][seed] = run (the most recent)
    for run in q1_runs:
        rl_overrides = [k for k in ("inflation_rate", "eval_episodes", "RL_actions_per_state") if run.get(k)]
        if (run["model"] == name and run["dense"] == "False" and run.get("rrt", "False") == "False"
                and float(run["damping"]) == defaults.damping and not rl_overrides):
            runs[run["rl_algo"]][int(run["seed"])] = run
    radius = tuple(high for _, high in cfg.inflation_rate)
    if any(low != -high for low, high in cfg.inflation_rate):
        warnings.append(f"{name}: asymmetric inflation_rate {cfg.inflation_rate}; the table shows the upper bounds")
    rows = []
    for algo, method in METHODS.items():
        if sorted(runs[algo]) != list(SEEDS):
            warnings.append(f"{name} ({algo}): Q1 runs for seeds {sorted(runs[algo])}, expected {list(SEEDS)}")
            if runs[algo]:
                rows.append(f"        % {method}: over seeds {sorted(runs[algo])} only")
        cells = _cells(list(runs[algo].values()), 1) if runs[algo] else NO_RUNS
        rows.append(f"        {method} & {beta(radius)} & {thousands(cfg.eval_episodes)} & " + " & ".join(cells) + r" \\")
    return rows


def write_tables(log_dir: Path = LOG_DIR, out_path: Path = TABLE, q1_dir: Path = Q1_LOG_DIR) -> str:
    """
    Write the tables tab:rrt-drone4d and tab:rrt-dubins4d of the paper from the runs in `log_dir` (and the RL rows from
    the Q1 runs in `q1_dir`), formatted as in the paper, and return them; copy the RRT trees of seed FIGURE_SEED to
    FIGURES (Drone4D_RRT.pdf and Dubins4D_RRT.pdf, as in the paper).

    Per radius, an RRT row gives the means over the seeds of the abstraction size, and the minimum, median, and maximum
    over the seeds of the bound (rounded down). An RL row gives the same for the Q1 runs of that algorithm (so its bounds
    are those of Table 1). Runs are identified by the arguments in their summaries; if a
    configuration was run more than once, the most recent run is used. Missing runs are reported, and give dashes (or
    values over fewer seeds, marked by a comment in the table).
    """
    rrt = defaultdict(dict)  # rrt[model, radius][seed] = run
    other = []
    for run in read_runs(log_dir):
        name = run["model"]
        if name not in BENCHMARKS or run.get("rrt") != "True" or not _is_experiment_run(run, options("--model", name)):
            other.append(run["run"])
            continue
        rrt[name, tuple(ast.literal_eval(run["rrt_tube_radius"]))][int(run["seed"])] = run
    q1_runs = read_runs(q1_dir) if Path(q1_dir).is_dir() else []

    tables, warnings = [], [] if q1_runs else [f"No Q1 runs in {q1_dir} for the RL rows"]
    for name, benchmark in BENCHMARKS.items():
        lines = [HEADER.replace("LABEL", benchmark["label"]).replace("TABLE", benchmark["table"])
                 .replace("NUM_SEEDS", str(len(SEEDS))),
                 rf"        \multirow{{{len(benchmark['radii'])}}}{{*}}{{RRT}}"]
        for radius in benchmark["radii"]:
            runs = rrt[name, radius]
            if sorted(runs) != list(SEEDS):
                warnings.append(f"{name} (RRT, beta {radius}): runs for seeds {sorted(runs)}, expected {list(SEEDS)}")
                if runs:
                    lines.append(f"        % beta {radius}: over seeds {sorted(runs)} only")
            cells = _cells(list(runs.values()), 2) if runs else NO_RUNS
            lines.append(f"        & {beta(radius)} & 1 & " + " & ".join(cells) + r" \\")
        lines.append(r"        \midrule")
        lines += _rl_rows(name, q1_runs, warnings)
        tables.append("\n".join(lines) + "\n" + FOOTER)

        # The RRT tree of the figure seed (the same for every radius)
        figure = next((runs[FIGURE_SEED] for (model, _), runs in rrt.items() if model == name and FIGURE_SEED in runs),
                      None)
        if figure is None:
            warnings.append(f"{name}: no RRT run with seed {FIGURE_SEED} for the figure")
        else:
            FIGURES.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(Path(log_dir) / figure["run"] / "rrt_tree.pdf", FIGURES / benchmark['figure'])
            print(f"Wrote {FIGURES / benchmark['figure']} (from {figure['run']})")

    text = "\n".join(tables)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text)
    print(f"Wrote {out_path}")
    if other:
        print(f"Runs that are not part of the experiment (ignored): {', '.join(other)}")
    for warning in warnings:
        print(f"!! {warning}", file=sys.stderr)
    return text


if __name__ == "__main__":
    if "--table" in sys.argv[1:]:
        # Optionally followed by the log directory
        write_tables(*(Path(p) for p in sys.argv[sys.argv.index("--table") + 1:][:1]))
        sys.exit(0)

    run_queue([(f"{name} (RRT, beta {radius}, seed {seed})", run_args(name, radius, seed))
               for name in RUN_BENCHMARKS for radius in BENCHMARKS[name]["radii"] for seed in SEEDS])

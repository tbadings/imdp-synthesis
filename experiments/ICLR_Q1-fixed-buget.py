"""
Experiment Q1, fixed budget: the dense baseline of each benchmark under a fixed choice budget.

`python experiments/ICLR_Q1-fixed-buget.py` runs the experiment (logs in experiments/Q1-fixed-budget);
`python experiments/ICLR_Q1-fixed-buget.py --table [LOG_DIR]` only writes the fixed-budget table of the paper
(tab:fixed_budget_results, to tables_Q1/fixed_budget.tex) from the run summaries in LOG_DIR (default
experiments/Q1-fixed-budget). Its numbers are rounded as in Table 1 (ICLR_Q1.py).

The reach-avoid probability in the table is the upper bound that the dynamic program computes in the initial states
(optimal_value_upper in the run's summary), not the certified lower bound (optimal_value) that Table 1 reports. This
gives the dense baseline a slight advantage: it is at least the lower bound that its abstraction would certify if the
DP ran to the end, and only up to --epsilon above it when the DP converged.

The RL settings (PPO training, reward function, and the tube around the rollouts) live in
each benchmark's `rl_config` in `benchmarks/`; only what is not benchmark-specific is passed
here. Any RL option can still be overridden for all runs by adding e.g. "--total_timesteps",
"1000" to COMMON_ARGS below, which takes precedence over the benchmark's `rl_config`.
"""

import sys
from pathlib import Path

from experiment_runs import ROOT, load_benchmark, read_runs, run_queue
from ICLR_Q1 import DASH, LABELS, benchmark_names, benchmark_of, percentage, scientific

# Table 1 choice budgets ('choices'): the larger of the PPO and SAC averages of the number of state-action pairs of a
# benchmark in Table 1, rounded to two significant digits. Each benchmark is run twice under its budget; the second run
# also fixes the number of abstract actions ('actions', --fix_num_actions) to that of the learning-guided abstraction.
BENCHMARKS = {
    'MountainCar':           {'args': ["--model", "MountainCar"], 'choices': 110_000, 'actions': 3},
    'Pendulum':              {'args': ["--model", "Pendulum"], 'choices': 320_000, 'actions': 5},
    'Dubins3D':              {'args': ["--model", "Dubins3D"], 'choices': 2_600_000, 'actions': 9},
    'CartPole':              {'args': ["--model", "CartPole"], 'choices': 17_000_000, 'actions': 5},
    'CartPole_hard':         {'args': ["--model", "CartPole_hard"], 'choices': 330_000_000, 'actions': 21},
    'Dubins4D':              {'args': ["--model", "Dubins4D"], 'choices': 21_000_000, 'actions': 9},
    'Quadcopter2D':          {'args': ["--model", "Quadcopter2D"], 'choices': 850_000, 'actions': 9},
    'Quadcopter2D_damping':  {'args': ["--model", "Quadcopter2D", "--damping", 0.1], 'choices': 860_000, 'actions': 9},
    'Quadcopter2D_battery':  {'args': ["--model", "Quadcopter2D_battery", "--damping", 0.1], 'choices': 12_000_000,
                              'actions': 25},
    'Quadcopter3D':          {'args': ["--model", "Quadcopter3D"], 'choices': 86_000_000, 'actions': 27},
    'Quadcopter3D_battery':  {'args': ["--model", "Quadcopter3D_battery", "--damping", 0, "--compress_frs"],
                              'choices': 1_000_000_000, 'actions': 27},
    'Quadcopter2D_2agent':   {'args': ["--model", "Quadcopter2D_2agent", "--compress_frs"], 'choices': 2_700_000_000,
                              'actions': 81},
}

# Folder of the runs' output folders, relative to the repository root: separate from Q1's, as its dense runs have the
# same folder names as Q1's
OUTPUT_ROOT = "experiments/Q1-fixed-budget"
# Arguments shared by all runs
COMMON_ARGS = ["--solver", "jax", "--seed", 0, "--dense", "--output_root", OUTPUT_ROOT]


# ---------------------------------------------------------------------------------------------
# The fixed-budget table of the paper (tab:fixed_budget_results) from the runs in experiments/Q1-fixed-budget
# ---------------------------------------------------------------------------------------------

LOG_DIR = ROOT / OUTPUT_ROOT
TABLE = ROOT / "tables_Q1" / "fixed_budget.tex"

METHODS = ("Dense (default actions)", "Dense (num. RL actions)")

HEADER = r"""\begin{table*}[t!]
\setlength{\tabcolsep}{8pt}
\renewcommand{\arraystretch}{0.75}
\setlength{\aboverulesep}{0.35ex}
\setlength{\belowrulesep}{0.45ex}
\centering
\caption{State-action dimensions $(d,m)$, abstraction sizes, and reach-avoid probabilities for \emph{dense abstractions with a fixed budget} for the number of state-action pairs.
The budget is chosen to match the size of the learning-guided abstractions in \cref{tab:main_results} as closely as possible.
\emph{`Default actions'} uses the original action grid of the dense abstraction, whereas \emph{`num. RL actions'} uses the same number of actions per state (listed in the respective column) as our learning-guided abstractions in \cref{tab:main_results}.
To favor the dense abstractions, we report the upper bound on their reach-avoid probability computed by RPI, instead of the lower bound.}
\label{tab:fixed_budget_results}

\resizebox{\textwidth}{!}{%
\begin{tabular}{llll rrr r}
\toprule
\multirow{2}{*}{\textbf{Benchmark}} & \multirow{2}{*}{$d$} & \multirow{2}{*}{$m$} & \multirow{2}{*}{\textbf{Method}} & \multicolumn{3}{c}{\textbf{Abstraction size}} & \multicolumn{1}{c}{\textbf{Reach-avoid prob.}} \\
\cmidrule(lr){5-7} \cmidrule(lr){8-8}
& & & & $|\S|$ & $|\A(s)|$ & $|\S| \cdot |\A(s)|$ & $\satprob^\star_{s_0}$ % & Empirical satprob
\\
\midrule"""

FOOTER = r"""\bottomrule
\end{tabular}%
}
\end{table*}
"""


def write_table(log_dir: Path = LOG_DIR, out_path: Path = TABLE) -> str:
    """
    Write the fixed-budget table of the paper (tab:fixed_budget_results) from the runs in `log_dir`, formatted as in the
    paper, and return it.

    Per benchmark, the table has its two dense runs under its budget: with the benchmark's own actions (no
    --fix_num_actions), and with 'actions' actions per state. As in the paper, each row is preceded by a comment with
    its run and exact values, and the empirical reach-avoid probability is a commented-out column. The reach-avoid
    probability is the run's upper bound (see the module docstring); a run without one (from before it was logged)
    gives its lower bound, and a run whose DP did not converge is reported, as its upper bound may be loose. Runs are
    identified by
    the arguments in their summaries; if a configuration was run more than once, the most recent run is used. Missing
    runs are reported, and give dashes.
    """
    names = benchmark_names(BENCHMARKS)
    found, other, below = {}, [], []  # found[benchmark, number of actions (None: the benchmark's own)] = run
    for run in read_runs(log_dir):
        name = benchmark_of(run, names)
        if name is None or run["dense"] != "True" or run["fix_num_choices"] != str(BENCHMARKS[name]['choices']):
            other.append(run["run"])
            continue
        found[name, int(run["fix_num_actions"]) if run["fix_num_actions"] else None] = run
        if run.get("empirical_satprob") and float(run["empirical_satprob"]) < float(run["optimal_value"]):
            below.append(run["run"])

    lines, warnings = [HEADER], []
    for index, (name, benchmark) in enumerate(BENCHMARKS.items()):
        bench = load_benchmark(*benchmark['args'])
        if index > 0:
            lines.append(r"\midrule")
        lines.append(rf"\multirow{{2}}{{*}}{{{LABELS[name]}}} & \multirow{{2}}{{*}}{{{bench.n}}} & \multirow{{2}}{{*}}{{{bench.p}}}")
        for prefix, method, actions in zip((" & ", " & & & "), METHODS, (None, benchmark['actions'])):
            run = found.get((name, actions))
            if run is None:
                warnings.append(f"{name}: no dense run with budget {benchmark['choices']:,}"
                                + (f" and {actions} actions per state" if actions else ""))
                lines.append("% No run")
                lines.append(f"{prefix}{method} & {DASH} & {DASH} & {DASH} & {DASH} % & {DASH}")
            else:
                empirical = run.get("empirical_satprob") or None
                upper = run.get("optimal_value_upper") or None
                termination = run.get("dp_termination") or None
                lines.append(f"% Source: {run['run']}; exact states={run['abstraction_states']}, "
                             f"actions={run['abstraction_actions']}, state-actions={run['abstraction_state-actions']}, "
                             f"optimal={run['optimal_value']}, upper={upper}, dp_termination={termination}, "
                             f"empirical={empirical}")
                if upper is None:
                    warnings.append(f"{run['run']}: no upper bound in its summary (older code); the table gives its "
                                    f"lower bound")
                    lines.append("% Lower bound: the run has no upper bound")
                elif termination != "converged":
                    warnings.append(f"{run['run']}: the DP stopped with termination '{termination}', so its upper "
                                    f"bound ({float(upper):.6f}, lower bound {float(run['optimal_value']):.6f}) may be "
                                    f"loose")
                bound = float(upper if upper is not None else run['optimal_value'])
                lines.append(f"{prefix}{method} & {scientific(int(run['abstraction_states']))} & "
                             f"${run['abstraction_actions']}$ & {scientific(int(run['abstraction_state-actions']))} & "
                             f"{percentage(bound)} % & "
                             f"{DASH if empirical is None else percentage(float(empirical))}")
            lines.append(r" \\")
    table = "\n".join(lines) + "\n" + FOOTER

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(table)
    print(f"Wrote {out_path}")
    if other:
        print(f"Runs not in the table (other benchmark, budget, or not dense; ignored): {other}")
    for warning in warnings:
        print(f"!! {warning}", file=sys.stderr)
    if below:
        print(f"!! Empirical reach-avoid probability below the bound in {below}", file=sys.stderr)
    return table


if __name__ == "__main__":
    if "--table" in sys.argv[1:]:
        # Optionally followed by the log directory
        write_table(*(Path(p) for p in sys.argv[sys.argv.index("--table") + 1:][:1]))
        sys.exit(0)

    queue = []
    for name, benchmark in BENCHMARKS.items():
        args = [*benchmark['args'], *COMMON_ARGS, "--fix_num_choices", benchmark['choices']]
        label = f"{name} (dense, {benchmark['choices']:,} choices"
        queue.append((f"{label})", args))
        queue.append((f"{label}, {benchmark['actions']} actions)", [*args, "--fix_num_actions", benchmark['actions']]))

    run_queue(queue)

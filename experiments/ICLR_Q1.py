"""
Experiment Q1: the main results.

`python experiments/ICLR_Q1.py` runs the experiment (logs in experiments/Q1); `python experiments/ICLR_Q1.py --table
[LOG_DIR]` only writes Table 1 of the paper (tab:main_results, to tables_Q1/main_results.tex) from the run summaries in
LOG_DIR (default experiments/Q1).

The RL settings (PPO training, reward function, and the tube around the rollouts) live in
each benchmark's `rl_config` in `benchmarks/`; only what is not benchmark-specific is passed
here. Any RL option can still be overridden for all runs by adding e.g. "--total_timesteps",
"1000" to EXTRA_ARGS below, which takes precedence over the benchmark's `rl_config`.
"""

import math
import sys
from collections import defaultdict
from decimal import ROUND_FLOOR, ROUND_HALF_UP, Decimal
from pathlib import Path
from statistics import mean, median

from experiment_runs import ROOT, load_benchmark, options, read_runs, run_queue

# Every benchmark of the experiment: the model-specific arguments, and whether the dense (no RL) baseline is run
BENCHMARKS = {
    'MountainCar':              {'args': ["--model", "MountainCar"], 'dense': True},
    'Pendulum':                 {'args': ["--model", "Pendulum"], 'dense': True},
    'CartPole':                 {'args': ["--model", "CartPole"], 'dense': False},
    'CartPole_hard':            {'args': ["--model", "CartPole_hard"], 'dense': False},
    'Dubins3D':                 {'args': ["--model", "Dubins3D"], 'dense': True},
    'Dubins4D':                 {'args': ["--model", "Dubins4D"], 'dense': False},
    'Quadcopter2D':             {'args': ["--model", "Quadcopter2D"], 'dense': True},
    'Quadcopter2D_damping':     {'args': ["--model", "Quadcopter2D", "--damping", 0.1], 'dense': True},
    'Quadcopter3D':             {'args': ["--model", "Quadcopter3D"], 'dense': False},
    'Quadcopter2D_battery':     {'args': ["--model", "Quadcopter2D_battery", "--damping", 0.1], 'dense': True},
    'Quadcopter3D_battery':     {'args': ["--model", "Quadcopter3D_battery", "--damping", 0, "--compress_frs"], 'dense': False},
    'Crossroads':               {'args': ["--model", "Crossroads", "--compress_frs"], 'dense': False},
}

# Folder of the runs' output folders, relative to the repository root
OUTPUT_ROOT = "experiments/Q1"
# Arguments shared by all runs
COMMON_ARGS = ["--solver", "jax", "--output_root", OUTPUT_ROOT]

# To run particular benchmarks, simply change the selection below
# RUN_BENCHMARKS = ['Crossroads']
RUN_BENCHMARKS = list(BENCHMARKS)

RUN_DENSE = True           # Also run the dense baseline (once, seed 0) for benchmarks that have one
ALGOS = ['ppo', 'sac']             # Any of 'ppo', 'sac'
SEEDS = range(5)                 # E.g. range(5)
EXTRA_ARGS = []             # Appended to every run, e.g. ["--total_timesteps", 1000]


# ---------------------------------------------------------------------------------------------
# Table 1 of the paper (tab:main_results) from the runs in experiments/Q1
# ---------------------------------------------------------------------------------------------

LOG_DIR = ROOT / OUTPUT_ROOT
TABLE = ROOT / "tables_Q1" / "main_results.tex"

# The labels in the paper of the benchmarks in Table 1 (also used by the fixed-budget table); a benchmark without one
# is labelled by its name. The paper calls Quadcopter2D and Quadcopter3D by their state dimension: Quadcopter4D and
# Quadcopter6D (formerly Drone4D and Drone6D).
LABELS = {
    'MountainCar':          r"\textbf{MountainCar}",
    'Pendulum':             r"\textbf{Pendulum}",
    'Dubins3D':             r"\textbf{Dubins3D}",
    'CartPole':             r"\textbf{CartPole}",
    'CartPole_hard':        r"\shortstack[l]{\textbf{CartPole}\\(+obstacle)}",
    'Dubins4D':             r"\textbf{Dubins4D}",
    'Quadcopter2D':         r"\textbf{Quadcopter4D}",
    'Quadcopter2D_damping': r"\shortstack[l]{\textbf{Quadcopter4D}\\(+damping)}",
    'Quadcopter2D_battery': r"\shortstack[l]{\textbf{Quadcopter4D}\\(+batt.+damp.)}",
    'Crossroads':  r"\shortstack[l]{\textbf{Quadcopter4D}\\(2 agents)}",
    'Quadcopter3D':         r"\textbf{Quadcopter6D}",
    'Quadcopter3D_battery': r"\shortstack[l]{\textbf{Quadcopter6D}\\(+battery)}",
}
# The order of the benchmarks in Table 1, with the LaTeX comment before their rows (or None). Benchmarks of BENCHMARKS
# not listed here follow at the end of the table.
TABLE_ROWS = {
    'MountainCar': "% d = 2",
    'Pendulum': None,
    'Dubins3D': "% d = 3",
    'CartPole': "% d = 4",
    'CartPole_hard': None,
    'Dubins4D': None,
    'Quadcopter2D': "% Quadcopter4D and its variations",
    'Quadcopter2D_damping': None,
    'Quadcopter2D_battery': None,
    'Quadcopter3D': "% Quadcopter6D and its variations",
    'Quadcopter3D_battery': None,
    'Crossroads': "% d = 8",
}
METHODS = {"ppo": "Ours (PPO)", "sac": "Ours (SAC)"}
DASH = r"\text{--}"

HEADER = r"""\begin{table*}[t!]
\setlength{\tabcolsep}{6pt}
\renewcommand{\arraystretch}{0.75}
\setlength{\aboverulesep}{0.35ex} % default: 0.4ex
\setlength{\belowrulesep}{0.45ex} % default: 0.65ex
\centering
\caption{State-action dimensions $(d,m)$, abstraction sizes, runtimes (split into RL training, abstraction construction, and robust policy iteration; RPI), and reach-avoid probabilities. Sizes and runtimes are averages over NUM_SEEDS seeds; the reach-avoid probabilities are the minimum, median, and maximum over the seeds, rounded down.}
\label{tab:main_results}
\resizebox{\textwidth}{!}{%
\begin{tabular}{llll rrr rrrr rrr}
\toprule
\multirow{2}{*}{\textbf{Benchmark}} & \multirow{2}{*}{$d$} & \multirow{2}{*}{$m$} & \multirow{2}{*}{\textbf{Method}} & \multicolumn{3}{c}{\textbf{Abstraction size}} & \multicolumn{4}{c}{\textbf{Runtime} (seconds)} & \multicolumn{3}{c}{\textbf{Reach-avoid prob.} $\satprob^\star_{s_0}$} \\
\cmidrule(lr){5-7} \cmidrule(lr){8-11} \cmidrule(lr){12-14}
& & & & $|\S|$ & $|\A(s)|$ & $|\S| \cdot |\A(s)|$ & RL & Abstraction & RPI & Total & Min & Median & Max \\
\midrule"""

FOOTER = r"""\bottomrule
\end{tabular}%
}
\end{table*}
"""


def benchmark_names(benchmarks: dict) -> dict[tuple[str, float], str]:
    """The name of each benchmark in `benchmarks` (structured as BENCHMARKS) by its model and damping."""
    names = {}
    for name, benchmark in benchmarks.items():
        opts = options(*benchmark['args'])
        names[opts.model, opts.damping] = name
    return names


def benchmark_of(run: dict, names: dict) -> str | None:
    """The name of the benchmark of a run in `names` (see benchmark_names), or None if it is not one of them."""
    return names.get((run["model"], float(run["damping"])))


def one_decimal(value) -> Decimal:
    """Round half up, as in the paper (1.25e9 -> 1.3e9), unlike Python's round-half-to-even."""
    return Decimal(value).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)


def scientific(value) -> str:
    exponent = math.floor(math.log10(value))
    mantissa = one_decimal(Decimal(value).scaleb(-exponent))
    if mantissa == 10:
        exponent, mantissa = exponent + 1, Decimal("1.0")
    power = str(exponent) if exponent < 10 else f"{{{exponent}}}"
    return f"${mantissa} \\times 10^{power}$"


def seconds(value) -> str:
    return "$" + f"{one_decimal(value):,f}".replace(",", r"\,") + "$"


def percentage(value) -> str:
    return f"${one_decimal(Decimal(value) * 100)}\\%$"


def probability(value) -> str:
    """
    A probability with three decimals, rounded down (0.9996 -> $0.999$), so a lower bound is never shown higher than it
    is.
    """
    return f"${Decimal(value).quantize(Decimal('0.001'), rounding=ROUND_FLOOR)}$"


def _metrics(run: dict) -> dict:
    """The metrics of a run in Table 1 as numbers (RL time 0 for a dense run)."""
    return {"states": int(run["abstraction_states"]), "actions": int(run["abstraction_actions"]),
            "choices": int(run["abstraction_state-actions"]), "time_rl": float(run.get("time_RL") or 0),
            "time_abstraction": float(run["time_abstraction"]), "time_rpi": float(run["time_synthesis"]),
            "prob": float(run["optimal_value"])}


def _unconverged(run: dict) -> bool:
    """Whether the DP of a run stopped before it converged (e.g., at --dp_timeout). Runs from code that did not log the
    termination (no dp_termination in their summary) count as converged."""
    termination = run.get("dp_termination")
    return bool(termination) and termination != "converged"


def _single(cell: str) -> str:
    """A cell that spans the three probability columns (min, median, max), for a row of a single run."""
    return rf"\multicolumn{{3}}{{c}}{{{cell}}}"


def _dense_cells(run: dict) -> list[str]:
    """The cells of a dense row: its single reach-avoid probability goes in the median column, with dashes for the
    minimum and maximum."""
    r = _metrics(run)
    return [scientific(r["states"]), str(r["actions"]), scientific(r["choices"]), DASH, seconds(r["time_abstraction"]),
            seconds(r["time_rpi"]), seconds(r["time_abstraction"] + r["time_rpi"]), DASH, probability(r["prob"]), DASH]


def _oom_cells(bench=None) -> list[str]:
    """
    A row without runs, reported as out of memory (OOM). For a dense baseline, give its benchmark `bench`: the row then
    shows the size of the full abstraction. For our method, whose abstraction size depends on the run, it shows dashes.
    """
    if bench is None:
        sizes = [DASH] * 3
    else:
        cells, actions = math.prod(bench.state_grid), math.prod(bench.input_grid)
        sizes = [scientific(cells), str(actions), scientific(cells * actions)]
    return [*sizes, DASH, r"\texttt{OOM}", DASH, DASH, _single(DASH)]


def _ours_cells(runs: list[dict]) -> list[str]:
    rs = [_metrics(run) for run in runs]
    actions = [r["actions"] for r in rs]
    return [scientific(mean(r["states"] for r in rs)),
            str(actions[0]) if len(set(actions)) == 1 else f"{mean(actions):.1f}",
            scientific(mean(r["choices"] for r in rs)), seconds(mean(r["time_rl"] for r in rs)),
            seconds(mean(r["time_abstraction"] for r in rs)), seconds(mean(r["time_rpi"] for r in rs)),
            seconds(mean(r["time_rl"] + r["time_abstraction"] + r["time_rpi"] for r in rs)),
            *(probability(f([r["prob"] for r in rs])) for f in (min, median, max))]


def write_table(log_dir: Path = LOG_DIR, out_path: Path = TABLE) -> str:
    """
    Write Table 1 of the paper (tab:main_results) from the runs in `log_dir`, formatted as in the paper, and return it.

    The table has every benchmark of BENCHMARKS (in the order of TABLE_ROWS), each with a dense row and an "Ours" row
    per RL algorithm. The dense row is the benchmark's dense run; an "Ours" row gives the means over the seeds of that
    RL algorithm, except for the reach-avoid probability, of which it gives the minimum, median, and maximum over the
    seeds. Which runs exist is read from the log directory, not from the settings above: a row without runs (a run
    that failed, e.g. out of memory, or that was never run) is reported as OOM, with the size of the full abstraction
    for a dense row. The caption gives the largest number of seeds of a row; a row over fewer seeds is marked by a
    comment in the table. So is a row with a run whose DP did not converge (e.g., stopped by --dp_timeout), whose lower
    bound may be loose; such runs are also reported. Runs are identified by the arguments in their summaries; if a
    configuration was run more than once, the most recent run is used.
    """
    names = benchmark_names(BENCHMARKS)
    dense, ours = {}, defaultdict(dict)  # dense[benchmark] = run; ours[benchmark, algo][seed] = run
    other, below = set(), []
    for run in read_runs(log_dir):
        name = benchmark_of(run, names)
        if name is None:
            other.add(run["model"])
            continue
        if run["dense"] == "True":
            dense[name] = run
        else:
            ours[name, run["rl_algo"]][int(run["seed"])] = run
        if run.get("empirical_satprob") and float(run["empirical_satprob"]) < float(run["optimal_value"]):
            below.append(run["run"])

    # Benchmarks in the order of TABLE_ROWS, then those of BENCHMARKS that it does not list
    rows = {**{name: comment for name, comment in TABLE_ROWS.items() if name in BENCHMARKS},
            **{name: None for name in BENCHMARKS if name not in TABLE_ROWS}}
    num_seeds = max((len(runs) for runs in ours.values()), default=0)
    lines, oom, notes = [HEADER.replace("NUM_SEEDS", str(num_seeds))], [], []
    for index, (name, comment) in enumerate(rows.items()):
        bench = load_benchmark(*BENCHMARKS[name]['args'])
        if index > 0:
            lines.append(r"\midrule")
        if comment:
            lines.append(comment)
        label = LABELS.get(name, rf"\textbf{{{name}}}".replace("_", r"\_"))
        lines.append(rf"\multirow{{3}}{{*}}{{{label}}} & \multirow{{3}}{{*}}{{{bench.n}}} & \multirow{{3}}{{*}}{{{bench.p}}}")
        if name in dense:
            if _unconverged(dense[name]):
                termination = dense[name]["dp_termination"]
                notes.append(f"{name} (dense): the DP stopped with termination '{termination}' "
                             f"({dense[name]['run']}), so its lower bound may be loose")
                lines.append(f"% Dense: the DP did not converge (termination '{termination}')")
            cells = _dense_cells(dense[name])
        else:
            oom.append(f"{name} (dense)")
            cells = _oom_cells(bench)
        lines.append(" & Dense & " + " & ".join(cells) + r" \\")
        for algo, method in METHODS.items():
            runs = ours[name, algo]
            if not runs:
                oom.append(f"{name} ({algo})")
            elif len(runs) < num_seeds:
                notes.append(f"{name} ({algo}): over {len(runs)} of {num_seeds} seeds only (seeds {sorted(runs)})")
                lines.append(f"% {method}: over seeds {sorted(runs)} only")
            unconverged = {seed: run for seed, run in sorted(runs.items()) if _unconverged(run)}
            if unconverged:
                details = ", ".join(f"seed {seed}: '{run['dp_termination']}' ({run['run']})"
                                    for seed, run in unconverged.items())
                notes.append(f"{name} ({algo}): the DP did not converge in {len(unconverged)} of {len(runs)} seeds, "
                             f"so their lower bounds may be loose ({details})")
                lines.append(f"% {method}: the DP did not converge in seeds {list(unconverged)}")
            cells = _ours_cells(list(runs.values())) if runs else _oom_cells()
            lines.append(f" & & & {method} & " + " & ".join(cells) + r" \\")
    table = "\n".join(lines) + "\n" + FOOTER

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(table)
    print(f"Wrote {out_path}")
    if other:
        print(f"Runs of benchmarks not in BENCHMARKS (ignored): {', '.join(sorted(other))}")
    if oom:
        print(f"Rows without runs, reported as OOM: {', '.join(oom)}")
    for note in notes:
        print(f"!! {note}", file=sys.stderr)
    if below:
        print(f"!! Empirical reach-avoid probability below the bound in {below}", file=sys.stderr)
    return table


if __name__ == "__main__":
    if "--table" in sys.argv[1:]:
        # Optionally followed by the log directory
        write_table(*(Path(p) for p in sys.argv[sys.argv.index("--table") + 1:][:1]))
        sys.exit(0)

    queue = []
    for name in RUN_BENCHMARKS:
        benchmark = BENCHMARKS[name]
        if RUN_DENSE and benchmark['dense']:
            queue.append((f'{name} (dense)', [*benchmark['args'], *COMMON_ARGS, "--seed", 0, "--dense", *EXTRA_ARGS]))
        for algo in ALGOS:
            for seed in SEEDS:
                queue.append((f'{name} ({algo}, seed {seed})',
                              [*benchmark['args'], *COMMON_ARGS, "--seed", seed, "--algo", algo, *EXTRA_ARGS]))

    run_queue(queue)

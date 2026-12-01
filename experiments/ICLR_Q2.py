"""
Experiment Q2: PPO on Dubins3D and Quadcopter2D for every combination of the state inflation beta of the tube around the
rollouts (--inflation_rate) and the number of active actions per state kappa (--RL_actions_per_state).

`python experiments/ICLR_Q2.py` runs the experiment (logs in experiments/Q2); `python experiments/ICLR_Q2.py --table
[LOG_DIR]` only writes the table of the paper (tab:ablation_stacked, to tables_Q2/ablation.tex) from the run summaries
in LOG_DIR (default experiments/Q2).
"""

import ast
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from experiment_runs import ROOT, load_benchmark, read_runs, run_queue

# Per benchmark, in the order of the runs and of the table's panels: its label in the paper (which still calls
# Quadcopter2D Drone4D), and the state inflations beta (one per state dimension) of its runs
BENCHMARKS = {
    "Dubins3D":     {"label": "Dubins3D", "inflation_rates": [(1, 1, 1), (3, 3, 3), (5, 5, 5), (7, 7, 7)]},
    "Quadcopter2D": {"label": "Drone4D", "inflation_rates": [(1, 1, 1, 1), (2, 1, 2, 1), (4, 2, 4, 2), (6, 3, 6, 3)]},
}
# Numbers of active actions per state kappa of the runs of each benchmark
ACTIVE_ACTIONS = [1, 4, 9, 16, 25]

# Folder of the runs' output folders, relative to the repository root
OUTPUT_ROOT = "experiments/Q2"
# Arguments shared by all runs
COMMON_ARGS = ["--solver", "jax", "--seed", "0", "--algo", "ppo", "--no-mc_simulations", "--output_root", OUTPUT_ROOT]


# ---------------------------------------------------------------------------------------------
# The table of the paper (tab:ablation_stacked) from the runs in experiments/Q2
# ---------------------------------------------------------------------------------------------

LOG_DIR = ROOT / OUTPUT_ROOT
TABLE = ROOT / "tables_Q2" / "ablation.tex"

HIGHLIGHT = r"\cellcolor{hlcell}"

HEADER = r"""\begin{table}[t!]
\setlength{\tabcolsep}{8pt}
\renewcommand{\arraystretch}{0.85}
\setlength{\aboverulesep}{0.35ex}
\setlength{\belowrulesep}{0.45ex}
\centering
\caption{Reach-avoid probability $\satprob^\star_{s_0}$ across varying state-inflation parameters ($\beta$) and numbers of active actions per state ($\kappa = |\A(s)|$). Highlighted values denote the values used in \cref{tab:main_results}.}
\label{tab:ablation_stacked}"""


def _percentage(value: float) -> str:
    """Two decimals, rounded half up as in the other tables."""
    return f"${(Decimal(value) * 100).quantize(Decimal('0.01'), rounding=ROUND_HALF_UP)}\\%$"


def _highlight(text: str, highlighted: bool) -> str:
    return HIGHLIGHT + text if highlighted else text


def _defaults(model: str) -> tuple[tuple, int]:
    """The benchmark's own beta and kappa (its rl_config), which Table 1 uses: the highlighted ones."""
    rl_config = load_benchmark("--model", model).rl_config
    return tuple(high for _, high in rl_config.inflation_rate), rl_config.RL_actions_per_state


def _monotonicity_violations(cells: dict) -> list[str]:
    """Neighbouring cells where the probability drops for a larger beta or kappa, which the paper rules out
    (thm:sparse-monotonicity), up to the solver tolerance."""
    violations = []
    for model, benchmark in BENCHMARKS.items():
        grid = [[cells.get((model, beta, kappa)) for kappa in ACTIVE_ACTIONS] for beta in benchmark["inflation_rates"]]
        for i, row in enumerate(grid):
            for j, run in enumerate(row):
                larger = ([grid[i + 1][j]] if i + 1 < len(grid) else []) + ([row[j + 1]] if j + 1 < len(row) else [])
                violations += [f"{run['run']} > {other['run']}" for other in larger if run and other
                               and float(other["optimal_value"]) < float(run["optimal_value"]) - 1e-6]
    return violations


def write_table(log_dir: Path = LOG_DIR, out_path: Path = TABLE) -> str:
    """
    Write the table of the paper (tab:ablation_stacked) from the runs in `log_dir`, formatted as in the paper, and return
    it: per benchmark a panel with the bound of the PPO run (seed 0) for each beta (rows) and kappa (columns).

    Runs are identified by the arguments in their summaries; if a configuration was run more than once, the most recent
    run is used. Runs with early termination of robust policy iteration (--satprob below 1) are not used, as the paper
    states that it is off in this experiment. Missing runs are reported, and give dashes. A warning lists the cells where
    the bound decreases for a larger beta or kappa, which the monotonicity result of the paper rules out.
    """
    cells, other = {}, []  # cells[model, beta, kappa] = run
    for run in read_runs(log_dir):
        beta = tuple(ast.literal_eval(run["inflation_rate"])) if run["inflation_rate"] else None
        kappa = int(run["RL_actions_per_state"]) if run["RL_actions_per_state"] else None
        benchmark = BENCHMARKS.get(run["model"])
        if (benchmark is None or beta not in benchmark["inflation_rates"] or kappa not in ACTIVE_ACTIONS
                or run["dense"] == "True" or run["rl_algo"] != "ppo" or run["seed"] != "0" or float(run["satprob"]) < 1):
            other.append(run["run"])
            continue
        cells[run["model"], beta, kappa] = run

    # The row labels (beta) of all panels, padded to the same width in the source, as in the paper
    labels = {(model, beta): _highlight("$(" + ",".join(map(str, beta)) + ")$", beta == _defaults(model)[0])
              for model, benchmark in BENCHMARKS.items() for beta in benchmark["inflation_rates"]}
    label_width = max(map(len, labels.values()))

    lines, missing = [HEADER], []
    for index, (model, benchmark) in enumerate(BENCHMARKS.items()):
        bench = load_benchmark("--model", model)
        best_kappa = _defaults(model)[1]
        betas, columns = benchmark["inflation_rates"], len(ACTIVE_ACTIONS)
        if index > 0:
            lines += ["", r"\vspace{1.5ex}"]
        lines += [
            "",
            f"% ---------------- {benchmark['label']} ----------------",
            rf"\textbf{{{benchmark['label']}}} ($d={bench.n}, m={bench.p}$) \\[0.5ex]",
            rf"\begin{{tabular}}{{c {'r' * columns}}}",
            r"\toprule",
            rf"\multirow{{2}}{{*}}{{\textbf{{State-inflation ($\beta$}})}} & \multicolumn{{{columns}}}{{c}}"
            rf"{{\textbf{{Active actions per state}} ($\kappa = |\A(s)|$)}} \\",
            rf"\cmidrule(lr){{2-{columns + 1}}}",
            "& " + " & ".join(_highlight(f"${kappa}$", kappa == best_kappa) for kappa in ACTIVE_ACTIONS) + r" \\",
            r"\midrule",
        ]
        rows = []
        for beta in betas:
            row = []
            for kappa in ACTIVE_ACTIONS:
                run = cells.get((model, beta, kappa))
                if run is None:
                    missing.append(f"{model} beta={beta} kappa={kappa}")
                row.append(r"\text{--}" if run is None else _percentage(float(run["optimal_value"])))
            rows.append(row)
        # Align the columns in the source, as in the paper (the last column is not padded)
        widths = [max(len(row[col]) for row in rows) for col in range(columns - 1)] + [0]
        for beta, row in zip(betas, rows):
            values = " & ".join(text.ljust(width) for text, width in zip(row, widths))
            lines.append(f"{labels[model, beta].ljust(label_width)} & {values} \\\\")
        lines += [r"\bottomrule", r"\end{tabular}"]
    lines.append(r"\end{table}")
    table = "\n".join(lines) + "\n"

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(table)
    print(f"Wrote {out_path}")
    if other:
        print(f"Runs not in the table (ignored): {other}")
    if missing:
        print(f"!! No run for {len(missing)} cell(s): {', '.join(missing)}", file=sys.stderr)
    violations = _monotonicity_violations(cells)
    if violations:
        print(f"!! Reach-avoid probability decreases for a larger beta or kappa: {violations}", file=sys.stderr)
    return table


if __name__ == "__main__":
    if "--table" in sys.argv[1:]:
        # Optionally followed by the log directory
        write_table(*(Path(p) for p in sys.argv[sys.argv.index("--table") + 1:][:1]))
        sys.exit(0)

    run_queue([(f"{model} (inflation rate {' '.join(map(str, inf))}, {act} actions per state)",
                ["--model", model, *COMMON_ARGS, "--inflation_rate", *inf, "--RL_actions_per_state", act])
               for model, benchmark in BENCHMARKS.items()
               for inf in benchmark["inflation_rates"] for act in ACTIVE_ACTIONS])

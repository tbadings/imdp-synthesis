"""
Experiment Q3: comparison with the neural certificates of Badings et al. (CAV 2025) on four of their benchmarks.

`python ICLR_Q3.py` runs PPO with 5 seeds on each benchmark until the bound in the initial states reaches 0.99, the
threshold the certificates are trained for (logs in experiment_logs_Q3). `python ICLR_Q3.py --table [LOG_DIR]` only
writes the LaTeX table (to tables_Q3/neural_certificates.tex) from the run summaries in LOG_DIR (default
experiment_logs_Q3), and prints it as text.

The table gives, per benchmark, the total runtime (RL training, abstraction, and synthesis; mean and sample standard
deviation over the seeds) and the minimum, median, and maximum over the seeds of the bound in the initial states. The
bounds are rounded down to three decimals, so that the table never states a higher bound than was computed. The
runtimes and bounds of the certificates are the ones Badings et al. report.
"""

import csv
import math
import subprocess
import sys
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from statistics import mean, median, stdev

ROOT = Path(__file__).resolve().parent

# The benchmarks (benchmarks/lograsm/), their names in the table, and the certificates' results reported by
# Badings et al. for the threshold 0.99: runtime (mean, standard deviation) in seconds, and bound
BENCHMARKS = {
    "CollisionAvoidance": {"label": r"\textbf{CollisionAvoidance}", "certificates": ("94(5)", "0.990")},
    "TripleIntegrator":   {"label": r"\textbf{TripleIntegrator}",   "certificates": ("630(114)", "0.990")},
    "PlanarRobot":        {"label": r"\textbf{PlanarRobot}",        "certificates": ("341(58)", "0.990")},
    "Drone4D_logRASM":    {"label": r"\textbf{Drone4D}\textsuperscript{a}", "certificates": ("765(276)", "0.990")},
}
ALGOS = ["ppo"]
SEEDS = range(5)
# Synthesis stops once the bound in the initial states reaches the certificates' threshold
SYNTHESIS_ARGS = ["--solver", "jax", "--satprob", "0.99"]
LOG_DIR = ROOT / "experiment_logs_Q3"
TABLE = ROOT / "tables_Q3" / "neural_certificates.tex"


def run_fixed_SVMDP(args: list[str]) -> None:
    result = subprocess.run([sys.executable, str(ROOT / "Main_SVMDP.py"), *args], cwd=ROOT)
    if result.returncode != 0:
        # Negative code = killed by a signal (-9 is typical for an OS out-of-memory kill)
        print(f"!! Run failed (exit code {result.returncode}): {' '.join(args)}", file=sys.stderr)


def run_experiment(log_dir: Path = LOG_DIR) -> None:
    for model in BENCHMARKS:
        for algo in ALGOS:
            for seed in SEEDS:
                run_fixed_SVMDP(["--model", model, "--algo", algo, "--seed", str(seed), "--output_root", str(log_dir),
                                 *SYNTHESIS_ARGS])


@lru_cache
def _dimensions(model: str) -> tuple[int, int]:
    """Number of state and input dimensions of the benchmark."""
    import benchmarks
    from core.options import parse_arguments
    bench = benchmarks.create_model(parse_arguments(["--model", model]))
    return bench.n, bench.p


def load_Q3_results(log_dir: Path = LOG_DIR) -> dict:
    """
    Collect the run summaries in `log_dir`: results[model][algo][seed] = {"runtime", "bound"}. Runs without a
    summary.csv are skipped; if a configuration was run more than once, the most recent run is used.
    """
    results = defaultdict(lambda: defaultdict(dict))
    # Folder names start with a timestamp, so sorting them puts the runs in chronological order
    for run_dir in sorted(p for p in Path(log_dir).iterdir() if p.is_dir()):
        summary_file = run_dir / "summary.csv"
        if not summary_file.exists():
            print(f"Skipping {run_dir.name} (no summary.csv)", file=sys.stderr)
            continue
        with open(summary_file, newline="") as f:
            s = {row[0]: row[1] for row in csv.reader(f) if len(row) >= 2}
        if s["model"] not in BENCHMARKS or s["dense"] == "True":
            continue
        results[s["model"]][s["rl_algo"]][int(s["seed"])] = {
            "runtime": sum(float(s[k]) for k in ("time_RL", "time_abstraction", "time_synthesis") if s.get(k)),
            "bound": float(s["optimal_value"]),
        }
    return results


def _floor(value: float, decimals: int = 3) -> str:
    """The value rounded down to the given number of decimals."""
    return f"{math.floor(value * 10 ** decimals + 1e-9) / 10 ** decimals:.{decimals}f}"


def _runtime(values: list[float]) -> str:
    """Mean and sample standard deviation in siunitx notation, with one decimal: e.g. 21.9(11) for 21.9 +- 1.1."""
    sd = stdev(values) if len(values) > 1 else 0.0
    return f"{mean(values):.1f}({round(sd * 10)})"


def write_table(log_dir: Path = LOG_DIR, out_path: Path = TABLE, algo: str = "ppo") -> str:
    """Write the LaTeX table of experiment Q3 and return it; also print the results as text."""
    results = load_Q3_results(log_dir)
    rows, text = [], []
    for model, spec in BENCHMARKS.items():
        runs = results.get(model, {}).get(algo, {})
        if not runs:
            print(f"No {algo} runs of {model} in {log_dir}", file=sys.stderr)
            continue
        seeds = sorted(runs)
        if seeds != list(SEEDS):
            print(f"{model}: runs for seeds {seeds}, expected {list(SEEDS)}", file=sys.stderr)
        runtimes = [runs[s]["runtime"] for s in seeds]
        bounds = [runs[s]["bound"] for s in seeds]
        n, p = _dimensions(model)
        bound_cells = " & ".join(f"${_floor(b)}$" for b in (min(bounds), median(bounds), max(bounds)))
        runtime_cert, bound_cert = spec["certificates"]
        rows.append(f"{spec['label']} & {n} & {p} & {_runtime(runtimes)} & {bound_cells} & {runtime_cert} & ${bound_cert}$ \\\\")
        text.append(f"{model:18s} seeds {seeds}  runtime {mean(runtimes):6.1f} s (sd {stdev(runtimes) if len(runtimes) > 1 else 0:.1f})"
                    f"  bound min/median/max {min(bounds):.6f} / {median(bounds):.6f} / {max(bounds):.6f}"
                    f"  (all >= 0.99: {all(b >= 0.99 for b in bounds)})")

    table = "\n".join([
        f"% Generated by ICLR_Q3.py from {Path(log_dir).name}: {algo.upper()} over seeds {list(SEEDS)}. Runtime: mean (sample",
        "% standard deviation) of RL training, abstraction, and synthesis. Bounds: rounded down to three decimals.",
        r"\begin{tabular}{",
        r"    lll",
        r"    S[table-format=2.1(2), separate-uncertainty=true, table-number-alignment=right]",
        r"    rrr",
        r"    S[table-format=3.0(3), separate-uncertainty=true, table-number-alignment=right]",
        r"    r",
        r"}",
        r"\toprule",
        r"\multirow{2}{*}{\textbf{Benchmark}}",
        r"& \multirow{2}{*}{$d$}",
        r"& \multirow{2}{*}{$m$}",
        rf"& \multicolumn{{4}}{{c}}{{\textbf{{Ours ({algo.upper()})}}}}",
        r"& \multicolumn{2}{c}{\textbf{Certificates}~\citep{DBLP:conf/cav/BadingsKJJ25}} \\",
        r"\cmidrule(lr){4-7} \cmidrule(lr){8-9}",
        r"& & &",
        r"{\text{Runtime + st.dev. (s)}}",
        r"& \multicolumn{3}{c}{Bound $\satprob^\star_{s_0}$ (min / median / max)}",
        r"& {\text{Runtime + st.dev. (s)}}",
        r"& Bound $\satprob^\star_{s_0}$ \\",
        r"\midrule",
        *rows,
        r"\bottomrule",
        r"\end{tabular}",
        "",
    ])
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(table)
    print("\n".join(text))
    print(f"Wrote {out_path}")
    return table


if __name__ == "__main__":
    if "--table" in sys.argv[1:]:
        # Optionally followed by the log directory
        write_table(*(Path(p) for p in sys.argv[sys.argv.index("--table") + 1:][:1]))
        sys.exit(0)
    run_experiment()

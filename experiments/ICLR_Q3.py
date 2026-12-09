"""
Experiment Q3: comparison with the neural certificates of Badings et al. (CAV 2025) on four of their benchmarks.

`python experiments/ICLR_Q3.py` runs PPO with 5 seeds on each benchmark until the bound in the initial states reaches
0.99, the threshold the certificates are trained for (logs in experiments/Q3).
`python experiments/ICLR_Q3.py --table [LOG_DIR]` only
writes the LaTeX table (to tables_Q3/neural_certificates.tex) from the run summaries in LOG_DIR (default
experiments/Q3), and prints it as text.

The table gives, per benchmark, the total runtime (RL training, abstraction, and synthesis; mean and sample standard
deviation over the seeds) and the lowest bound in the initial states over the seeds. The bound is rounded down to
three decimals, so that the table never states a higher bound than was computed. The runtimes and thresholds of the
certificates are the ones Badings et al. report.
"""

import csv
import sys
from collections import defaultdict
from decimal import ROUND_FLOOR, Decimal
from functools import lru_cache
from pathlib import Path
from statistics import mean, stdev

from experiment_runs import run_queue

ROOT = Path(__file__).resolve().parents[1]
# The table reads the benchmarks' dimensions from `benchmarks` (in the repository root)
sys.path.insert(0, str(ROOT))

# The benchmarks (benchmarks/lograsm/), their names in the table, and the certificates' results reported by
# Badings et al. for the threshold 0.99: runtime (mean, standard deviation) in seconds, and certified threshold
BENCHMARKS = {
    "CollisionAvoidance": {"label": r"\textbf{CollisionAvoidance}", "certificates": ("94(5)", "0.990")},
    "TripleIntegrator":   {"label": r"\textbf{TripleIntegrator}",   "certificates": ("630(114)", "0.990")},
    "PlanarRobot":        {"label": r"\textbf{PlanarRobot}",        "certificates": ("341(58)", "0.990")},
    "Drone4D_logRASM":    {"label": r"\textbf{Quadcopter4D}\textsuperscript{a}", "certificates": ("765(276)", "0.990")},
}
ALGOS = ["ppo"]
SEEDS = range(5)
# Synthesis stops once the bound in the initial states reaches the certificates' threshold
SYNTHESIS_ARGS = ["--solver", "jax", "--satprob", "0.99"]
LOG_DIR = ROOT / "experiments" / "Q3"
TABLE = ROOT / "tables_Q3" / "neural_certificates.tex"


def run_experiment(log_dir: Path = LOG_DIR) -> None:
    run_queue([(f"{model} ({algo}, seed {seed})",
                ["--model", model, "--algo", algo, "--seed", seed, "--output_root", log_dir, *SYNTHESIS_ARGS])
               for model in BENCHMARKS for algo in ALGOS for seed in SEEDS])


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


def _floor(value: float) -> str:
    """
    A probability with three decimals, rounded down (0.9996 -> 0.999), so a lower bound is never shown higher than it
    is; as in Table 1 (ICLR_Q1.py).
    """
    return str(Decimal(value).quantize(Decimal("0.001"), rounding=ROUND_FLOOR))


def _runtime(values: list[float]) -> str:
    """Mean and sample standard deviation in siunitx notation, with one decimal: e.g. 21.9(11) for 21.9 +- 1.1."""
    sd = stdev(values) if len(values) > 1 else 0.0
    return f"{mean(values):.1f}({round(sd * 10)})"


def write_table(log_dir: Path = LOG_DIR, out_path: Path = TABLE, algo: str = "ppo") -> str:
    """Write the LaTeX table of experiment Q3 and return it; also print the results as text."""
    results = load_Q3_results(log_dir)
    cells, text = [], []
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
        runtime_cert, threshold_cert = spec["certificates"]
        cells.append([spec["label"], str(n), str(p), _runtime(runtimes), f"${_floor(min(bounds))}$",
                      runtime_cert, f"${threshold_cert}$"])
        text.append(f"{model:18s} seeds {seeds}  runtime {mean(runtimes):6.1f} s (sd {stdev(runtimes) if len(runtimes) > 1 else 0:.1f})"
                    f"  lowest bound {min(bounds):.6f}  (per seed: {', '.join(f'{b:.4f}' for b in bounds)})")

    # Pad the columns so that the rows line up in the source
    widths = [max((len(row[i]) for row in cells), default=0) for i in range(7)]
    rows = [f"{row[0]:<{widths[0]}} & {row[1]} & {row[2]} & {row[3]:>{widths[3]}} & {row[4]} & "
            f"{row[5]:<{widths[5]}} & {row[6]} \\\\" for row in cells]

    table = "\n".join([
        f"% Generated by ICLR_Q3.py from {Path(log_dir).name}: {algo.upper()} over seeds {list(SEEDS)}. Runtime: mean (sample",
        "% standard deviation) of RL training, abstraction, and synthesis. Bound: lowest over the seeds, rounded down to",
        "% three decimals.",
        r"\begin{table}[t]",
        "",
        r"\setlength{\tabcolsep}{7.2pt}",
        r"\renewcommand{\arraystretch}{0.9}",
        "",
        r"\centering",
        r"\caption{Total runtimes and reach-avoid probabilities of our approach vs. neural certificate synthesis.}",
        r"\label{tab:neural_certificates}",
        "",
        r"\resizebox{\textwidth}{!}{%",
        "",
        r"\begin{threeparttable}",
        r"\begin{tabular}{",
        r"    lll",
        r"    S[table-format=2.1(1), separate-uncertainty=true, table-number-alignment=right]",
        r"    r",
        r"    S[table-format=3.0(3), separate-uncertainty=true, table-number-alignment=right]",
        r"    r",
        r"}",
        r"\toprule",
        r"\multirow{2}{*}{\textbf{Benchmark}}",
        r"& \multirow{2}{*}{$d$}",
        r"& \multirow{2}{*}{$m$}",
        rf"& \multicolumn{{2}}{{c}}{{\textbf{{Ours ({algo.upper()})}}}}",
        r"& \multicolumn{2}{c}{\textbf{Certificates}~\citep{DBLP:conf/cav/BadingsKJJ25}} \\",
        r"\cmidrule(lr){4-5} \cmidrule(lr){6-7}",
        r"& & &",
        r"{\text{Runtime $\pm$ st.dev. (s)}}",
        r"& Bound $\min_{s_0 \in \widehat\AbsF(\X_0)} \satprob^\star_{s_0}$",
        r"& {\text{Runtime $\pm$ st.dev. (s)}}",
        r"& Certified threshold $\rho$ \\",
        r"\midrule",
        *rows,
        r"\bottomrule",
        r"\end{tabular}",
        r"\begin{tablenotes}[flushleft]",
        r"\item[a] The Quadcopter4D benchmark from~\cite{DBLP:conf/cav/BadingsKJJ25} has a substantially simpler layout than the version in \cref{tab:main_results}.",
        r"\end{tablenotes}",
        r"\end{threeparttable}%",
        r"}",
        r"\end{table}",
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

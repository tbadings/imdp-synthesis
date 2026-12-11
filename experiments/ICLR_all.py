"""
Run all ICLR experiments: each ICLR_*.py launcher in turn, each followed by the table of the paper it gives (or, for
Q4, its figures; for RRT, its tables and figures).

`python experiments/ICLR_all.py` runs every experiment; `python experiments/ICLR_all.py Q3 Q4` runs only the named
ones (in the order of EXPERIMENTS below, whatever the order given); `python experiments/ICLR_all.py --list` prints the
commands without running them.

Each launcher runs in its own process, so a launcher that fails does not stop the ones after it. A launcher also
carries on past a failed run, and exits with code 1 at the end if any of its runs failed, after listing them (see
experiment_runs.py). At the end, the runtime of every step is printed and the failed steps are marked; the exit code
is then 1. What each launcher runs (benchmarks, algorithms, seeds) is set in the launcher itself, e.g. RUN_BENCHMARKS
in ICLR_Q1.py.

Run with, for example:
PYTHONUNBUFFERED=1 python experiments/ICLR_all.py 2>&1 | tee ICLR_all.log
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

# Per experiment, the commands it runs in order: a launcher in this folder and its arguments
# (for Q1 to Q3, the runs and then the table of the paper from their logs; for Q4, the runs and then the figures; for
# RRT, the runs and then its tables, whose RL rows come from the Q1 runs, and figures)
EXPERIMENTS = {
    "Q4":              [["ICLR_Q4.py"], ["ICLR_Q4.py", "--plot"]],
    "figures":         [["ICLR_figures.py"]],
    "Q2":              [["ICLR_Q2.py"], ["ICLR_Q2.py", "--table"]],
    "Q3":              [["ICLR_Q3.py"], ["ICLR_Q3.py", "--table"]],
    #
    "Q1":              [["ICLR_Q1.py"], ["ICLR_Q1.py", "--table"]],
    "RRT":             [["ICLR_RRT.py"], ["ICLR_RRT.py", "--table"]],
    "Q1-fixed-budget": [["ICLR_Q1-fixed-buget.py"], ["ICLR_Q1-fixed-buget.py", "--table"]],
}


def _duration(seconds: float) -> str:
    hours, rest = divmod(round(seconds), 3600)
    return f"{hours}:{rest // 60:02d}:{rest % 60:02d}"


def run_step(cmd: list[str]) -> int:
    """Run a launcher in this folder with the Python interpreter of this script; return its exit code."""
    return subprocess.run([sys.executable, str(HERE / cmd[0]), *cmd[1:]], cwd=ROOT).returncode


def print_summary(results: list[tuple[str, int, float]], total: float, num_steps: int) -> None:
    failed = sum(code != 0 for _, code, _ in results)
    print("\n##### ICLR_all summary #####")
    for label, code, seconds in results:
        status = "ok" if code == 0 else f"FAILED (exit code {code})"
        print(f"  {_duration(seconds):>9}  {label}  {status}")
    not_run = num_steps - len(results)
    print(f"Total {_duration(total)}: {len(results) - failed} of {num_steps} steps succeeded, {failed} failed"
          + (f", {not_run} not run" if not_run else ""), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run all ICLR experiments, or the ones named.")
    parser.add_argument("experiments", nargs="*", metavar="EXPERIMENT",
                        help=f"experiments to run (default: all); any of {', '.join(EXPERIMENTS)}")
    parser.add_argument("--list", action="store_true", help="print the commands without running them")
    args = parser.parse_args()

    by_name = {name.lower(): name for name in EXPERIMENTS}
    unknown = [e for e in args.experiments if e.lower() not in by_name]
    if unknown:
        parser.error(f"unknown experiment(s) {', '.join(unknown)}; choose from {', '.join(EXPERIMENTS)}")
    selected = {by_name[e.lower()] for e in args.experiments} or set(EXPERIMENTS)
    steps = [(f"{name}: {' '.join(cmd)}", cmd) for name in EXPERIMENTS if name in selected
             for cmd in EXPERIMENTS[name]]

    if args.list:
        for label, _ in steps:
            print(label)
        sys.exit(0)

    results = []
    start = time.perf_counter()
    try:
        for i, (label, cmd) in enumerate(steps, 1):
            print(f"\n##### ICLR_all step {i}/{len(steps)}: {label} #####", flush=True)
            step_start = time.perf_counter()
            code = run_step(cmd)
            results.append((label, code, time.perf_counter() - step_start))
            if code != 0:
                print(f"!! {label} failed (exit code {code})", file=sys.stderr, flush=True)
    except KeyboardInterrupt:
        print("\n!! Interrupted", file=sys.stderr, flush=True)
        print_summary(results, time.perf_counter() - start, len(steps))
        sys.exit(130)

    print_summary(results, time.perf_counter() - start, len(steps))
    sys.exit(1 if any(code != 0 for _, code, _ in results) else 0)

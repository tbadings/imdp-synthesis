"""
Running the runs of an experiment script (experiments/ICLR_*.py), each a call of Main_SVMDP.py, and reading their results.

A script builds its list of runs, each a (label, arguments) pair, and passes it to `run_queue`, which runs them in turn
under a header "=== Run i/N: label ===". A run that fails (e.g., killed for running out of memory) is reported, and
the script carries on with the next run. At the end, the failed runs are listed and the script exits with code 1 if
there are any, so that ICLR_all.py marks the script as failed.

`python experiments/ICLR_<...>.py --list` prints the runs of a script without running them.

For the tables of the paper, `read_runs` reads the summaries of the runs, `options` gives the options of Main_SVMDP.py
for a list of arguments, and `load_benchmark` the benchmark they define.
"""

import csv
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read_runs(log_dir: Path) -> list[dict[str, str]]:
    """
    The summaries (summary.csv) of the runs in `log_dir`, oldest first: per run, its arguments and metrics by name (as
    text; an argument that is None is ""), and its folder name under "run". Folders without a summary.csv (runs that
    failed or did not finish), or with one that lacks the run's arguments (written by an older Main_SVMDP.py), are
    reported and skipped.
    """
    if not Path(log_dir).is_dir():
        sys.exit(f"No runs in {log_dir}: the folder does not exist")
    runs = []
    # Folder names start with a timestamp, so sorting them puts the runs in chronological order
    for run_dir in sorted(p for p in Path(log_dir).iterdir() if p.is_dir()):
        summary = run_dir / "summary.csv"
        if not summary.exists():
            print(f"Skipping {run_dir.name} (no summary.csv)", file=sys.stderr)
            continue
        with open(summary, newline="") as f:
            run = {row[0]: row[1] for row in list(csv.reader(f))[1:] if len(row) >= 2}  # without the header row
        if "model" not in run:
            print(f"Skipping {run_dir.name} (summary.csv without the run's arguments)", file=sys.stderr)
            continue
        runs.append({**run, "run": run_dir.name})
    return runs


def _import_repository() -> None:
    """Make the modules of the repository (benchmarks, core) importable. The repository root goes last on the path, so
    that a module of the same name in the repository root never shadows one in experiments/."""
    if str(ROOT) not in sys.path:
        sys.path.append(str(ROOT))


@lru_cache
def options(*args):
    """The options (core/options.py) that Main_SVMDP.py gets from these arguments, e.g. options("--model", "Dubins3D")."""
    _import_repository()
    from core.options import parse_arguments
    return parse_arguments([str(arg) for arg in args])


@lru_cache
def load_benchmark(*args):
    """The benchmark (benchmarks/) that Main_SVMDP.py creates from these arguments, e.g. load_benchmark("--model", "Dubins3D")."""
    _import_repository()
    import benchmarks
    from core.options import parse_arguments
    return benchmarks.create_model(parse_arguments([str(arg) for arg in args]))


def _command(args: list) -> str:
    return " ".join(str(arg) for arg in args)


def run_queue(runs: list[tuple[str, list]]) -> None:
    """
    Run Main_SVMDP.py from the repository root with the arguments of each (label, arguments) pair in turn, then list
    the failed runs and exit with code 1 if there are any. With --list as the script's argument, only print the runs.
    """
    options = sys.argv[1:]
    if options == ["--list"]:
        for i, (label, args) in enumerate(runs, 1):
            print(f"{i:>4}/{len(runs)}  {label}: {_command(args)}")
        sys.exit(0)
    if options:
        sys.exit(f"Unknown argument(s) {' '.join(options)}; --list prints the runs without running them")

    failed = []
    for i, (label, args) in enumerate(runs, 1):
        print(f"\n=== Run {i}/{len(runs)}: {label} ===", flush=True)
        code = subprocess.run([sys.executable, str(ROOT / "Main_SVMDP.py"), *(str(arg) for arg in args)],
                              cwd=ROOT).returncode
        if code != 0:
            # Negative code = killed by a signal (-9 is typical for an OS out-of-memory kill)
            print(f"!! Run {i}/{len(runs)} failed (exit code {code}): {label}", file=sys.stderr, flush=True)
            failed.append(f"Run {i}/{len(runs)}, exit code {code}: {label}\n      {_command(args)}")

    print(f"\n{len(runs) - len(failed)} of {len(runs)} runs succeeded", flush=True)
    if failed:
        print(f"!! {len(failed)} failed:", *(f"   {run}" for run in failed), sep="\n", file=sys.stderr, flush=True)
        sys.exit(1)

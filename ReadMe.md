# IMDP Synthesis

This repository implements abstraction-based methods for robust policy synthesis in discrete-time stochastic dynamical systems. The goal is to compute a policy that maximizes the probability of satisfying a specification, with a formal lower bound on that probability. The default specification is reach-avoid: reach a goal set while avoiding unsafe (critical) regions. Finite-horizon reach-avoid and finite-horizon safety are also supported (see [Specifications](#specifications)).

The continuous system is abstracted into a finite model, on which robust dynamic programming computes a policy and a lower bound on the satisfaction probability. Two abstractions are implemented, each with its own entrypoint:

- **IMDP** (`Main_IMDP.py`): an interval Markov decision process.
- **SVMDP** (`Main_SVMDP.py`): a set-valued Markov decision process.

By default, the abstraction is restricted to a tube of states and actions around rollouts of a reinforcement learning (RL) policy (PPO or SAC). Use `--dense` to abstract the full state space instead.

> **Note:** At present, the SVMDP path performs much better than the IMDP path, and it is the recommended default. All experiment scripts in this repository (`experiments/ICLR_*.py`) use `Main_SVMDP.py`.

The codebase implements and builds on methods from the following papers:

- Thom Badings and Alessandro Abate. "Probabilistic Alternating Simulations for Policy Synthesis in Uncertain Stochastic Dynamical Systems." In 2025 IEEE 64th Conference on Decision and Control (CDC), pages 3919-3924. IEEE, 2025.
- Thom Badings, Licio Romao, Alessandro Abate, David Parker, Hasan A. Poonawala, Marielle Stoelinga, and Nils Jansen. "Robust Control for Dynamical Systems with Non-Gaussian Noise via Formal Abstractions." Journal of Artificial Intelligence Research, 76:341-391, 2023.

# Installation

## 1. Python environment

The project is documented and tested with Python 3.13.

We recommend creating a dedicated environment with conda or mamba:

```bash
conda create -n dynabs-jax python=3.13
conda activate dynabs-jax
```

Next, install the base Python dependencies (including Flax and Optax for the RL front-end, and PyVista/VTK for 3D rendering):

```bash
pip install -r requirements.txt
```

## 2. JAX installation

`requirements.txt` pins JAX to version 0.12.1, because another version can draw other random numbers for the same seed (and so train other RL policies). For CPU-only execution, it installs everything needed.

For CUDA-enabled execution via conda, install the CUDA build of the same version:

```bash
conda install jaxlib=0.12.1=*cuda* jax=0.12.1 cuda-nvcc -c conda-forge -c nvidia
```

Apple Silicon note: in practice, CPU JAX has generally been more reliable here than JAX Metal.

## 3. Storm backend (optional, IMDP only)

The `storm` solver backend of the IMDP path requires the Storm model checker together with its Python bindings `stormpy`. If `stormpy` is not installed, the JAX backend remains fully available. The SVMDP path does not use Storm.

For installation instructions, see:

- Storm build documentation: https://www.stormchecker.org/documentation/obtain-storm/build.html
- Stormpy installation guide: https://stormchecker.github.io/stormpy/installation.html

# Pipeline overview

Both entrypoints share the same pipeline and command-line options (see `core/options.py`):

1. **Model.** Load the benchmark from `benchmarks/`.
2. **Partition.**
   - *Default (sparse):* train an RL policy (PPO or SAC), roll it out, and build a tube of grid cells around the rollouts. Each cell in the tube keeps the `RL_actions_per_state` discrete actions that the RL policy prefers most. The result is a `SparsePartition`.
   - *`--dense`:* partition the full state space into a grid with every discrete action enabled (`DensePartition`). RL is skipped.
   - *`--rrt` (SVMDP only):* replace RL with kinodynamic RRT (`core/rrt.py`): plan a single path from the initial state to the goal, and keep every cell within `--rrt_tube_radius` cells of it, with every discrete action enabled (a `SparsePartition`).
3. **Forward reachability.** For every cell and action, compute the forward reachable set under each cell of the noise partition.
4. **Abstraction.** Build the IMDP or the SVMDP (see below).
5. **Synthesis.** Run robust value iteration or robust policy iteration (the default). With `--satprob p < 1`, synthesis stops as soon as the value in the initial state reaches `p`; for a set of initial states, this is the minimum value over the partition cells that overlap it. For a finite horizon, run backward induction instead (see [Specifications](#specifications)).
6. **Validation.** Simulate 1000 closed-loop Monte Carlo traces of the continuous system and report the empirical satisfaction probability.
7. **Output.** Save logs and plots, plus a checkpoint if `--save_checkpoint` is set.

## IMDP path (`Main_IMDP.py`)

The IMDP has one abstract state per partition cell. For each state-action pair, the code computes a probability interval for every successor cell, plus one for the absorbing (out-of-domain) state (`core/abstraction/imdp/probability_intervals.py`). Robust dynamic programming then optimizes against the worst-case distribution within these intervals.

- Solvers: `--solver jax` (robust value iteration or robust policy iteration in JAX) or `--solver storm` (robust value iteration via Storm).
- IMDP-specific options: `--batch_size`, `--decimals`, `--pAbs_min`.

```bash
python Main_IMDP.py --model MountainCar --solver jax --noise_distr gaussian
python Main_IMDP.py --model Test1D --solver storm --no-policy_iteration
```

Note: the Storm backend supports only robust value iteration. If you select `--solver storm` with policy iteration (the default), the code emits a warning and falls back to robust value iteration.

## SVMDP path (`Main_SVMDP.py`)

The SVMDP also has one abstract state per partition cell, but its transitions are set-valued. For each state-action pair and each noise cell, the system moves, with that cell's exact probability, to some cell within a box of successor cells. The choice of cell within that box is adversarial (nondeterministic). The robust value of a state-action pair is therefore the probability-weighted sum, over the noise cells, of the minimum value over each successor box.

The SVMDP never computes probability intervals for individual successor cells:

- **Forward reachability** (`core/abstraction/svmdp/forward_reachability.py`) stores, for each state-action pair and each dimension, the merged grid-index intervals of the successors, together with the probability of each successor box.
- **Dynamic programming** (`core/abstraction/svmdp/dynprog.py`) keeps the values on a tiled grid (`successor_ids.py`) and reduces one dimension at a time, so the successor boxes are never formed explicitly.

Differences from the IMDP path:

- It always uses its own JAX dynamic programming, so `--solver` is ignored.
- `--sweep_order {trajectory,random}` sets the order of the state sweeps. The default `trajectory` sweeps states nearest the goal along the RL rollouts first. Dense runs always use a random order.
- `--no-mc_simulations` skips Monte Carlo validation, for example in parameter sweeps.
- It writes a `summary.csv` with timings, abstraction size, the lower and upper bounds on the optimal value, and the empirical satisfaction probability.

```bash
python Main_SVMDP.py --model Quadcopter2D --algo ppo --satprob 0.99
python Main_SVMDP.py --model MountainCar --dense
```

# Specifications

A benchmark sets its specification through two optional attributes (see `core/specification.py`):

- `spec`: `'reach_avoid'` (the default) or `'safety'`.
- `horizon`: the number of steps `N`, or `None` (the default) for an unbounded horizon. `--horizon N` overrides it.

`N` counts transitions, so the states `x_0, ..., x_N` are all checked. Leaving the state space, and noise beyond the truncated noise support, always count as a failure.

| `spec` | `horizon` | Satisfied if |
| --- | --- | --- |
| `reach_avoid` | `None` | the goal is reached at some time, without a critical state before. |
| `reach_avoid` | `N` | the goal is reached within `N` steps, without a critical state before. |
| `safety` | `N` | no critical state is visited at times `0, ..., N`. The state-space boundary acts as the safe set. |

How a finite horizon is solved:

- **Backward induction.** Every step reads only the values of the previous step, so after `k` steps the value is exactly the `k`-step value. Both paths have their own solver for this: `SVMDP_DP_finite` in `core/abstraction/svmdp/dynprog.py` and `RVI_JAX_finite` in `core/abstraction/imdp/rvi_jax.py`. The unbounded-horizon solvers update the values in place, which carries value over several steps within one sweep, so they cannot simply be stopped after `N` sweeps.
- **Time-dependent policy.** The policy has one row per time step, of shape `[N, num_states]`. The Monte Carlo validation simulates exactly `N` steps.
- **Options that do not apply.** `--policy_iteration`, `--sweep_order`, `--satprob`, and `--dp_timeout` are ignored.

Restrictions:

- **Safety needs a finite horizon.** With unbounded noise, the truncated noise tail counts as a failure at every step, so the bound tends to zero. Moreover, value iteration for safety converges from above, so its iterates are not lower bounds.
- **Safety needs `--dense`.** The RL front-end only supports reach-avoid rewards, and a safety benchmark has no goal set.
- **Storm.** The Storm backend (`--solver storm`) only supports unbounded reach-avoid, since a finite horizon needs a policy per time step. Other specifications fail before the abstraction is built.
- **IMDP action pruning.** The IMDP path normally drops state-action pairs whose worst-case one-step failure probability exceeds 10%. Under a safety specification with a narrow safe set, this can remove every action, so pruning is disabled for safety.

```bash
python Main_SVMDP.py --model DoubleIntegrator --dense --horizon 10        # finite horizon on any reach-avoid benchmark
python Main_IMDP.py --model DoubleIntegrator --dense --horizon 10         # the same on the IMDP path
```

# Available benchmarks

| Name | State dim | Input dim | Description |
| --- | --- | --- | --- |
| `Test1D` | 1 | 1 | Simple 1D test model. |
| `DoubleIntegrator` | 2 | 1 | Double integrator. |
| `Pendulum` | 2 | 1 | Inverted pendulum. |
| `MountainCar` | 2 | 1 | Mountain car. |
| `Dubins3D` | 3 | 2 | Dubins vehicle. |
| `Dubins4D` | 4 | 2 | Dubins vehicle with velocity state. |
| `CartPole` | 4 | 1 | Cart-pole balancing. |
| `CartPole_hard` | 4 | 1 | CartPole with an obstacle hanging above the middle of the track, so the pole must tilt to pass underneath. |
| `Quadcopter2D` | 4 | 2 | Quadcopter with 2D position and velocity. |
| `Quadcopter2D_battery` | 5 | 2 | Quadcopter2D with a battery state. |
| `Quadcopter3D` | 6 | 3 | Quadcopter with 3D position and velocity. |
| `Quadcopter3D_small` | 6 | 3 | Reduced Quadcopter3D configuration for faster debugging. |
| `Quadcopter3D_battery` | 7 | 3 | Quadcopter3D with a battery state. |
| `Quadcopter2D_2agent` | 8 | 4 | Two Quadcopter2D agents swap sides around a central obstacle and a wall. |
| `Crossroads` | 8 | 4 | Two Quadcopter2D agents fly through a crossroads, one west to east and one south to north, along two streets that cross at the center (formerly `Quadcopter2D_2agent_C`; experiment Q1). |
| `Dubins4D_x0set` | 4 | 2 | Dubins4D from a set of initial states: 2k+1 cells in x and y (k = `--x0_set_size`), 5 in the angle and the velocity (experiment Q4). |
| `Quadcopter2D_x0set` | 4 | 2 | Quadcopter2D from a set of initial states: 2k+1 cells in both positions (k = `--x0_set_size`), 5 in both velocities (experiment Q4). |
| `CollisionAvoidance` | 2 | 2 | Point pushed away by two obstacles, from two initial boxes (logRASM, experiment Q3). |
| `TripleIntegrator` | 3 | 1 | Linear triple integrator, from two initial boxes (logRASM, experiment Q3). |
| `PlanarRobot` | 3 | 2 | Robot with acceleration and heading inputs among four obstacles (logRASM, experiment Q3). |
| `Drone4D_logRASM` | 4 | 2 | Drone with cubic damping and crosswind; the paper's Q3 Drone4D (logRASM, experiment Q3). |

The ARCH-COMP benchmarks in `benchmarks/archcomp/` are also available (`Anaesthesia_*`, `AutonomousVehicle3D`, `BuildingAutomation4D*`, `IntegratorChain*`, `PatrolRobot_*`, `VanDerPol*`; see `ARCHCOMP_BENCHMARKS` in `benchmarks/archcomp/__init__.py`).

## Defining a benchmark

Each system has one module in `benchmarks/` (for example `quadcopter.py`) with its dynamics and its benchmarks. The dynamics class subclasses `Benchmark` (`benchmarks/base.py`) and defines the state variables, the noise (with `set_noise`), `step(x, u, w)`, and `successor_bounds(x_min, x_max, u_min, u_max)`, which bounds the noise-free successors of a box of states and inputs (the base class clips the inputs to the input space and compiles it with JAX). States that saturate at a bound of the state space use `saturate`, which keeps them strictly inside the grid. Each benchmark then specifies its sets as boxes (`core.box.Box`), for example:

```python
class Quadcopter2D(QuadcopterDynamics):
    def __init__(self, args):
        QuadcopterDynamics.__init__(self, args, dim=2)
        self.plot_dimensions = [0, 2]

        self.state_space = Box([-20, -2, -20, -2], [20, 2, 20, 2], names=self.state_variables)
        self.state_grid = [80, 10, 80, 10]   # partition cells per state dimension
        self.input_space = Box([-1, -1], [1, 1])
        self.input_grid = [5, 5]             # discrete inputs per input dimension

        region = self.state_space.restrict    # copy of the state space, narrowed in the named dimensions
        self.goal = [region(x_pos=(12, 18), y_pos=(12, 18))]
        self.critical = [region(x_pos=(-20, 8), y_pos=(-7, -4)), region(x_pos=(-8, 20), y_pos=(4, 7))]
        self.x0 = Box.point([-15.0, 0.01, -15.0, 0.01])
```

- **State space.** Leaving it counts as a failure; under a safety specification, it is the safe set.
- **Initial states.** `x0` is a box: `Box.point(x)` for a single initial state, or a set of initial states such as `region(x_pos=(-16, -14), x_vel=(-1, 1), y_pos=(-16, -14), y_vel=(-1, 1))`; or a list of boxes for their union. Name every dimension to narrow: `restrict` keeps the state-space bounds in the others. The partition takes as initial states the cells that overlap `x0` (for a single initial state, the cell that contains it), and the reported bound is the minimum of their values. The Monte Carlo runs start uniformly in `x0` (for a union, each run picks a box with probability proportional to its volume), and the RL rollouts uniformly in the cells of a box picked uniformly at random, widened by `--reset_margin` (default 0.1) of a cell on each side.
- **Goal and critical sets.** The partition takes as goal the cells fully contained in a goal box, and as critical the cells that overlap a critical box.
- **Optional attributes.** `spec` and `horizon` (see [Specifications](#specifications)), `wrapped` (the names of state dimensions that wrap around, such as angles), and `rl_config` (an instance of `core.rl.config.RLConfig`; the RL options on the command line override it). A benchmark can also override `plot_simulation` to add plots of the simulated traces, such as an animation.
- **Registration and checks.** Add the class to `BENCHMARKS` in `benchmarks/__init__.py`. `create_model` checks the finished benchmark: the dimensions of its boxes and grids, and that `x0` is a box in the state space.

# Command-line options

Unless marked otherwise, options apply to both entrypoints. Run `python Main_SVMDP.py --help` for the full list.

## Model and abstraction

- `--model`: benchmark name (see above).
- `--noise_distr {gaussian,normal,triangular}`: noise model. `normal` is an alias of `gaussian`.
- `--damping`: velocity damping for the quadcopter benchmarks.
- `--model_version`: model variant (only used by some benchmarks).
- `--x0_set_size k`: size of the set of initial states of the `*_x0set` benchmarks (default `0`).
- `--dense`: use a dense partition and skip RL.
- `--fix_num_states`, `--fix_num_actions`, `--fix_num_choices`: rescale the benchmark's state or action grid to approximately fit a budget. These require `--dense`.
- `--shrink_frs`: shrink forward reachable sets slightly inward for numerical stability.

## Synthesis

- `--horizon N`: finite horizon of the specification; overrides the benchmark's `horizon` (see [Specifications](#specifications)).
- `--policy_iteration` / `--no-policy_iteration`: robust policy iteration (default) or robust value iteration.
- `--satprob`: stop synthesis once the value in the initial state (the minimum over a set of initial states) reaches this bound (default `1`, i.e. run to convergence).
- `--epsilon`: *SVMDP only.* Unbounded-horizon synthesis has converged once the gap between the lower and upper bound in the initial state is below this tolerance (default `1e-3`).
- `--dp_max_iterations`: *SVMDP only.* Maximum number of iterations of unbounded-horizon synthesis (policy or value iteration; default `10000`); it stops there even if the gap is above `--epsilon`.
- `--dp_timeout`: *SVMDP only.* Time limit of synthesis in seconds (default `7200`, i.e. 2 hours; `inf` for no limit). It is checked before each improvement sweep, so synthesis can overrun it by up to one iteration; it then stops and reports the lower and upper bounds reached so far. Ignored for a finite horizon, with a warning if it was set to another value than the default.
- `--dp_float64` / `--no-dp_float64`: *SVMDP only.* Run the dynamic program in 64-bit precision: the state values and the robust Bellman backups are float64 instead of float32 (default off). The rest of the run, including the abstraction, stays 32-bit; 64-bit JAX types are enabled during the dynamic program only. Doubles the memory of the values (on the tiled grid), which matters for `Quadcopter2D_2agent`.
- `--solver {jax,storm}`: *IMDP only.*
- `--sweep_order {trajectory,random}`: *SVMDP only.*

## Reinforcement learning (sparse partition)

- `--algo {ppo,sac}` (alias `--rl_algo`): RL algorithm.
- `--load_policy PATH`: load a saved RL policy (`rl_policy.pkl`) instead of training.
- `--total_timesteps`, `--eval_episodes`, `--max_steps`, `--eval_steps`: training and rollout budgets.
- `--RL_actions_per_state`: number of discrete actions kept per state in the tube.
- `--tube_method {inflation,smart}`, `--inflation_rate`, `--smart_tube_rate`: how the tube around the rollouts is constructed.
- Reward shaping (`--goal_reward`, `--unsafe_penalty`, `--distance_cost`, ...) and PPO/SAC hyperparameters: see `--help` and `core/rl/config.py`.

## Kinodynamic RRT (sparse partition, `--rrt`)

*SVMDP only.* Instead of RL, a kinodynamic RRT grows a tree of simulated rollouts (the dynamics with one sampled noise realization each) from the initial state (for a box of initial states, its center), and returns the shortest goal-reaching path it finds. The active states are the cells within `--rrt_tube_radius` cells of that path plus the cells of the initial states, each with every discrete action. The run's output folder gets `rrt_tree.npz` and `rrt_tree.pdf`/`.png` (the tree and the path) and `rrt_reference.npz` (the path's states, inputs, and noise, and the active states). The defaults are the settings of the paper's RRT experiment (`experiments/ICLR_RRT.py`).

- `--rrt_tube_radius`: radius of the tube around the path in cells (the state inflation), one value or one per state dimension (default `2`).
- `--rrt_iterations` (default `15000`), `--rrt_step_horizon` (steps per tree edge, default `1`), `--rrt_control_samples` (inputs sampled per iteration, default `16`), `--rrt_parent_candidates` (nearest nodes tried as parent, default `16`), `--rrt_goal_bias` (probability of sampling the target in the goal set, default `0.1`), `--rrt_time_weight` (weight of the path length in the score of a new edge, default `0.01`).
- `--rrt_clearance`: margin in cells by which the planner enlarges the obstacles and shrinks the state space (except in wrapping dimensions), one value or one per state dimension (default `2`).

## Performance and memory tuning

- `--frs_batch_size`: number of regions processed per batch when computing forward reachable sets.
- `--compress_frs`: *SVMDP only.* Store each distinct successor pattern (the intervals relative to the state's cell, and the box probabilities) once, with one pattern ID per state-action pair. Gives the same results with far less memory when the patterns repeat (e.g., linear dynamics on a grid); experiment Q1 uses it for `Quadcopter3D_battery` and `Crossroads`.
- `--dp_batch_size`: *SVMDP only.* Number of states per batch in the dynamic program (default `1000`). Per batch, it reads the values of every cell in each state-action pair's successor intervals, which is large for noisy benchmarks. Reduce it if the dynamic program runs out of memory, as `AutonomousVehicle3D` requires.
- `--batch_size`: *IMDP only.* Number of states processed together when computing transition probability intervals. If you run into memory limits on the IMDP path, reduce this first. On larger benchmarks, values such as `1000`, `100`, or even smaller may be necessary.
- `--gpu` / `--no-gpu`: select the main JAX platform.
- `--gpu_rvi` / `--no-gpu_rvi`: select the device used for robust dynamic programming.

## Reproducibility, output, and plotting

- `--seed`: random seed for the DP sweep order, RL training and evaluation, and the Monte Carlo simulations.
- `--log-level {DEBUG,INFO,WARNING,ERROR}`: logging verbosity.
- `--output_root`: root directory for timestamped run folders (default `output`).
- `--save_checkpoint`, `--load_checkpoint PATH`: see below.
- `--mc_simulations` / `--no-mc_simulations`: *SVMDP only.* Run or skip Monte Carlo validation.
- `--plot_title`, `--plot_grid`, `--plot_ticks` (each with a `--no-` variant).
- `--plot_SA_tube`: plot the state-action tube around the RL rollouts (2D plot dimensions only).
- `--plot_learning_curve`: plot the learning curve during RL training (off by default). After every training chunk (20 for PPO, 50 for SAC), `rl_learning_curve.png` and `rl_learning_curve.csv` are rewritten with the training reward, the losses and entropy (plus KL for PPO, Q-value and temperature for SAC), how the training episodes ended (goal, unsafe, out of bounds, time-out), and how 1000 deterministic rollouts of the current policy from `x0` end, how many steps they take to the goal, and how many cells they visit. The trained policy does not change.
- `--paper_figures`: use the figure style from the paper.

# Reusing a checkpoint

With `--save_checkpoint`, a checkpoint is saved after policy synthesis and Monte Carlo validation, before plotting. To regenerate plots without rerunning abstraction, synthesis, or simulations, load it with the same entrypoint that created it:

```bash
python Main_SVMDP.py --load_checkpoint output/<timestamp>_<model>/checkpoint.pkl
python Main_IMDP.py --load_checkpoint output/<timestamp>_<model>/checkpoint.pkl
```

The checkpoint includes the model, partition, abstraction, synthesized values and policy, and simulation traces. SVMDP checkpoints also include the run summary. Current plotting options (such as `--plot_title`) apply to the regenerated figures, which are written to a new output directory. Checkpoints must contain completed synthesis and simulation results; abstraction-only checkpoints are not supported.

To reuse only the trained RL policy and rebuild everything else, pass `--load_policy output/<timestamp>_<model>/rl_policy.pkl`.

# Output structure

Each run creates an output directory named like:

```text
output/2026-06-02_10-49-08_MountainCar/
```

Depending on the entrypoint, benchmark, and options, that directory may contain:

- `run_<timestamp>.log`: full log output.
- `rl_policy.pkl`: the trained RL policy (sparse runs).
- `rl_trajectories.{png,pdf}`: RL evaluation rollouts. With `--plot_SA_tube`, also `rl_trajectories_active_states.{png,pdf}`.
- `rl_learning_curve.{png,csv}` (with `--plot_learning_curve`): the RL learning curve, updated during training.
- `summary.csv` (SVMDP only): the run's arguments (for a run from a checkpoint, those of the run that made the checkpoint) and the initial states `x0` as `[lower, upper]` (for a union of boxes, a list of them), followed by the RL, abstraction, and synthesis times; number of states, actions, and state-action pairs; the lower bound in the initial state (`optimal_value`; for a set of initial states, the minimum over its cells) and the DP's upper bound on it (`optimal_value_upper`; equal to `optimal_value` for a finite horizon, and only tight when the DP stopped on `--epsilon` rather than `--satprob`, `--dp_max_iterations` or `--dp_timeout`); why the DP stopped (`dp_termination`: `converged` when the gap at the initial state fell below `--epsilon`, `threshold_reached` for `--satprob`, `timeout` for `--dp_timeout`, `max_iterations` for `--dp_max_iterations`, and `horizon_reached` for a finite horizon); empirical satisfaction probability. The specification and horizon are in the log (`- Specification: ...`).
- `values_per_step.csv` (finite horizon only): the value in the initial state with `k` steps remaining, for `k = 0, ..., N`.
- `checkpoint.pkl` (with `--save_checkpoint`).
- Heatmaps of the synthesized values, and trajectory plots of the Monte Carlo traces.
- Benchmark-specific animations: GIFs for Pendulum, MountainCar, and CartPole. With SVMDP, also a trace plot and GIF for the two-quadcopter benchmarks (`Quadcopter2D_2agent`, `Crossroads`).

## Quadcopter3D 3D rendering

Quadcopter3D runs (including its variants) also export `traces_3D_pyvista_<timestamp>.png`, alongside a Matplotlib 3D plot (PNG/PDF) as a backup. The PyVista renderer lives in `core/plotting/quadcopter3D.py`. It uses a view at 60° elevation and 25° azimuth, with orthographic framing fitted to the domain. The surface tiles are decorative, with a spacing of up to two world units, and do not represent abstraction cells. Paths use a shape-preserving cubic spline through the simulation samples.

Rendering runs in a separate process, so a native OpenGL crash does not interrupt the benchmark. Failures are logged, and the Matplotlib backup remains available.

# Experiment scripts

The `ICLR_*.py` launchers in `experiments/` run batches of `Main_SVMDP.py` with fixed arguments. They can be started from any folder (e.g. `python experiments/ICLR_Q3.py` from the repository root). Each script passes `--output_root`, so the output folders of its runs go to its own folder in `experiments/` (not in git), as listed below. `python experiments/ICLR_<...>.py --table [LOG_DIR]` (for Q1 to Q3 and RRT; for Q4, `--plot`) only writes the experiment's table of the paper (Q4: its figures) from the run summaries in LOG_DIR (default: the script's own folder in `experiments/`), to `tables_Q1/`, `tables_Q2/`, `tables_Q3/`, `tables_RRT/`, or `figures_Q4/` in the repository root (not in git). The tables of Q1 and Q2 are formatted as in `main.tex`, so they can replace those tables verbatim; runs are identified by the arguments in their `summary.csv`, and missing runs are reported and give dashes (in Table 1 of Q1, `OOM`). Runs of a benchmark that was renamed since (see `RENAMED_MODELS` in `experiments/experiment_runs.py`) count under its current name. All scripts run `Main_SVMDP.py` through `experiments/experiment_runs.py`: a script builds its list of runs, each with a label, and runs them in turn under a header `=== Run i/N: label ===`. A run that fails (e.g., out of memory, or killed after 6 hours, the wall-clock limit of a run) is reported and skipped, and at the end the script lists the failed runs (label and arguments) and exits with code 1. No script sets `--dp_timeout`, so the synthesis of every run has the default limit of 2 hours (overrun by at most one iteration), after which it stops with the bounds reached so far. `python experiments/ICLR_<...>.py --list` prints a script's runs without running them.

- `ICLR_Q1.py`: main benchmark runs, in `experiments/Q1/`. Edit `RUN_BENCHMARKS`, `ALGOS`, `SEEDS`, and `RUN_DENSE` at the top of the file to choose what to run. `--table` writes Table 1 (`tab:main_results`) to `tables_Q1/main_results.tex`; runs of benchmarks that are not in the table are ignored. A row over fewer seeds than the others, or with a run whose synthesis did not converge (e.g., stopped by `--dp_timeout`; `dp_termination` in `summary.csv`), is marked by a comment in the table, and such runs are reported.
- `ICLR_Q1-fixed-buget.py`: dense baselines under fixed choice budgets (`--dense --fix_num_choices ...`), in `experiments/Q1-fixed-budget/`. `--table` writes `tab:fixed_budget_results` to `tables_Q1/fixed_budget.tex`.
- `ICLR_Q2.py`: sweeps over `--inflation_rate` and `--RL_actions_per_state` for Dubins3D and Quadcopter2D, with PPO over 5 seeds, in `experiments/Q2/`. `--table` writes `tab:ablation_stacked` to `tables_Q2/ablation.tex`: per cell the mean bound over the seeds (rounded down to three decimals), with the benchmarks' own values (their `rl_config`) highlighted.
- `ICLR_Q3.py`: comparison with the neural certificates of Badings et al. (CAV 2025) on the benchmarks in `benchmarks/lograsm/`: PPO over 5 seeds until the bound reaches 0.99, logged to `experiments/Q3/`. `python experiments/ICLR_Q3.py --table [LOG_DIR]` writes the LaTeX table to `tables_Q3/` (runtime: mean and standard deviation over the seeds; bound: minimum, median, and maximum over the seeds, rounded down).
- `ICLR_Q4.py`: sets of initial states of growing size (`--x0_set_size`) on `Quadcopter2D_x0set` and `Dubins4D_x0set`, with PPO and SAC over 5 seeds and the dense baseline (only for `Quadcopter2D_x0set`: that of `Dubins4D_x0set` does not fit in memory, so the figures take its number of states from its grid; see `NO_DENSE_RUNS`), logged to `experiments/Q4/` (the two runs for the rollout plots to `experiments/Q4/rollout_plots/`). `python experiments/ICLR_Q4.py --plot [LOG_DIR]` only writes the TikZ/pgfplots figures from the logs to `figures_Q4/`; runs of the old name `Drone4D_x0set` are read as `Quadcopter2D_x0set`.
- `ICLR_RRT.py`: the comparison to RRT-based tube construction (appendix of the paper): `--rrt` on Quadcopter2D (Drone4D in the paper) and Dubins4D for several tube radii over 5 seeds, with at most 500 DP iterations (`--dp_max_iterations`), logged to `experiments/RRT/`. `python experiments/ICLR_RRT.py --table [LOG_DIR]` writes `tab:rrt-drone4d` and `tab:rrt-dubins4d` to `tables_RRT/rrt.tex` (abstraction sizes: means over the seeds; bounds: minimum, median, and maximum over the seeds, rounded down to three decimals as in Table 1; the RL rows from the Q1 runs in `experiments/Q1/`), and copies the RRT trees of seed 0 for `fig:RRT` to `figures_RRT/`.
- `ICLR_figures.py`: runs that produce the paper figures, in `experiments/figures/`.
- `ICLR_all.py`: runs all of the above in turn, in the order Q4 (followed by its figures), the paper figures, Q2, Q3, Q1 (each followed by its table), RRT (followed by its tables and figures, whose RL rows come from the Q1 runs), and Q1 fixed budget (followed by its table). Each launcher runs in its own process, so a failing launcher does not stop the others; a launcher counts as failed if any of its runs failed. `python experiments/ICLR_all.py Q3 Q4` runs only the named experiments (still in the order above), and `python experiments/ICLR_all.py --list` prints the commands without running them. To see the output live and keep a log, run `PYTHONUNBUFFERED=1 python experiments/ICLR_all.py 2>&1 | tee ICLR_all.log`. At the end it prints the runtime of every step and marks the failed ones.

# Repository structure

- `Main_IMDP.py`, `Main_SVMDP.py`: entrypoints for the two abstraction paths.
- `experiments/`: the `ICLR_*.py` experiment scripts (see [Experiment scripts](#experiment-scripts)).
- `benchmarks/`: one module per system with its dynamics and benchmarks (`affine.py`, `cartpole.py`, `dubins.py`, `mountain_car.py`, `pendulum.py`, `quadcopter.py`, the ARCH-COMP benchmarks in `archcomp/`, and the benchmarks of Badings et al. (CAV 2025) for experiment Q3 in `lograsm/`); `base.py` holds the `Benchmark` base class, and `dynamics/` the noise distributions and interval arithmetic.
- `core/box.py`: the `Box` class for state spaces, input spaces, and regions.
- `core/options.py`: command-line options shared by both entrypoints.
- `core/specification.py`: specification types and horizon, their validation, and the initial values of the finite-horizon dynamic programs.
- `core/rl/`: RL front-end (PPO, SAC, environment wrapper, tube construction).
- `core/rrt.py`: kinodynamic RRT, the alternative to RL with `--rrt` (planner, tube around the path, and plot of the tree).
- `core/abstraction/`: partitions (`partition.py`) and the two abstractions:
  - `imdp/`: forward reachability, probability intervals, and the JAX and Storm solvers.
  - `svmdp/`: forward reachability, the tiled value grid, and the dynamic programming solver.
- `core/validate/`: Monte Carlo simulation.
- `core/plotting/`: heatmaps, trajectory plots, and the PyVista Quadcopter3D renderer.
- `tests/`: tests of the solvers, specifications, initial states, RRT, and the ARCH-COMP and logRASM benchmarks.

# Tests

- `tests/test_specifications.py` compares both finite-horizon solvers against plain reference implementations of one Bellman step, on a small 2D model. The SVMDP reference enumerates every successor box and cell; the IMDP reference solves a linear program per state-action pair. The tests also check monotonicity in the horizon, convergence to the unbounded-horizon solvers, the Monte Carlo rates against the bounds, the specification checks, and that an SVMDP synthesis stopped by `--dp_timeout` still gives sound bounds.
- `tests/test_initial_states.py`: initial states `x0` (a point, a box, or a union of boxes): the initial cells, the benchmark check, the start states of the Monte Carlo simulations and of the RL rollouts, the stopping check of the SVMDP synthesis over several initial states, and the `x0` boxes of the Q4 benchmarks.
- `tests/test_rrt.py`: the tube around an RRT path against a brute-force computation, and the planner on a small double integrator.
- `tests/test_archcomp_benchmarks.py`, `tests/test_lograsm_benchmarks.py`: checks of these benchmarks that need no abstraction (they build, have a valid specification and initial states, and their successor bounds contain sampled successors).

The tests need `pytest`; run them from the repository root:

```bash
pip install pytest
python -m pytest tests
```

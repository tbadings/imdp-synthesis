import argparse
import warnings

DP_TIMEOUT_DEFAULT = 3 * 3600  # Default time limit of unbounded-horizon SVMDP synthesis, in seconds


def _nonnegative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError('Expected a non-negative integer.')
    return parsed


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError('Expected a positive integer.')
    return parsed


def _positive_float(value: str) -> float:
    parsed = float(value)
    if not parsed > 0:
        raise argparse.ArgumentTypeError('Expected a positive number.')
    return parsed


def _probability(value: str) -> float:
    parsed = float(value)
    if not 0.0 <= parsed <= 1.0:
        raise argparse.ArgumentTypeError('Expected a value in [0, 1].')
    return parsed


def parse_arguments(argv=None):
    '''
    Function to parse arguments provided

    :return: Object with all arguments
    '''

    # Options
    parser = argparse.ArgumentParser()
    parser.add_argument('--debug', action=argparse.BooleanOptionalAction, default=False,
                        help="If True, perform additional checks to debug python")
    parser.add_argument('--seed', type=int, default=0,
                        help="Seed for random number generators (Jax, Numpy)")
    parser.add_argument('--decimals', type=_nonnegative_int, default=4,
                        help="Number of decimals to work with for storing probabilities")
    parser.add_argument('--pAbs_min', type=_probability, default=0.0001,
                        help="Minimum probability for absorbing states")
    parser.add_argument('--satprob', type=float, default=1,
                        help="Lower bound on the satisfaction probability to synthesize a policy for (if <1, then the policy synthesis is terminated once the bound is met).")
    parser.add_argument('--epsilon', type=_probability, default=1e-3,
                        help="Initial-state gap tolerance for unbounded-horizon SVMDP synthesis.")
    parser.add_argument('--dp_max_iterations', type=_positive_int, default=10000,
                        help="Maximum number of iterations of unbounded-horizon SVMDP synthesis (policy or value "
                             "iteration); it stops there even if the gap at the initial state is above --epsilon.")
    parser.add_argument('--dp_timeout', type=_positive_float, default=DP_TIMEOUT_DEFAULT,
                        help="Time limit in seconds of unbounded-horizon SVMDP synthesis (default: "
                             f"{DP_TIMEOUT_DEFAULT} s.; pass inf for no limit). It is checked before each improvement "
                             "sweep, so synthesis can overrun it by up to one iteration; it then stops with the bounds "
                             "reached so far. Ignored for a finite horizon.")
    parser.add_argument('--dp_float64', action=argparse.BooleanOptionalAction, default=False,
                        help="SVMDP only: run the dynamic program in 64-bit precision, i.e., keep the state values and "
                             "compute the robust Bellman backups in float64 instead of float32. The rest of the run, "
                             "including the abstraction (successor intervals and box probabilities), stays 32-bit; "
                             "float64 represents its float32 probabilities exactly. Doubles the memory of the values.")
    parser.add_argument('--horizon', type=_positive_int, default=None,
                        help="Finite horizon (number of steps) of the specification. Overrides the benchmark's "
                             "`horizon`; if neither is set, the horizon is unbounded. Safety specifications "
                             "require a finite horizon.")

    parser.add_argument('--dense', action=argparse.BooleanOptionalAction, default=False,
                        help="If True, use dense partitioning without the need of RL exploration.")
    parser.add_argument('--rrt', action=argparse.BooleanOptionalAction, default=False,
                        help="If True, find the active states with kinodynamic RRT (core/rrt.py) instead of RL: the "
                             "cells within --rrt_tube_radius cells of the planned path, with all discrete inputs "
                             "enabled in every cell. Set with the --rrt_* options.")
    parser.add_argument('--model', type=str, default='',
                        help="Benchmark model to run")
    parser.add_argument('--model_version', type=int, default=0,
                        help="Version of the model to use (optinal; 0 by default)")
    parser.add_argument('--x0_set_size', type=_nonnegative_int, default=0,
                        help="Size k of the set of initial states of the *_x0set benchmarks: a box of 2k+1 cells "
                             "around x0 in the dimensions that the benchmark scales (default 0).")
    parser.add_argument('--damping', type=float, default=0.0,
                        help="Damping factor for models with velocity damping")
    parser.add_argument('--noise_distr', type=str, default='gaussian', choices=['gaussian', 'normal', 'triangular'], # 'normal' is alias for 'gaussian'
                        help="Noise distribution type to use ('normal' is treated as 'gaussian')")

    parser.add_argument('--fix_num_states', type=int, default=None,
                            help="Budget for total number of abstract states (optional; if not given, the partitioning is determined by the benchmark's default).")
    parser.add_argument('--fix_num_actions', type=int, default=None,
                                help="Budget for total number of abstract actions (optional; if not given, the partitioning is determined by the benchmark's default).")
    parser.add_argument('--fix_num_choices', type=int, default=None,
                                help="Budget for total number of abstract choices (optional; if not given, the partitioning is determined by the benchmark's default).")

    parser.add_argument('--gpu', action=argparse.BooleanOptionalAction, default=False,
                        help="If true, run on GPU. Otherwise, run on CPU")
    parser.add_argument('--gpu_rvi', action=argparse.BooleanOptionalAction, default=False,
                        help="If true, run RVI on GPU. Otherwise, run on CPU")
    
    parser.add_argument('--policy_iteration', action=argparse.BooleanOptionalAction, default=True,
                        help="If true, run policy iteration. Otherwise, run value iteration")
    parser.add_argument('--sweep_order', type=str, default='trajectory', choices=['random', 'trajectory'],
                        help="Order of the DP state sweeps: random, or by steps-to-goal along the RL rollouts (nearest the goal first)")
    parser.add_argument('--solver', type=str, default='jax', choices=['jax', 'storm'],
                        help="Solver backend to use for robust dynamic programming")

    parser.add_argument('--mode', type=str, default='fori_loop',
                        help="Should be one of 'fori_loop', 'vmap', 'python'")
    parser.add_argument('--batch_size', type=_positive_int, default=100,
                        help="For computing the transition probability intervals, the number of states to process in a vectorized fashion (Warning: increasing this too much drastically increases memory usage for JIT compilation by JAX!)")
    parser.add_argument('--dp_batch_size', type=_positive_int, default=1000,
                        help="SVMDP only: number of states per batch in the dynamic program. Lower it if the dynamic "
                             "program runs out of memory: per batch, it reads the values of every cell in the union of "
                             "each state-action pair's successor intervals.")
    parser.add_argument('--frs_batch_size', type=_positive_int, default=1000,
                        help="Number of state regions to process per batch when computing forward reachable sets. Larger values reduce Python-JAX round trips but increase peak memory usage.")
    parser.add_argument('--compress_frs', action=argparse.BooleanOptionalAction, default=False,
                        help="Store each distinct successor pattern (intervals relative to the state's cell, and box "
                             "probabilities) once, with one pattern ID per state-action pair. Gives the same results "
                             "with far less memory when the patterns repeat (e.g., linear dynamics on a grid).")
    parser.add_argument('--shrink_frs', type=float, default=0.0001,
                        help="Amount to shrink forward reachable set bounds inward for numerical stability (avoids misclassification when the FRS lands exactly on a cell boundary).")
    parser.add_argument('--log-level', type=str, default='INFO', choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
                        help='Logging verbosity level')
    parser.add_argument('--output_root', type=str, default='output',
                        help='Base directory where per-run output folders are created')
    parser.add_argument('--load_checkpoint', type=str, default=None, metavar='PATH',
                        help='Path to a checkpoint.pkl file saved by a previous run. '
                             'Requires completed synthesis and simulation results; '
                             'regenerates plots without rerunning either.')
    parser.add_argument('--save_checkpoint', action=argparse.BooleanOptionalAction, default=False,
                        help="Save a checkpoint after policy synthesis and simulation, before plotting")
    parser.add_argument('--mc_simulations', action=argparse.BooleanOptionalAction, default=True,
                        help="If True, run Monte Carlo simulations after policy synthesis. Use --no-mc_simulations to skip.")
    # Plotting options
    parser.add_argument('--plot_SA_tube', action=argparse.BooleanOptionalAction, default=False,
                            help="If True, create plot for the state-action tube around the RL rollouts")
    parser.add_argument('--plot_grid', action=argparse.BooleanOptionalAction, default=False,
                        help="If True, plot unit grids in figures")
    parser.add_argument('--plot_title', action=argparse.BooleanOptionalAction, default=False,
                        help="If True, plot titles in figures")
    parser.add_argument('--plot_ticks', action=argparse.BooleanOptionalAction, default=True,
                        help="If True, plot ticks in figures")
    parser.add_argument('--paper_figures', action=argparse.BooleanOptionalAction, default=False,
                            help="If True, create figures as used in the paper")

    # Reinforcement learning options.
    # Every option here defaults to None, meaning "not given". The actual defaults live in
    # `core.rl.config.RLConfig`, each benchmark overrides the ones it cares about through its
    # `rl_config` attribute, and anything passed here overrides both. See `resolve_rl_config`.
    rl = parser.add_argument_group(
        "reinforcement learning",
        "Overrides for the benchmark's rl_config (core.rl.config.RLConfig holds the defaults).",
    )

    # Algorithm selection
    rl.add_argument("--rl_algo", "--algo", type=str, default=None, choices=["ppo", "sac"],
                    help="Reinforcement learning algorithm to use ('ppo' or 'sac').")

    # Policy checkpoint loading
    rl.add_argument("--load_policy", "--load_rl_policy", type=str, default=None, dest="load_policy",
                    help="Path to saved RL policy (.pkl) or directory to skip training and load policy.")
    rl.add_argument("--plot_learning_curve", action=argparse.BooleanOptionalAction, default=None,
                    help="Plot the learning curve during RL training (off by default). After every training chunk, "
                         "rl_learning_curve.png and rl_learning_curve.csv in the output directory are rewritten with "
                         "the training reward and losses, how the training episodes ended, and how 1000 "
                         "deterministic rollouts of the current policy from x0 end. Costs a few percent of the "
                         "training time; the trained policy is the same.")

    # Rollouts
    rl.add_argument("--total_timesteps", type=_positive_int, default=None,
                    help="Total number of environment steps to train PPO for.")
    rl.add_argument("--eval_episodes", type=_positive_int, default=None,
                    help="Number of evaluation rollouts used to measure the policy and seed the tube.")
    rl.add_argument("--reset_margin", type=float, default=None,
                    help="Evaluation rollouts start uniformly in the cells of the initial states x0, widened by this "
                         "fraction of a cell on each side (default 0.1).")
    rl.add_argument("--x0_start_fraction", type=_probability, default=None,
                    help="Fraction of training episodes that start in the evaluation start region around x0; the "
                         "others start uniformly in the state space (default 0).")
    rl.add_argument("--max_steps", type=_positive_int, default=None,
                    help="Truncation for *training* episodes. Shorter episodes reset more often, "
                         "which spreads the training data over the whole state space.")
    rl.add_argument("--eval_steps", type=_positive_int, default=None,
                    help="Rollout horizon for evaluation and tube construction. Defaults to --max_steps; "
                         "set it when --max_steps is shortened for training, so the rollouts still have "
                         "room to reach the goal.")

    # Reward function
    rl.add_argument("--goal_reward", type=float, default=None,
                    help="Reward for reaching the goal set (terminal).")
    rl.add_argument("--unsafe_penalty", type=float, default=None,
                    help="Reward for entering a critical region (terminal); should be negative.")
    rl.add_argument("--out_of_bounds_penalty", type=float, default=None,
                    help="Reward for leaving the state-space boundary (terminal); should be negative.")
    rl.add_argument("--distance_cost", type=float, nargs='+', default=None,
                    help="Gain on the Euclidean distance-to-goal cost applied on non-terminal steps: the reward "
                         "loses distance_cost * d, where d is the normalised distance from the state to the "
                         "goal set (0 inside it, 1 at the far corner). Either a single value, which scales "
                         "every state dimension, or one value per state dimension, e.g. --distance_cost 0.05 0.0 "
                         "to count position but not velocity. 0 disables it. Note that the terminal penalties "
                         "must stay larger than the cost of surviving without reaching the goal, "
                         "(per_step_cost + norm(distance_cost)) / (1 - gamma), otherwise ending the episode on "
                         "purpose becomes optimal.")
    rl.add_argument("--per_step_cost", type=float, default=None,
                    help="Cost subtracted from the reward on every non-terminal step. 0 disables it; x imposes a cost of x per step.")
    rl.add_argument("--proximity_penalty", type=float, default=None,
                    help="Penalty based on minimum distance to boundaries or obstacles over selected dimensions.")
    rl.add_argument("--proximity_dims", type=int, nargs='+', default=None,
                    help="Selected dimensions to compute minimum distance to boundaries or obstacles over (e.g. --proximity_dims 0 2)")
    rl.add_argument("--proximity_range", type=float, default=None,
                    help="Distance from the boundaries and obstacles (over --proximity_dims) within which the proximity "
                         "penalty applies: the reward loses proximity_penalty * max(1 - d / proximity_range, 0). "
                         "Default 1.")
    rl.add_argument("--separation_penalty", type=float, default=None,
                    help="Multi-agent benchmarks only: penalty per step for agents flying close to each other; the "
                         "reward loses separation_penalty * max(1 - d / separation_range, 0), with d the distance "
                         "between the positions of the two closest agents. Default 0 (off).")
    rl.add_argument("--separation_range", type=_positive_float, default=None,
                    help="Distance between agents below which the separation penalty applies (default 1).")
    rl.add_argument("--collision_distance", type=float, default=None,
                    help="Multi-agent benchmarks only, RL training only: a step that ends with two agents closer than "
                         "this (Euclidean distance of their positions) counts as a collision, gets collision_penalty "
                         "and ends the episode. The spec and the abstraction are unaffected. Default 0 (off).")
    rl.add_argument("--collision_penalty", type=float, default=None,
                    help="Reward of a training step that ends in a collision (see --collision_distance). Default -1.")

    # PPO hyperparameters
    rl.add_argument("--ent_coef", type=float, default=None,
                    help="PPO entropy coefficient. Increase (e.g. 0.005) to encourage exploration.")
    rl.add_argument("--learning_rate", type=float, default=None,
                    help="Adam learning rate for PPO.")
    rl.add_argument("--rl_batch_size", type=_positive_int, default=None,
                    help="Batch size for PPO updates across minibatches")
    rl.add_argument("--n_steps", type=_positive_int, default=None,
                    help="Number of steps to run for each environment per update in PPO")
    rl.add_argument("--n_envs", type=_positive_int, default=None,
                    help="Number of parallel vectorized environments in JAX (increase to use more CPU cores)")
    rl.add_argument("--subproc", action=argparse.BooleanOptionalAction, default=None)
    rl.add_argument("--finetune_steps", type=_nonnegative_int, default=None,
                    help="Number of training steps for fine-tuning the policy to stay within active states. Set to 0 to skip fine-tuning.")
    rl.add_argument("--pi_arch", type=_positive_int, nargs='+', default=None,
                    help="Hidden layer sizes for the policy (actor) network, e.g. --pi_arch 128 128.")
    rl.add_argument("--vf_arch", type=_positive_int, nargs='+', default=None,
                    help="Hidden layer sizes for the value function (critic) network, e.g. --vf_arch 256 256 256.")
    rl.add_argument("--update_epochs", type=_positive_int, default=None,
                    help="Number of PPO optimization epochs per rollout update batch.")
    rl.add_argument("--clip_eps", type=float, default=None,
                    help="PPO clipping parameter epsilon for policy and value function loss clipping.")
    rl.add_argument("--vf_coef", type=float, default=None,
                    help="Coefficient for value function loss in total PPO loss.")
    rl.add_argument("--max_grad_norm", type=float, default=None,
                    help="Maximum gradient norm for gradient clipping in PPO.")
    rl.add_argument("--gamma", type=float, default=None,
                    help="Discount factor for Generalized Advantage Estimation (GAE).")
    rl.add_argument("--gae_lambda", type=float, default=None,
                    help="Lambda parameter for Generalized Advantage Estimation (GAE).")
    rl.add_argument("--adam_eps", type=float, default=None,
                    help="Epsilon parameter for Adam optimizer.")

    # SAC hyperparameters
    rl.add_argument("--buffer_size", type=_positive_int, default=None,
                    help="Replay buffer capacity for SAC.")
    rl.add_argument("--sac_batch_size", type=_positive_int, default=None,
                    help="Minibatch size sampled from replay buffer for SAC updates.")
    rl.add_argument("--warmup_steps", type=_positive_int, default=None,
                    help="Number of exploratory steps before beginning SAC gradient updates.")
    rl.add_argument("--tau", type=float, default=None,
                    help="Polyak target smoothing coefficient for SAC.")

    # Tube around the RL rollouts
    rl.add_argument("--RL_actions_per_state", type=_positive_int, default=None,
                    help="The number of active actions to keep per state based on the RL policy's action preferences. "
                         "This is used to create a sparse abstraction focused on the most relevant actions for each state.")
    rl.add_argument("--tube_method", type=str, default=None, choices=["inflation", "smart"],
                    help="Method for creating the state-space tube around the policy's trajectories used for abstraction.")
    rl.add_argument("--smart_tube_rate", type=float, default=None,
                    help="Noise support rate used for reachability-guided (smart) tube expansion.")
    rl.add_argument("--inflation_rate", type=int, nargs='+', default=None,
                    help="Custom tube inflation rate offsets per dimension (symmetric or lower/upper bounds).")

    # Kinodynamic RRT (--rrt). The defaults are the settings of the paper's RRT experiment (experiments/ICLR_RRT.py).
    rrt = parser.add_argument_group("RRT", "Settings of the kinodynamic RRT that replaces RL with --rrt.")
    rrt.add_argument("--rrt_iterations", type=_positive_int, default=15000,
                     help="Number of RRT iterations (tree expansions).")
    rrt.add_argument("--rrt_step_horizon", type=_positive_int, default=1,
                     help="Number of steps simulated per tree edge, under one input held constant.")
    rrt.add_argument("--rrt_control_samples", type=_positive_int, default=16,
                     help="Number of discrete inputs sampled per iteration, each simulated from every candidate parent.")
    rrt.add_argument("--rrt_parent_candidates", type=_positive_int, default=16,
                     help="Number of tree nodes nearest to the sampled target that are tried as parent per iteration.")
    rrt.add_argument("--rrt_goal_bias", type=_probability, default=0.1,
                     help="Probability of sampling the target of an iteration in the goal set (else, in the state space).")
    rrt.add_argument("--rrt_time_weight", type=float, default=0.01,
                     help="Weight of the path length (in steps) in the score of a new edge, next to its distance to "
                          "the target.")
    rrt.add_argument("--rrt_tube_radius", type=_positive_int, nargs='+', default=[2],
                     help="Radius (in cells) of the tube around the planned path, which gives the active states: one "
                          "value, or one per state dimension.")
    rrt.add_argument("--rrt_clearance", type=_nonnegative_int, nargs='+', default=[2],
                     help="Margin (in cells) by which the planner enlarges the obstacles and shrinks the state space "
                          "(except in wrapping dimensions): one value, or one per state dimension.")

    # Parse arguments
    args = parser.parse_args(argv)

    # Canonicalize alias.
    if args.noise_distr == 'normal':
        args.noise_distr = 'gaussian'

    if args.solver == 'storm' and args.policy_iteration:
        warnings.warn(
            "solver='storm' does not support policy_iteration; Storm runs value iteration instead.",
            UserWarning,
            stacklevel=2,
        )

    if args.rrt and args.dense:
        raise ValueError("--rrt and --dense exclude each other: RRT finds the active states of a sparse partition.")

    if args.fix_num_states != None or args.fix_num_actions != None:
        if not args.dense:
            raise ValueError("Partitioning budgets (--fix_num_states or --fix_num_actions) can only be used with --dense mode.")

    return args

import copy
import csv
import datetime
import logging
import os
import pickle
import random
import time
from pathlib import Path
import jax
import numpy as np

import benchmarks
from core.abstraction.svmdp.forward_reachability import RectangularForward
from core.abstraction.svmdp.successor_ids import TiledGrid
from core.abstraction.svmdp.svmdp import SVMDP
from core.abstraction.svmdp.dynprog import SVMDP_DP, SVMDP_DP_finite
from core.options import DP_TIMEOUT_DEFAULT, parse_arguments
from core.abstraction.partition import DensePartition, SparsePartition
from core.jax_config import configure_jax
from core.specification import get_spec
from core.box import Box, as_boxes
from core.utils import configure_logging, add_file_handler, policy_to_inputs, save_values_per_step, initial_states_names
from core.rl import find_active

if __name__ == '__main__':
    args = parse_arguments()
    configure_logging(args.log_level)
    logger = logging.getLogger(__name__)

    configure_jax(args)

    random.seed(args.seed)
    np.random.seed(args.seed)

    # Set current working directory
    args.cwd = os.path.dirname(os.path.abspath(__file__))
    args.root_dir = Path(args.cwd)

    stamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out_dict = {}

    ckpt = {}
    if args.load_checkpoint:
        # --- Load SVMDP from checkpoint ---
        ckpt_path = Path(args.load_checkpoint)
        logger.info('Loading checkpoint from %s', ckpt_path)
        with open(ckpt_path, 'rb') as f:
            ckpt = pickle.load(f)
        model = ckpt['model']
        partition = ckpt['partition']
        svmdp = ckpt['svmdp']
        args.model = ckpt['args'].model
        out_dict.update(ckpt.get('out_dict', {}))

        run_output_dir = args.root_dir / args.output_root / f"{stamp}_{args.model}"
        run_output_dir.mkdir(parents=True, exist_ok=True)
        args.output_dir = run_output_dir
        add_file_handler(run_output_dir, stamp)
        logger.info('Run %s | model=%s (from checkpoint)', stamp, args.model)
        logger.info('Output directory: %s', run_output_dir)

        logger.info('\n=== SVMDP loaded from checkpoint: %s ===', ckpt_path)
    else:
        t = time.time()
        
        # --- Build SVMDP from scratch ---
        run_output_dir = args.root_dir / args.output_root / f"{stamp}_{args.model}"
        run_output_dir.mkdir(parents=True, exist_ok=True)
        args.output_dir = run_output_dir
        add_file_handler(run_output_dir, stamp)
        logger.info('Run %s | model=%s | noise=%s', stamp, args.model, args.noise_distr)
        logger.info('Output directory: %s', run_output_dir)

        logger.info('\n=== Generate SVMDP from scratch ===')
        logger.debug('Arguments: %s', vars(args))

        model = benchmarks.create_model(args)

        # DP sweep priority per partition state (aligned with active_states), from the RL rollouts.
        # None for --sweep_order random and for the dense partition.
        sweep_priority = None
        if args.dense:
            logger.info('Using DensePartition (RL exploration skipped).')
            partition = DensePartition(model=model)
        else:
            if args.rrt:
                # Kinodynamic RRT instead of RL (no rollouts, so the DP sweeps in random order)
                from core.rrt import find_active as find_active_rrt
                active_states, active_actions, rrt_metrics = find_active_rrt(model, args)
                out_dict.update(rrt_metrics)
                exploration = 'RRT'
            else:
                active_states, active_actions, _, sweep_priority = find_active(model, args=args, return_sweep_priority=True)
                exploration = 'RL'
            logger.info(f"Identified {len(active_states)} active states from {exploration} exploration.\n")

            out_dict[f'time_{exploration}'] = time.time() - t
            logger.info('<<< Generating model and running %s took %.3f sec. >>>\n', exploration,
                        out_dict[f'time_{exploration}'])
            t = time.time()

            # Create partition of the continuous state space into convex polytope
            partition = SparsePartition(model=model, active_states=active_states, active_actions=active_actions)

            # The active states are only needed to build the partition; free them before the large
            # forward-reachability arrays are allocated below. The action array lives on (without a copy)
            # as partition.regions['actions'].
            del active_states, active_actions

        raise SystemExit("stopped after RL")   # needs no import

        # Initial states: the partition cells that overlap x0 (for a single initial state, its cell)
        S0, S0_exist = partition.initial_states(model.x0)
        if not S0_exist:
            raise ValueError(f"Initial state(s) x0={model.x0} not (all) in the partition.")

        # Compute forward reachable sets: the merged successor intervals per dimension and the
        # probabilities of the successor boxes they compose.
        actions = RectangularForward(args=args, partition=partition, model=model)

        # All partition states have all actions enabled (rectangular partition),
        # so a single shared list of action ids describes every state.
        states = np.array(partition.regions['idxs'])
        A_id = list(range(actions.num_actions))

        svmdp = SVMDP(
            partition=partition,
            states=states,
            x0=model.x0,
            goal_regions=np.array(partition.goal['bools']),
            critical_regions=np.array(partition.critical['bools']),
            interval_lb=actions.interval_lb,
            interval_ub=actions.interval_ub,
            box_probs=actions.box_probs,
            slots=actions.slots,
            max_slice=actions.max_slice,
            union_span=actions.union_span,
            # The DP keeps the state values on this grid and reads the successor cells' values by position
            grid=TiledGrid(partition=partition, wrap=model.wrap),
            A_id=A_id,
            P_absorbing=model.noise.partition['remainder'],
        )

        del actions

        out_dict['time_abstraction'] = time.time() - t
        if isinstance(model.x0, Box) and model.x0.is_point:
            logger.info('Initial state x0=%s → state index %d\n', model.x0.lower, S0[0])
        else:
            logger.info('Initial states x0=%s → %d state indices\n', model.x0, len(S0))
        logger.info('<<< Generating SVMDP abstraction took %.3f sec. >>>\n', out_dict['time_abstraction'])

        out_dict['abstraction_states'] = len(svmdp.states)
        out_dict['abstraction_actions'] = len(svmdp.A_id)
        out_dict['abstraction_state-actions'] = len(svmdp.states) * len(svmdp.A_id)

    # %% Run dynamic programming on the SVMDP

    spec, horizon = get_spec(model)
    if args.load_checkpoint:
        V = ckpt['V']
        V_upper = ckpt.get('V_upper')  # Absent in checkpoints from before the upper bound was saved
        policy = ckpt['policy']
        values_s0 = ckpt.get('values_s0')
        logger.info('Loaded synthesized values and policy; skipping policy synthesis.')
    else:
        logger.info('=== SVMDP policy synthesis ===')
        t = time.time()
        with jax.default_device(args.rvi_device):
            if horizon is None:
                V, policy, V_upper, out_dict['dp_termination'] = SVMDP_DP(
                    args=args,
                    svmdp=svmdp,
                    s0=svmdp.s_init,
                    max_iterations=args.dp_max_iterations,
                    epsilon=args.epsilon,
                    sweep_priority=sweep_priority,
                    BATCH_SIZE=args.dp_batch_size,
                    policy_iteration=args.policy_iteration,
                    timeout=args.dp_timeout,
                )
                values_s0 = None
            else:
                # Backward induction; policy iteration, the sweep order, --satprob and --dp_timeout do not apply
                if args.dp_timeout != DP_TIMEOUT_DEFAULT:
                    logger.warning('--dp_timeout is ignored for a finite horizon: all %d steps of the dynamic program '
                                   'must run before the value in the initial state is known.', horizon)
                V, policy, values_s0 = SVMDP_DP_finite(
                    args=args,
                    svmdp=svmdp,
                    s0=svmdp.s_init,
                    horizon=horizon,
                    spec=spec,
                    BATCH_SIZE=args.dp_batch_size,
                )
                V_upper = V  # Backward induction computes the values exactly
                out_dict['dp_termination'] = 'horizon_reached'  # It always runs all steps

        out_dict['time_synthesis'] = time.time() - t
        logger.info('<<< SVMDP policy synthesis done (took %.3f sec.) >>>\n', out_dict['time_synthesis'])

    # The bounds for the initial states are the minima of their lower and of their upper bounds
    S0 = np.atleast_1d(svmdp.s_init)
    S0_name = initial_states_names(S0)[0]
    out_dict['optimal_value'] = float(V[S0].min())
    # The format of this line is parsed by the table scripts in experiment_logs*/
    logger.info('Value in initial state %s: %.6f', S0_name, V[S0].min())
    if V_upper is not None:
        out_dict['optimal_value_upper'] = float(V_upper[S0].min())
        logger.info('Upper bound in initial state %s: %.6f\n', S0_name, V_upper[S0].min())

    # %% Extract policy inputs (one row per time step for a finite horizon)

    if not args.load_checkpoint:
        policy_inputs = policy_to_inputs(partition, policy, getattr(args, 'floatprecision', np.float32))

    # %% Simulations and plots

    from core.validate.simulate import MonteCarloSim
    from core.plotting.traces import plot_traces
    from core.plotting.heatmap import heatmap

    if args.load_checkpoint:
        sim_results = ckpt['sim_results']
        logger.info('Loaded simulation traces; skipping Monte Carlo simulations.')
    elif not args.mc_simulations:
        sim_results = {'satprob': None, 'traces': {}}
        logger.info('Skipping Monte Carlo simulations (--no-mc_simulations).')
    else:
        sim = MonteCarloSim(model, partition, policy, policy_inputs, model.x0, verbose=False, iterations=1000,
                            sim_horizon=1000 if horizon is None else horizon, spec=spec, seed=args.seed)
        sim_results = sim.results
        del sim

    if sim_results['satprob'] is not None:
        out_dict['empirical_satprob'] = sim_results['satprob']
        logger.info('Empirical satisfaction probability: %s', sim_results['satprob'])

    # Save completed synthesis and validation before plotting, so plots can be regenerated
    # directly (and a plotting failure does not lose the expensive computation).
    if args.save_checkpoint:
        args_to_save = copy.copy(args)
        del args_to_save.rvi_device
        ckpt_path = args.output_dir / 'checkpoint.pkl'
        logger.info('Saving completed checkpoint to %s', ckpt_path)
        with open(ckpt_path, 'wb') as f:
            pickle.dump({
                'model': model, 'partition': partition, 'svmdp': svmdp,
                'args': args_to_save, 'V': np.asarray(V),
                'V_upper': None if V_upper is None else np.asarray(V_upper), 'policy': np.asarray(policy),
                'values_s0': values_s0, 'sim_results': sim_results, 'out_dict': out_dict,
            }, f, protocol=pickle.HIGHEST_PROTOCOL)
        logger.info('Checkpoint saved.\n')

    # Export the run to csv: its arguments, its initial states x0 (as [lower, upper]), and the metrics. A run from a
    # checkpoint lists the arguments of the run that made the checkpoint (they define its model and abstraction), with
    # its own output directory and checkpoint path.
    if args.load_checkpoint:
        run_args = {**vars(ckpt['args']), 'output_dir': args.output_dir, 'load_checkpoint': args.load_checkpoint}
    else:
        run_args = {k: v for k, v in vars(args).items() if k != 'rvi_device'}
    # x0 as [lower, upper], or for a union of boxes, as a list of them
    x0_bounds = [[box.lower.tolist(), box.upper.tolist()] for box in as_boxes(model.x0)]
    summary = {**run_args, 'x0': x0_bounds[0] if isinstance(model.x0, Box) else x0_bounds, **out_dict}
    csv_path = args.output_dir / 'summary.csv'
    with csv_path.open('w', newline='', encoding='utf-8') as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(['metric', 'value'])
        writer.writerows(summary.items())
    logger.info('Run summary saved to %s', csv_path)
    if values_s0 is not None:
        save_values_per_step(args.output_dir, values_s0)

    heatmap(
        args, stamp, idx_show=model.plot_dimensions,
        partition=partition, results=V, filename='heatmap_satprob',
        model=model,
    )
    if sim_results['traces']:
        plot_traces(
            args, stamp, model.plot_dimensions, partition, model,
            sim_results['traces'], line=False, num_traces=100, add_unsafe_box=False,
        )
        # Plots of the benchmark's own, such as an animation of the first trace
        model.plot_simulation(args, stamp, partition, sim_results['traces'])

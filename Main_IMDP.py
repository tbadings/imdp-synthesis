import datetime
import copy
import logging
import os
import pickle
import random
import time
from pathlib import Path
import jax
import numpy as np

import benchmarks
from core.abstraction.imdp.probability_intervals import compute_probability_intervals
from core.abstraction.imdp.forward_reachability import RectangularForward
from core.options import parse_arguments
from core.abstraction.partition import DensePartition, SparsePartition
from core.abstraction.imdp.imdp import IMDP
from core.abstraction.imdp.rvi_jax import RVI_JAX, RVI_JAX_finite
from core.abstraction.imdp.rvi_storm import RVI_STORM
from core.box import Box
from core.jax_config import configure_jax
from core.specification import get_spec, check_solver_support
from core.utils import configure_logging, add_file_handler, policy_to_inputs, save_values_per_step, initial_states_names
from core.rl import find_active

if __name__ == '__main__':
    args = parse_arguments()
    configure_logging(args.log_level)
    logger = logging.getLogger(__name__)

    configure_jax(args)

    random.seed(args.seed)
    np.random.seed(args.seed)
    args.jax_key = jax.random.PRNGKey(args.seed)

    # Set current working directory
    args.cwd = os.path.dirname(os.path.abspath(__file__))
    args.root_dir = Path(args.cwd)

    stamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    ckpt = {}
    if args.load_checkpoint:
        # --- Load IMDP from checkpoint ---
        ckpt_path = Path(args.load_checkpoint)
        logger.info('Loading checkpoint from %s', ckpt_path)
        with open(ckpt_path, 'rb') as f:
            ckpt = pickle.load(f)
        model = ckpt['model']
        # Checkpoints from before x0 became a Box hold the initial state as an array
        if not isinstance(model.x0, Box):
            model.x0 = Box.point(model.x0)
        partition = ckpt['partition']
        imdp = ckpt['imdp']
        args.model = ckpt['args'].model

        run_output_dir = args.root_dir / args.output_root / f"{stamp}_{args.model}"
        run_output_dir.mkdir(parents=True, exist_ok=True)
        args.output_dir = run_output_dir
        add_file_handler(run_output_dir, stamp)
        logger.info('Run %s | model=%s (from checkpoint)', stamp, args.model)
        logger.info('Output directory: %s', run_output_dir)

        logger.info('\n=== IMDP loaded from checkpoint: %s ===', ckpt_path)
    else:
        t = time.time()
        # --- Build IMDP from scratch ---
        run_output_dir = args.root_dir / args.output_root / f"{stamp}_{args.model}"
        run_output_dir.mkdir(parents=True, exist_ok=True)
        args.output_dir = run_output_dir
        add_file_handler(run_output_dir, stamp)
        logger.info('Run %s | model=%s | noise=%s | batch=%d', stamp, args.model, args.noise_distr, args.batch_size)
        logger.info('Output directory: %s', run_output_dir)

        logger.info('\n=== Generating IMDP from scratch ===')
        logger.debug('Arguments: %s', vars(args))

        # Define and parse model
        model = benchmarks.create_model(args)
        # Fail before building the abstraction if the solver backend does not support the specification
        check_solver_support(model, args)

        if args.dense:
            logger.info('Using DensePartition (RL exploration skipped).')
            partition = DensePartition(model=model)
        else:
            active_states, active_actions, _ = find_active(model, args=args)
            logger.info(f"Identified {len(active_states)} active states from RL exploration.\n")
            logger.info('<<< Generating model and running RL took %.3f sec. >>>\n', time.time() - t)
            t = time.time()

            # Create partition of the continuous state space into convex polytope
            partition = SparsePartition(model=model, active_states=active_states, active_actions=active_actions)
            del active_states, active_actions

        # Initial states: the partition cells that overlap x0 (for a single initial state, its cell)
        S0, S0_exist = partition.initial_states(model.x0)
        s_init_debug = S0[0]

        # Create actions based on forward reachable sets
        actions = RectangularForward(args=args, partition=partition, model=model)
        
        if not S0_exist:
            raise ValueError(f"Initial state(s) x0={model.x0} not (all) active cells in the partition.")
        
        # print(f"\n=== Forward reachable sets for initial state s0={s_init_debug} (x0={model.x0}) ===")
        # for a_idx in range(len(actions.id_to_input)):
        #     u = actions.id_to_input[a_idx]
        #     lb = actions.frs_lb[s_init_debug, a_idx]
        #     ub = actions.frs_ub[s_init_debug, a_idx]
        #     idx_lb = actions.frs_idx_lb[s_init_debug, a_idx]
        #     print(f"  action {a_idx:3d}: u={np.array(u)}  FRS=[{np.array(lb)}, {np.array(ub)}]  grid_idx_lb={np.array(idx_lb)}")
        # print("=== End forward reachable sets ===\n")

        if len(S0) == 1:
            logger.info('Initial state x0=%s maps to state index %d (exists in partition: %s)',
                        model.x0.lower, s_init_debug, S0_exist)
        else:
            logger.info('Initial states x0=%s map to %d state indices (all exist in partition: %s)',
                        model.x0, len(S0), S0_exist)
        P_full, S_id, A_id, P_absorbing = compute_probability_intervals(args=args,
                                                        model=model,
                                                        partition=partition,
                                                        actions=actions,
                                                        vectorized=True,
                                                        debug_state=s_init_debug if S0_exist else None)

        # --- Transition probability intervals for initial state (debug) ---
        # s0 = s_init_debug
        # enabled_action_ids = A_id.get(s0)
        # dbg_critical = np.array(partition.critical['bools'])
        # dbg_goal     = np.array(partition.goal['bools'])
        # absorbing_state  = int(np.max(partition.regions['idxs'])) + 1
        # actions_arr = np.asarray(partition.regions['actions'])
        # # Sparse partition: actions_arr[s, a]; rectangular: actions_arr[0, a]
        # state_row = s0 if actions_arr.shape[0] > 1 else 0
        # print(f"\n=== Transition intervals for s0={s0} ===")
        # if enabled_action_ids is None or len(enabled_action_ids) == 0:
        #     print(f"  No enabled actions for s0={s0}.")
        # else:
        #     for local_idx, global_aid in enumerate(enabled_action_ids):
        #         u = actions_arr[state_row, global_aid]
        #         probs    = P_full[s0][local_idx]      # shape [num_successors, 2]
        #         succ_ids = S_id[s0][local_idx]         # shape [num_successors]
        #         p_abs    = P_absorbing[s0][local_idx]  # shape [2]
        #         print(f"Action {global_aid} (u={np.array(u)}):")
        #         print(f"  state {absorbing_state}: P=[{p_abs[0]:.6f}, {p_abs[1]:.6f}]  [ABSORBING]")
        #         for k in range(len(probs)):
        #             if probs[k, 1] == 0:
        #                 continue
        #             sid = int(succ_ids[k])
        #             is_critical = bool(dbg_critical[sid]) if sid < len(dbg_critical) else False
        #             is_goal     = bool(dbg_goal[sid])     if sid < len(dbg_goal)     else False
        #             is_selfloop = (sid == s0)
        #             tag = "  [ABSORBING - critical]" if is_critical else ("  [ABSORBING - goal]" if is_goal else ("  [self-loop]" if is_selfloop else ""))
        #             print(f"  state {sid}: P=[{probs[k, 0]:.6f}, {probs[k, 1]:.6f}]{tag}")
        # print("=== End ===")

        # assert False
        # del actions        

        # cell = (7, 16, 7, 17, 7, 16)
        # state_id, exists = partition.grid_idx2state(cell)
        # print('cell', cell)
        # print('state_id', state_id)
        # print('exists', exists)
        # labels = A_id.get(state_id)
        # print('action_labels', labels)
        # if labels is not None:
        #     labels = np.asarray(labels, dtype=int)
        #     print('num_actions', len(labels))
        #     print('action_inputs')
        #     print(actions.id_to_input[labels])
        # print(P_full[14649][1], S_id[14649][1], A_id[14649][1], P_absorbing[14649][1])

        imdp = IMDP(partition=partition,
                    states=np.array(partition.regions['idxs']),
                    x0=model.x0,
                    goal_regions=np.array(partition.goal['bools']),
                    critical_regions=np.array(partition.critical['bools']),
                    P_full=P_full,
                    S_id=S_id,
                    A_id=A_id,
                    P_absorbing=P_absorbing)

        logger.info('<<< Generating abstraction took %.3f sec. >>>', (time.time() - t))

    # %% Run dynamic programming to compute optimal policy

    spec, horizon = get_spec(model)
    values_s0 = None
    if args.load_checkpoint:
        V = ckpt['V']
        policy = ckpt['policy']
        values_s0 = ckpt.get('values_s0')
        logger.info('Loaded synthesized values and policy; skipping policy synthesis.')
    else:
        logger.info('\n=== IMDP policy synthesis (solver=%s) ===', args.solver)
        if horizon is not None:
            # Backward induction (Storm is rejected for a finite horizon by check_solver_support)
            t = time.time()
            with jax.default_device(args.rvi_device):
                V, policy, values_s0 = RVI_JAX_finite(
                    args=args,
                    imdp=imdp,
                    s0=imdp.s_init,
                    horizon=horizon,
                    spec=spec,
                )
            logger.info('Finite-horizon robust DP with JAX took %.3f sec.', (time.time() - t))
        elif args.solver == 'jax':
            t = time.time()
            with jax.default_device(args.rvi_device):
                V, policy = RVI_JAX(
                    args=args,
                    imdp=imdp,
                    s0=imdp.s_init,
                    max_iterations=10000,
                    epsilon=1e-6,
                    RND_SWEEPS=True,
                    BATCH_SIZE=10000,
                    policy_iteration=args.policy_iteration,
                )
            logger.info('RVI with JAX (random-batched asynchronous) took %.3f sec.', (time.time() - t))
        else:
            t = time.time()
            V, policy = RVI_STORM(
                args=args,
                imdp=imdp,
            )
            logger.info('RVI with Storm took %.3f sec.', (time.time() - t))

    # Extract policy inputs (excluding the final IMDP state, which is absorbing and has no actions; one row
    # per time step for a finite horizon)
    if not args.load_checkpoint:
        policy_inputs = policy_to_inputs(partition, policy, getattr(args, "floatprecision", np.float32))

    # The bound for the initial states is the minimum of their values
    S0 = np.atleast_1d(imdp.s_init)
    logger.info('=== IMDP value in initial state %s: %s ===', initial_states_names(S0)[0], V[S0].min())

    # %% Simulations and plot

    from core.validate.simulate import MonteCarloSim
    from core.plotting.traces import plot_traces
    from core.plotting.heatmap import heatmap

    if args.load_checkpoint:
        sim_results = ckpt['sim_results']
        logger.info('Loaded simulation traces; skipping Monte Carlo simulations.')
    else:
        sim = MonteCarloSim(model, partition, policy, policy_inputs, model.x0, verbose=False, iterations=1000,
                            sim_horizon=1000 if horizon is None else horizon, spec=spec)
        sim_results = sim.results
        del sim

    logger.info('Empirical satisfaction probability: %s', sim_results['satprob'])
    if values_s0 is not None:
        save_values_per_step(args.output_dir, values_s0)

    # Save completed synthesis and validation before plotting, so plots can be regenerated
    # directly (and a plotting failure does not lose the expensive computation).
    if args.save_checkpoint:
        args_to_save = copy.copy(args)
        del args_to_save.rvi_device
        del args_to_save.jax_key
        ckpt_path = args.output_dir / 'checkpoint.pkl'
        logger.info('Saving completed checkpoint to %s', ckpt_path)
        with open(ckpt_path, 'wb') as f:
            pickle.dump({
                'model': model, 'partition': partition, 'imdp': imdp,
                'args': args_to_save, 'V': np.asarray(V), 'policy': np.asarray(policy),
                'values_s0': values_s0, 'sim_results': sim_results,
            }, f, protocol=pickle.HIGHEST_PROTOCOL)
        logger.info('Checkpoint saved.\n')

    plot_traces(args, stamp, model.plot_dimensions, partition, model, sim_results['traces'], line=False, num_traces=100, add_unsafe_box=False,)
    heatmap(args, stamp, idx_show=model.plot_dimensions, partition=partition, results=V, filename="heatmap_satprob", model=model)

    # Plots of the benchmark's own, such as an animation of the first trace
    if sim_results['traces']:
        model.plot_simulation(args, stamp, partition, sim_results['traces'])

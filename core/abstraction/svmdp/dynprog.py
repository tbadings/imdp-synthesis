import logging
from functools import partial, wraps
import numpy as np
from tqdm import tqdm
import jax
import jax.numpy as jnp
import time
import argparse
from typing import Optional, Tuple, Union

from core.abstraction.svmdp.svmdp import SVMDP
from core.specification import initial_values
from core.utils import initial_states_names

logger = logging.getLogger(__name__)

# XLA:CPU hands the minima to a YNNPACK fusion, which keeps the V gather from fusing into them: every batch
# then writes out and reads back all values of its union boxes. Without it the DP is ~3x faster.
_COMPILER_OPTIONS = {'xla_cpu_experimental_ynn_fusion_type': ''}


def _value_dtype(args):
    '''Float type of the values of the dynamic program: float64 with --dp_float64, else args.floatprecision.'''
    return np.float64 if getattr(args, 'dp_float64', False) else args.floatprecision


def _dp_precision(dp):
    '''
    Run a dynamic program in the precision that args.dp_float64 asks for. With it, 64-bit JAX types are enabled for the
    duration of the call only (without them, JAX would truncate the float64 values to float32), so the rest of the run
    stays 32-bit. The successor arrays of the abstraction stay float32; the backups cast their probabilities to the
    float type of the values, which is exact.
    '''
    @wraps(dp)
    def wrapper(args, *a, **k):
        if not getattr(args, 'dp_float64', False):
            return dp(args, *a, **k)
        with jax.enable_x64(True):
            return dp(args, *a, **k)
    return wrapper


def _interval_minima(values, starts, lengths, axis, width):
    """
    Minima of `values` over intervals of cells along one axis.

    :param values: Array whose `axis` holds the cells of the union of the intervals (padded at the end by
        repeating its last cell)
    :param starts: First cell of every interval, relative to the union (int array, shape [m])
    :param lengths: Number of cells of every interval (int array, shape [m]), at most `width`
    :param axis: Axis to reduce (static)
    :param width: Largest interval length (static)
    :return: `values` with `axis` replaced by the minima over the m intervals
    """
    x = jnp.moveaxis(values, axis, -1)
    # Running minima: windows[j][..., u] is the minimum over the cells u, ..., u + j
    windows = [x]
    for j in range(1, width):
        shifted = jnp.concatenate([x[..., j:], jnp.repeat(x[..., -1:], j, axis=-1)], axis=-1)
        windows.append(jnp.minimum(windows[-1], shifted))
    minima = jnp.stack(windows, axis=-2)[..., lengths - 1, starts]
    return jnp.moveaxis(minima, -1, axis)


def _robust_backups(grid, slots, union_span, max_span):
    """
    Robust Bellman backups of a batch of states, reading the successor values from V.

    The successor boxes of a state-action pair are all combinations of one successor interval per dimension.
    V is read once over the union box of the intervals; the minimum over every successor box then follows by
    reducing one dimension at a time to the minima over its intervals, so the boxes are never formed. The
    robust value is the boxes' probability-weighted sum of these minima.

    :param grid: TiledGrid on which V is kept
    :param slots: Number of successor intervals per dimension (tuple of D ints)
    :param union_span: Static span of the union box per dimension (tuple of D ints)
    :param max_span: Largest interval span per dimension (tuple of D ints)
    :return: Tuple (improve, evaluate) of functions over a batch of states, both called as
        f(lb, ub, probs, V, directory). improve maximizes over the actions and returns (values, actions);
        evaluate takes the inputs of one action per state and returns the values.

        improve takes V of shape [size] (one value function) or [size, K] (K value functions side by side,
        e.g. the lower and upper bound, backed up together); its values then have shape [B, K], and the actions
        maximize the first column. Reading the K values of a cell with one gather is what makes backing them up
        together cheaper than one by one. evaluate takes V of shape [size, K] and backs up its first column only.
    """
    D = len(slots)
    bounds = np.cumsum((0,) + tuple(slots))
    # Dimensions with a single interval (no noise) reduce to a plain minimum; reduce them first
    order = sorted(range(D), key=lambda d: slots[d] > 1)

    def robust_value(values, starts, lengths, probs):
        '''Probability-weighted sum of the minima over the successor boxes, from the values of the union box.'''
        minima = values
        for d in order:
            if slots[d] == 1:
                minima = jnp.min(minima, axis=d, keepdims=True)
            else:
                minima = _interval_minima(minima, starts[d], lengths[d], d, max_span[d])

        # Boxes with an unused slot have probability 0. The probabilities are summed in the float type of the values.
        return jnp.clip(probs.astype(minima.dtype) @ minima.reshape(-1), 0.0, 1.0)

    def value(lb, ub, probs, V, directory, column=None):
        '''
        Robust value of one state-action pair (lb, ub: [sum(slots)]; probs: [prod(slots)]), for every column
        of V (shape [K]) if V has shape [size, K], else a scalar. With column, V must have shape [size, K] and
        only that column is backed up.
        '''
        lb, ub = lb.astype(jnp.int32), ub.astype(jnp.int32)
        cols, starts, lengths = [], [], []
        for d in range(D):
            lb_d, ub_d = lb[bounds[d]:bounds[d + 1]], ub[bounds[d]:bounds[d + 1]]
            # The intervals are ascending (unused slots repeat the last one), so their union is
            # [lb_d[0], ub_d[-1]]; its cells are padded to the static span by repeating the last one
            cols.append(jnp.minimum(jnp.arange(union_span[d]) + lb_d[0], ub_d[-1]))
            starts.append(lb_d - lb_d[0])
            lengths.append(ub_d - lb_d + 1)

        positions = grid.positions(cols, directory)
        if column is not None:
            return robust_value(V[positions, column], starts, lengths, probs)
        if V.ndim == 1:
            return robust_value(V[positions], starts, lengths, probs)
        # One gather reads all K values of every cell: [*union_span, K]
        return jax.vmap(robust_value, in_axes=(-1, None, None, None))(V[positions], starts, lengths, probs)

    def improvement(lb, ub, probs, V, directory):
        values = jax.vmap(value, in_axes=(0, 0, 0, None, None))(lb, ub, probs, V, directory)
        return jnp.max(values, axis=0), jnp.argmax(values if V.ndim == 1 else values[:, 0])

    improve = jax.vmap(improvement, in_axes=(0, 0, 0, None, None))
    evaluate = jax.vmap(partial(value, column=0), in_axes=(0, 0, 0, None, None))

    return improve, evaluate


def _batch_updates(grid, slots, union_span, max_span):
    """
    Batched policy improvement and evaluation that write the batch's new values into V, in place.

    Later batches read the values that earlier batches wrote (Gauss-Seidel across batches), which speeds up
    the convergence of the unbounded-horizon DP. See _robust_backups for the parameters.

    The values are kept as one array W of shape [size, 2]: the lower bound (column 0) and the upper bound
    (column 1) of every cell side by side, so a single gather reads both.

    :return: Tuple (improve_batch, evaluate_batch) of jitted functions that donate their input value grid W.
        improve_batch backs up both bounds and returns (W, actions), with the actions maximizing the lower bound;
        evaluate_batch backs up the lower bound only, under the given actions (backing up the upper bound under
        a fixed policy could take it below the optimal value)
    """
    improve, evaluate = _robust_backups(grid, slots, union_span, max_span)

    # Donating the value grid lets XLA write each batch's values in place.
    @partial(jax.jit, donate_argnums=(0,), compiler_options=_COMPILER_OPTIONS)
    def improve_batch(W, directory, pos, lb, ub, probs):
        values, actions = improve(lb, ub, probs, W, directory)
        return W.at[pos].set(values), actions

    @partial(jax.jit, donate_argnums=(0,), compiler_options=_COMPILER_OPTIONS)
    def evaluate_batch(W, directory, pos, lb, ub, probs):
        return W.at[pos, 0].set(evaluate(lb, ub, probs, W, directory))

    return improve_batch, evaluate_batch


def _batch_updates_synchronous(grid, slots, union_span, max_span):
    """
    Batched policy improvement that reads the values of the previous step and writes into a separate array.

    Used by the finite-horizon DP: every batch reads V_prev only, so one sweep over all batches is exactly
    one Bellman step. See _robust_backups for the parameters.

    :return: Jitted function improve_batch(V_next, V_prev, directory, pos, lb, ub, probs) -> (V_next,
        actions); V_next is donated (callers must not use it after passing it in), V_prev is only read
    """
    improve, _ = _robust_backups(grid, slots, union_span, max_span)

    @partial(jax.jit, donate_argnums=(0,), compiler_options=_COMPILER_OPTIONS)
    def improve_batch(V_next, V_prev, directory, pos, lb, ub, probs):
        values, actions = improve(lb, ub, probs, V_prev, directory)
        return V_next.at[pos].set(values), actions

    return improve_batch


@jax.jit
def _read(V, pos):
    return V[pos]


@jax.jit
def _read_lower(W, pos):
    return W[pos, 0]


@jax.jit
def _initial_bounds(W, pos_s0):
    """
    Read the lower bound, upper bound and gap together, for the outer stopping check and the progress bar. Over
    several initial states, the bounds on their minimum value are the minima of their lower and of their upper bounds.
    """
    lower = jnp.min(W[pos_s0, 0])
    upper = jnp.min(W[pos_s0, 1])
    return jnp.stack((lower, upper, upper - lower))


@jax.jit
def _initial_value(W, pos_s0):
    """Lower bound on the minimum value over the initial states."""
    return jnp.min(W[pos_s0, 0])


@_dp_precision
def SVMDP_DP(
    args: argparse.Namespace,
    svmdp: SVMDP,
    s0: Union[int, np.ndarray],
    max_iterations: int = 1000,
    epsilon: float = 1e-6,
    sweep_priority: Optional[np.ndarray] = None,
    BATCH_SIZE: int = 1000,
    policy_iteration: bool = False,
    max_eval_it: int = 50,
    timeout: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, str]:

    """
    Robust value iteration for set-valued MDPs.

    States are updated in batches, Gauss-Seidel across batches and Jacobi within a batch. During the DP the
    values are kept on the tiled grid of the partition (svmdp.grid), where every cell outside the partition
    (the absorbing state) reads 0.

    :param args: Argument namespace. With args.dp_float64, the values are float64 (see _dp_precision).
    :param svmdp: Instance of SVMDP class. Its successor arrays are released when the DP returns.
    :param s0: Initial state(s), shape [K]. The DP tracks and stops on the minimum of their values.
    :param max_iterations: Maximum number of iterations
    :param epsilon: Stop when the upper and lower bounds on the minimum value over s0 differ by less than this
        tolerance
    :param sweep_priority: Optional per-state priority (e.g. steps-to-goal along the RL rollouts); states are
        swept in ascending priority, with ties in random order. Without it, the order is random.
    :param BATCH_SIZE: Batch size for state updates
    :param policy_iteration: Whether to use policy iteration instead of value iteration
    :param max_eval_it: Maximum number of evaluation iterations
    :param timeout: Optional time limit in seconds, counted from the call. It is checked before each improvement
        sweep, so the DP can overrun it by up to one iteration; it then stops with the bounds reached so far.
    :return: Tuple of (values, policy_labels, values_upper, termination): the lower bounds on the state values,
        policy_labels[s] the global action ID chosen for state s (or -1), the upper bounds on the state values, and
        why the DP stopped: 'converged' (gap below epsilon), 'threshold_reached' (lower bound reached args.satprob),
        'timeout' or 'max_iterations'. The upper bounds are only tight when it converged.
    """

    start_time = time.time()
    deadline = None if timeout is None else start_time + timeout
    grid = svmdp.grid

    # Count the total number of actions. A_id is a single shared list of action ids:
    # every state has the same actions enabled.
    num_actions = len(svmdp.A_id)

    if policy_iteration:
        logger.info('(Algorithm: robust policy iteration)')
    else:
        logger.info('(Algorithm: robust value iteration)')

    logger.info('- Number of states: %d', len(svmdp.states))
    logger.info('- Total number of choices: %d (total number of state-action pairs)', len(svmdp.states) * num_actions)
    logger.info('- Max number of actions per state: %d', num_actions)
    logger.info('- Batch size for dynamic programming over states: %d', BATCH_SIZE)
    logger.info('- Precision of the values: %s', np.dtype(_value_dtype(args)).name)
    logger.info(f'- Successor intervals per dimension: {svmdp.slots} -> {int(np.prod(svmdp.slots))} boxes per '
                f'state-action, read over a union box of {svmdp.union_span} = {int(np.prod(svmdp.union_span))} cells')

    #####

    logger.info('- Set states to update...')
    # Goal and critical (unsafe) states keep their values (1 and 0); all other states are updated
    skip_mask = svmdp.critical_regions | svmdp.goal_regions
    states_to_update = svmdp.states[~skip_mask]
    states_not_to_update = svmdp.states[skip_mask]
    logger.info(f'  (Active states in initial mask: {len(states_to_update)})')

    # Initialize value function (on the tiled grid) and policy
    V_grid = np.zeros(grid.size, dtype=_value_dtype(args))
    V_grid[grid.state_pos[svmdp.goal_regions]] = 1.0
    V = jnp.array(V_grid)
    del V_grid

    policy = np.zeros(svmdp.nr_states, dtype=np.int32)
    policy[states_not_to_update] = -1  # Mark states that we do not update with a special action index (e.g., -1)

    # Sweep order: random, or by sweep priority (states nearest the goal first, so one Gauss-Seidel sweep
    # carries value back along the RL rollouts); the stable sort keeps the random order among equal priorities.
    perm = np.random.permutation(len(states_to_update))
    if sweep_priority is not None:
        perm = perm[np.argsort(sweep_priority[states_to_update[perm]], kind='stable')]
    logger.info('- State sweep order: %s', 'by sweep priority' if sweep_priority is not None else 'random')
    states_to_update = states_to_update[perm]

    # Batches in sweep order. Within a batch the order does not matter (Jacobi), so its states are sorted,
    # which speeds up reading their rows of the successor arrays. The rows are read from svmdp at every
    # improvement sweep, so the multi-GB successor arrays are held only once.
    state_batches = [np.sort(states_to_update[i:i + BATCH_SIZE]) for i in range(0, len(states_to_update), BATCH_SIZE)]
    pos_batches = [jnp.asarray(grid.state_pos[sb]) for sb in state_batches]
    pos_update = jnp.asarray(grid.state_pos[states_to_update])
    # Lower bound (column 0) and upper bound (column 1) side by side. The upper bound starts at 1 for the
    # states to update; goal cells stay 1, unsafe and outside cells stay 0.
    W = jnp.stack([V, V.at[pos_update].set(1.0)], axis=-1)
    del V
    s0 = np.atleast_1d(s0)
    s0_name, v_s0_name = initial_states_names(s0)
    pos_s0 = jnp.asarray(grid.state_pos[s0])
    directory = grid.directory

    improve_batch, evaluate_batch = _batch_updates(grid, svmdp.slots, svmdp.union_span, svmdp.max_slice)

    def improvement_sweep(W):
        '''Back up both bounds over all actions and select the policy from the lower bound.'''
        actions = []
        for sb, pos in zip(state_batches, pos_batches):
            W, a = improve_batch(W, directory, pos, svmdp.interval_lb[sb], svmdp.interval_ub[sb], svmdp.box_probs[sb])
            actions.append(a)
        for sb, a in zip(state_batches, jax.device_get(actions)):
            policy[sb] = np.asarray(a, dtype=np.int32)
        return W

    logger.info(f'- SVMDP defined (took {time.time() - start_time:.3f}s)')
    start_time = time.time()

    def timeout_message(iteration):
        '''Why the DP stops, if the timeout is reached before the improvement sweep of this iteration.'''
        if deadline is None or time.time() < deadline:
            return None
        return (f'Timeout of {timeout:g}s reached after {iteration} improvement sweeps; stopping with the bounds '
                f'reached so far')

    satprob = args.satprob
    Vs = _read_lower(W, pos_update)  # Lower bounds of the updated states, for the convergence checks
    # Why the DP stopped (returned), and the message that says so (logged after the progress bar is closed)
    termination = 'max_iterations'
    stop_message = (f'Stopped at max_iterations={max_iterations} before reaching satprob={satprob} or a gap below '
                    f'epsilon={epsilon}')
    pbar = tqdm(desc='Iteration', total=None, unit='it', dynamic_ncols=True, leave=True)
    if not policy_iteration:
        # Value iteration
        for iteration in range(max_iterations):
            pbar.update(1)
            v_s0, v_s0_upper, gap = _initial_bounds(W, pos_s0).tolist()
            pbar.set_postfix({v_s0_name: f'[{v_s0:.8f}, {v_s0_upper:.8f}]', 'v_avg': f'{float(jnp.mean(Vs)):.8f}',
                              'gap': f'{gap:.8f}'})

            if (message := timeout_message(iteration)) is not None:
                termination, stop_message = 'timeout', message
                break

            # Policy evaluation + improvement (later batches see earlier updates)
            W = improvement_sweep(W)
            Vs = _read_lower(W, pos_update)

            v_s0, _, gap = _initial_bounds(W, pos_s0).tolist()
            if v_s0 >= satprob:
                termination = 'threshold_reached'
                stop_message = f'Threshold reached: {v_s0_name}={v_s0:.8f} >= {satprob} after {iteration + 1} iterations'
                break

            # Check convergence
            if gap < epsilon:
                termination = 'converged'
                stop_message = f'Converged after {iteration + 1} iterations (gap at s0: {gap:.2e} < epsilon={epsilon})'
                break

    else:

        # eval_batches holds the policy-selected successor inputs per batch; eval_policy_state[s] records which
        # action is currently reflected for state s, so only the rows whose policy changed are re-gathered.
        eval_batches = [None] * len(state_batches)
        eval_policy_state = np.empty(svmdp.nr_states, dtype=np.int32)

        # Policy iteration
        for iteration in range(max_iterations):

            pbar.update(1)

            # Policy evaluation. The policy is fixed throughout, so gather the policy-selected action's inputs
            # once here, rather than on every inner sweep.
            i = 1
            for bi, sb in enumerate(state_batches):
                sel = policy[sb]
                if eval_batches[bi] is None:
                    eval_batches[bi] = [svmdp.interval_lb[sb, sel], svmdp.interval_ub[sb, sel], svmdp.box_probs[sb, sel]]
                else:
                    changed = np.flatnonzero(sel != eval_policy_state[sb])
                    if changed.size:
                        rows, acts = sb[changed], sel[changed]
                        ev_lb, ev_ub, ev_p = eval_batches[bi]
                        ev_lb[changed] = svmdp.interval_lb[rows, acts]
                        ev_ub[changed] = svmdp.interval_ub[rows, acts]
                        ev_p[changed] = svmdp.box_probs[rows, acts]
                eval_policy_state[sb] = sel

            while True:
                # The gap (upper minus lower bound at s0) is what the DP stops on
                v_s0, v_s0_upper, gap = _initial_bounds(W, pos_s0).tolist()
                postfix_dict = {
                    'eval_it': f'{i}',
                    v_s0_name: f'[{v_s0:.8f}, {v_s0_upper:.8f}]',
                    'v_avg': f'{float(jnp.mean(Vs)):.8f}',
                    'gap': f'{gap:.8f}',
                }

                pbar.set_postfix(postfix_dict)

                # Policy evaluation only (later batches see earlier updates)
                Vs_old = Vs
                for pos, (ev_lb, ev_ub, ev_p) in zip(pos_batches, eval_batches):
                    W = evaluate_batch(W, directory, pos, ev_lb, ev_ub, ev_p)
                Vs = _read_lower(W, pos_update)

                delta = float(jnp.max(jnp.abs(Vs - Vs_old), initial=0.0))
                if delta < max(epsilon / 100, 1e-6) or i >= max_eval_it:
                    break

                i += 1

            if (message := timeout_message(iteration)) is not None:
                termination, stop_message = 'timeout', message
                break

            # Policy improvement (backs up both bounds)
            W = improvement_sweep(W)
            Vs = _read_lower(W, pos_update)

            v_s0, _, gap = _initial_bounds(W, pos_s0).tolist()
            if v_s0 >= satprob:
                termination = 'threshold_reached'
                stop_message = f'Threshold reached: {v_s0_name}={v_s0:.8f} >= {satprob} after {iteration + 1} iterations'
                break

            if gap < epsilon:
                termination = 'converged'
                stop_message = f'Converged after {iteration + 1} iterations (gap at s0: {gap:.2e} < epsilon={epsilon})'
                break

    pbar.close()
    # Both bounds are monotone over the sweeps (the lower bound rises from below, the upper bound falls from 1),
    # so on a timeout the current values are the best bounds reached so far
    if termination in ('timeout', 'max_iterations'):
        logger.warning(stop_message)
    else:
        logger.info(stop_message)

    # Values of the partition states, and of the absorbing state (0)
    values = np.zeros(svmdp.nr_states, dtype=_value_dtype(args))
    values_upper = np.zeros(svmdp.nr_states, dtype=_value_dtype(args))
    W_states = np.asarray(_read(W, jnp.asarray(grid.state_pos)))
    values[:-1], values_upper[:-1] = W_states[:, 0], W_states[:, 1]
    del W_states
    logger.info('Bounds at %s: lower=%.8f, upper=%.8f', s0_name, values[s0].min(), values_upper[s0].min())

    # The successor arrays are not used after the DP; release them (they are also left out of checkpoints)
    svmdp.interval_lb = svmdp.interval_ub = svmdp.box_probs = None

    # Extract policy inputs from policy. A_id is the shared list of action ids, so the
    # chosen action index maps directly through it (identity when A_id == range(num_actions)).
    A_id_arr = np.asarray(svmdp.A_id)
    policy_labels = np.full_like(policy, fill_value=-1)
    valid = policy != -1
    policy_labels[valid] = A_id_arr[policy[valid]]

    logger.info(f'- Policy synthesis finished (took {time.time() - start_time:.3f}s)\n')

    return values, policy_labels, values_upper, termination


@_dp_precision
def SVMDP_DP_finite(
    args: argparse.Namespace,
    svmdp: SVMDP,
    s0: Union[int, np.ndarray],
    horizon: int,
    spec: str,
    BATCH_SIZE: int = 1000,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Robust dynamic programming over a finite horizon (backward induction) for set-valued MDPs.

    Step k computes the values with k steps remaining, V_k, from V_{k-1}. Every step reads V_{k-1} only
    (two value arrays are swapped after each step), so V_k is exactly the k-step value. The in-place
    updates of SVMDP_DP would instead carry value over several steps within one sweep, which overstates the
    k-step value. Goal states (reach-avoid) keep value 1, critical states and cells outside the partition
    value 0; V_0 is given by core.specification.initial_values.

    :param args: Argument namespace. With args.dp_float64, the values are float64 (see _dp_precision).
    :param svmdp: Instance of SVMDP class. Its successor arrays are released when the DP returns.
    :param s0: Initial state(s), shape [K], whose minimum value is tracked over the steps
    :param horizon: Number of steps N
    :param spec: 'reach_avoid' or 'safety'
    :param BATCH_SIZE: Batch size for state updates
    :return: Tuple (values, policy_labels, values_s0):
        - values: V_N for every state (the absorbing state, last, is 0), shape [nr_states]
        - policy_labels: policy_labels[t, s] is the action ID chosen at time t = 0, ..., N-1 in state s, or
          -1 for states with a fixed value, shape [N, nr_states]
        - values_s0: min V_k(s0) over the initial states, for k = 0, ..., N, shape [N + 1]
    """

    start_time = time.time()
    grid = svmdp.grid
    num_actions = len(svmdp.A_id)

    logger.info('(Algorithm: finite-horizon robust dynamic programming; spec=%s, horizon=%d)', spec, horizon)
    logger.info('- Number of states: %d', len(svmdp.states))
    logger.info('- Total number of choices: %d (total number of state-action pairs)', len(svmdp.states) * num_actions)
    logger.info('- Max number of actions per state: %d', num_actions)
    logger.info('- Batch size for dynamic programming over states: %d', BATCH_SIZE)
    logger.info('- Precision of the values: %s', np.dtype(_value_dtype(args)).name)

    # Values with zero steps remaining. Every partition state has all actions enabled, so no state is
    # left without an action.
    V0_states, fixed = initial_values(svmdp.goal_regions, svmdp.critical_regions, spec)
    states_to_update = np.sort(svmdp.states[~fixed])
    logger.info('- States to update per step: %d (fixed: %d)', len(states_to_update), int(np.sum(fixed)))

    # Two value arrays on the tiled grid; cells outside the partition (the absorbing state) read 0. Fixed
    # states keep their value in both, and every other state is overwritten at every step.
    V_grid = np.zeros(grid.size, dtype=_value_dtype(args))
    V_grid[grid.state_pos] = V0_states
    V_prev = jnp.array(V_grid)
    V_next = jnp.array(V_grid)
    del V_grid

    policy = np.full((horizon, svmdp.nr_states), -1, dtype=np.int32)

    state_batches = [states_to_update[i:i + BATCH_SIZE] for i in range(0, len(states_to_update), BATCH_SIZE)]
    pos_batches = [jnp.asarray(grid.state_pos[sb]) for sb in state_batches]
    pos_s0 = jnp.asarray(grid.state_pos[np.atleast_1d(s0)])
    directory = grid.directory

    improve_batch = _batch_updates_synchronous(grid, svmdp.slots, svmdp.union_span, svmdp.max_slice)

    values_s0 = [float(jnp.min(V_prev[pos_s0]))]
    for k in tqdm(range(1, horizon + 1), desc='Step', unit='step', dynamic_ncols=True, leave=True):
        actions = []
        for sb, pos in zip(state_batches, pos_batches):
            V_next, a = improve_batch(V_next, V_prev, directory, pos,
                                      svmdp.interval_lb[sb], svmdp.interval_ub[sb], svmdp.box_probs[sb])
            actions.append(a)

        # The actions maximizing V_k are taken at time t = N - k
        for sb, a in zip(state_batches, jax.device_get(actions)):
            policy[horizon - k, sb] = np.asarray(a, dtype=np.int32)

        V_prev, V_next = V_next, V_prev
        values_s0.append(float(jnp.min(V_prev[pos_s0])))
        logger.debug('- Step %d/%d: V_%d(s0) = %.6f', k, horizon, k, values_s0[-1])

    # Values of the partition states, and of the absorbing state (0)
    values = np.zeros(svmdp.nr_states, dtype=_value_dtype(args))
    values[:-1] = np.asarray(_read(V_prev, jnp.asarray(grid.state_pos)))

    # The successor arrays are not used after the DP; release them (they are also left out of checkpoints)
    svmdp.interval_lb = svmdp.interval_ub = svmdp.box_probs = None

    A_id_arr = np.asarray(svmdp.A_id)
    policy_labels = np.full_like(policy, fill_value=-1)
    valid = policy != -1
    policy_labels[valid] = A_id_arr[policy[valid]]

    logger.info('- V_k(s0) for k = 0..%d: %s', horizon, np.array2string(np.array(values_s0), precision=4))
    logger.info(f'- Policy synthesis finished (took {time.time() - start_time:.3f}s)\n')

    return values, policy_labels, np.array(values_s0)

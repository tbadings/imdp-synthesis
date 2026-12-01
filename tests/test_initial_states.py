'''
Tests for the initial states x0 of a benchmark: a Box (a single initial state with Box.point, or a set of initial
states), or a list of Boxes (their union).

Checks the cells taken as initial states (the cells that overlap x0; for a point, the cell x2state finds), the
benchmark check of x0, the start states of the Monte Carlo simulations and of the RL rollouts, the stopping check
of the SVMDP dynamic program over several initial states, and the x0 boxes of the Q4 benchmarks. Run from the
repository root with: python -m pytest tests
'''

import jax
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest

import benchmarks
from benchmarks.affine import AffineDynamics
from core.abstraction.partition import (DensePartition, IndexedActions, SparsePartition, box2grid_idxs,
                                        boxes2grid_idxs, grid_bounds)
from core.abstraction.svmdp.dynprog import _initial_value_and_gap
from core.box import Box
from core.plotting.utils import plot_initial_states
from core.options import parse_arguments
from core.rl.config import RLConfig
from core.rl.env import BenchmarkEnv
from core.utils import initial_states_names, policy_to_inputs
from core.validate.simulate import MonteCarloSim


class GridModel(AffineDynamics):
    '''2D model on an 8 x 6 grid over [-4, 4] x [-2, 2]: cells of width 1 x 2/3.'''

    def __init__(self, args, x0):
        AffineDynamics.__init__(self, args, A=[[1, 0.5], [0, 0.9]], B=[[0.125], [0.5]], q=[0, 0],
                                gaussian=dict(variance=[0.05, 0.05], cells=[5, 5]))
        self.plot_dimensions = [0, 1]
        self.state_space = Box([-4.0, -2.0], [4.0, 2.0], names=self.state_variables)
        self.state_grid = [8, 6]
        self.input_space, self.input_grid = Box([-1.0], [1.0]), [3]
        self.goal = [Box([2.0, -2.0], [4.0, 2.0])]
        self.critical = []
        self.x0 = x0


def grid_model(x0):
    model = GridModel(parse_arguments(['--model', 'none', '--dense']), x0)
    model.check()
    return model


@pytest.fixture(scope='module')
def partition():
    return DensePartition(model=grid_model(Box.point([0.5, 0.0])))


def cells(partition, box):
    return {tuple(c) for c in box2grid_idxs(box, partition.boundary_lb, partition.boundary_ub, partition.number_per_dim)}


def test_box_point():
    box = Box.point([1.0, -2.0], names=['a', 'b'])
    assert box.is_point and box.names == ('a', 'b')
    np.testing.assert_array_equal(box.lower, [1.0, -2.0])
    np.testing.assert_array_equal(box.upper, [1.0, -2.0])
    assert not Box([0.0, 0.0], [1.0, 0.0]).is_point


@pytest.mark.parametrize('x', [[0.5, 0.1], [-4.0, -2.0], [1.0, 0.0], [-3.0, 2 / 3], [3.999, 1.999]])
def test_point_is_the_cell_x2state_finds(partition, x):
    '''A point gives one initial state, the one x2state gives; also on grid lines (then the cell above).'''
    S0, exists = partition.initial_states(Box.point(x))
    assert exists and S0.tolist() == [partition.x2state(np.array(x))[0]]


def test_box_with_edges_on_grid_lines(partition):
    '''A box overlaps exactly the cells between its edges, also when float round-off moves an edge off a line.'''
    expected = {(1, 2), (2, 2), (1, 3), (2, 3)}
    assert cells(partition, Box([-3.0, -2 / 3], [-1.0, 2 / 3])) == expected
    assert cells(partition, Box([-3.0 + 1e-9, -2 / 3 - 1e-9], [-1.0 - 1e-9, 2 / 3 + 1e-9])) == expected
    # Overlapping a cell by more than the round-off tolerance includes it
    assert (0, 2) in cells(partition, Box([-3.01, -2 / 3], [-1.0, 2 / 3]))


def test_box_with_zero_width_in_one_dimension(partition):
    '''A dimension without width gives the cell that contains the coordinate (on a grid line, the cell above).'''
    assert cells(partition, Box([-3.0, 0.0], [-1.0, 0.0])) == {(1, 3), (2, 3)}
    assert cells(partition, Box([-2.5, -1.0], [-2.5, 1.0])) == {(1, 1), (1, 2), (1, 3), (1, 4)}


def test_box_in_sparse_partition_reports_missing_cells():
    model = grid_model(Box([-3.0, -2 / 3], [-1.0, 2 / 3]))
    all_cells = np.array([[i, j] for i in range(8) for j in range(6)])
    keep = ~np.all(all_cells == [2, 3], axis=1)
    actions = IndexedActions(np.zeros((int(keep.sum()), 1), dtype=np.uint8), np.zeros((1, 1), dtype=np.float32))
    partition = SparsePartition(model=model, active_states=all_cells[keep], active_actions=actions)
    S0, exists = partition.initial_states(model.x0)
    assert not exists and len(S0) == 4 and np.sum(S0 == partition.size) == 1


def test_check_requires_a_box_in_the_state_space():
    with pytest.raises(ValueError, match='must be a Box'):
        grid_model(np.array([0.5, 0.0]))
    with pytest.raises(ValueError, match='must be a Box'):
        grid_model(Box.point([0.5, 0.0, 0.0]))
    with pytest.raises(ValueError, match='must lie in the state space'):
        grid_model(Box([3.5, 0.0], [4.5, 1.0]))
    # A union of boxes: a non-empty list of Boxes, each in the state space
    grid_model([Box.point([0.5, 0.0]), Box([-3.0, -2 / 3], [-1.0, 2 / 3])])
    with pytest.raises(ValueError, match='must be a Box'):
        grid_model([])
    with pytest.raises(ValueError, match='must be a Box'):
        grid_model([Box.point([0.5, 0.0]), np.array([1.0, 0.0])])
    with pytest.raises(ValueError, match='must lie in the state space'):
        grid_model([Box.point([0.5, 0.0]), Box([3.5, 0.0], [4.5, 1.0])])


def test_simulation_starts(partition):
    sim = MonteCarloSim.__new__(MonteCarloSim)
    sim.partition, sim.iterations, sim.random_initial_state = partition, 500, False
    sim.model, sim.rng = grid_model(Box.point([0.5, 0.0])), np.random.default_rng(0)

    # A single initial state: every run starts in it, in the cell x2state finds
    x, s0 = sim.initial_states(Box.point([1.0, 2 / 3]))
    assert np.all(x == [1.0, 2 / 3]) and np.all(s0 == partition.x2state(np.array([1.0, 2 / 3]))[0])

    # A set: uniform in the box, each run in the cell of its start
    box = Box([-3.0, -2 / 3], [-1.0, 2 / 3])
    x, s0 = sim.initial_states(box)
    assert np.all((x >= box.lower) & (x <= box.upper))
    assert s0.tolist() == [partition.x2state(xm)[0] for xm in x]
    assert set(s0.tolist()) == set(partition.initial_states(box)[0].tolist())


def test_rl_reset_region():
    '''RL rollouts start in the cells that overlap x0, widened by reset_margin of a cell on each side.'''
    cfg = RLConfig(reset_margin=0.1)
    env = BenchmarkEnv(grid_model(Box.point([0.5, 0.0])), cfg)
    width = np.array([1.0, 2 / 3])
    np.testing.assert_allclose(env.reset_low, [[0.0, 0.0] - 0.1 * width], rtol=0, atol=1e-6)
    np.testing.assert_allclose(env.reset_high, [[1.0, 2 / 3] + 0.1 * width], rtol=0, atol=1e-6)

    env = BenchmarkEnv(grid_model(Box([-3.0, -2 / 3], [-1.0, 2 / 3])), cfg)
    np.testing.assert_allclose(env.reset_low, [[-3.0, -2 / 3] - 0.1 * width], rtol=0, atol=1e-6)
    np.testing.assert_allclose(env.reset_high, [[-1.0, 2 / 3] + 0.1 * width], rtol=0, atol=1e-6)


def test_dp_stops_on_the_minimum_over_the_initial_states():
    # Lower and upper bound per grid position
    W = np.array([[0.2, 0.5], [0.7, 0.9], [0.4, 0.6]], dtype=np.float32)
    np.testing.assert_allclose(_initial_value_and_gap(W, np.array([1])), [0.7, 0.2], atol=1e-6)
    # The bounds on the minimum value are the minimum lower and the minimum upper bound
    np.testing.assert_allclose(_initial_value_and_gap(W, np.array([0, 2])), [0.2, 0.3], atol=1e-6)
    assert initial_states_names(np.array([7])) == ('s0=7', 'v[7]')
    assert initial_states_names(np.array([7, 8])) == ('min(S0)', 'min v[S0]')


@pytest.mark.parametrize('name, scaled', [('Dubins4D_x0set', (0, 1)), ('Quadcopter2D_x0set', (0, 2))])
@pytest.mark.parametrize('k', [0, 3])
def test_q4_benchmarks(name, scaled, k):
    '''The x0 box spans 2k+1 cells in the scaled dimensions and 5 cells in the others, centered in a cell.'''
    model = benchmarks.create_model(parse_arguments(['--model', name, '--dense', '--x0_set_size', str(k)]))
    x0_cells = box2grid_idxs(model.x0, *grid_bounds(model))
    span = x0_cells.max(axis=0) - x0_cells.min(axis=0) + 1
    assert span.tolist() == [2 * k + 1 if d in scaled else 5 for d in range(4)]
    assert len(x0_cells) == np.prod(span)


# Unions of boxes: two boxes on the 8 x 6 grid (cells of width 1 x 2/3), the second one overlapping cell (2, 3) of the
# first one
UNION = [Box([-3.0, -2 / 3], [-1.0, 2 / 3]), Box([-2.0, 0.0], [1.0, 2 / 3])]
UNION_CELLS = {(1, 2), (2, 2), (1, 3), (2, 3), (3, 3), (4, 3)}


def test_union_cells(partition):
    '''The initial states of a union are the cells of its boxes, each once; a single box keeps its own order.'''
    lb, ub, n = partition.boundary_lb, partition.boundary_ub, partition.number_per_dim
    idxs = boxes2grid_idxs(UNION, lb, ub, n)
    assert len(idxs) == len(UNION_CELLS) and {tuple(c) for c in idxs} == UNION_CELLS
    np.testing.assert_array_equal(boxes2grid_idxs(UNION[0], lb, ub, n), box2grid_idxs(UNION[0], lb, ub, n))
    S0, exists = partition.initial_states(UNION)
    assert exists and sorted(S0.tolist()) == sorted(partition.grid_idx2state(c)[0] for c in UNION_CELLS)


def test_union_in_sparse_partition_reports_missing_cells():
    model = grid_model(UNION)
    all_cells = np.array([[i, j] for i in range(8) for j in range(6)])
    keep = ~np.all(all_cells == [4, 3], axis=1)   # A cell of the second box only
    actions = IndexedActions(np.zeros((int(keep.sum()), 1), dtype=np.uint8), np.zeros((1, 1), dtype=np.float32))
    partition = SparsePartition(model=model, active_states=all_cells[keep], active_actions=actions)
    S0, exists = partition.initial_states(model.x0)
    assert not exists and len(S0) == len(UNION_CELLS) and np.sum(S0 == partition.size) == 1


def test_union_simulation_starts(partition):
    '''Each run starts in one of the boxes, with probability proportional to its volume, in the cell of its start.'''
    sim = MonteCarloSim.__new__(MonteCarloSim)
    sim.partition, sim.iterations, sim.random_initial_state = partition, 3000, False
    sim.model, sim.rng = grid_model(UNION), np.random.default_rng(0)
    x, s0 = sim.initial_states(UNION)
    inside = np.array([[np.all((xm >= b.lower) & (xm <= b.upper)) for b in UNION] for xm in x])
    assert np.all(inside.any(axis=1))
    # Volumes 8/3 and 2 with an overlap of 2/3: as the boxes are taken in proportion to their volumes, the starts
    # outside the overlap are in the ratio (8/3 - 2/3) : (2 - 2/3) = 1.5
    ratio = np.mean(inside[:, 0] & ~inside[:, 1]) / np.mean(~inside[:, 0] & inside[:, 1])
    assert abs(ratio - 1.5) < 0.25   # About 4 standard deviations at 3000 runs
    assert s0.tolist() == [partition.x2state(xm)[0] for xm in x]



def test_simulation_draws_depend_on_its_seed_only(partition):
    '''
    The noise and the initial states of a simulation come from its own generator: the same seed gives the same runs,
    whatever the state of NumPy's global random generator (from which the DP draws its sweep order before).
    '''
    model = grid_model(UNION)
    policy = np.zeros(partition.size + 1, dtype=np.int32)

    def simulate(seed, global_seed):
        np.random.seed(global_seed)
        sim = MonteCarloSim(model, partition, policy, policy_to_inputs(partition, policy), UNION, iterations=200,
                            sim_horizon=20, verbose=False, seed=seed)
        return sim.noise, np.stack([sim.results['traces'][m]['x'][0] for m in range(200)])

    noise, x0 = simulate(seed=1, global_seed=0)
    noise_global, x0_global = simulate(seed=1, global_seed=7)
    np.testing.assert_array_equal(noise, noise_global)
    np.testing.assert_array_equal(x0, x0_global)
    noise_other, x0_other = simulate(seed=2, global_seed=0)
    assert not np.array_equal(noise, noise_other) and not np.array_equal(x0, x0_other)

def test_union_rl_reset_regions():
    '''One start region per box; the rollouts take a box uniformly at random.'''
    env = BenchmarkEnv(grid_model(UNION), RLConfig(reset_margin=0.0))
    np.testing.assert_allclose(env.reset_low, [[-3.0, -2 / 3], [-2.0, 0.0]], rtol=0, atol=1e-6)
    np.testing.assert_allclose(env.reset_high, [[-1.0, 2 / 3], [1.0, 2 / 3]], rtol=0, atol=1e-6)

    def start(rng):
        low, high, rng = env.reset_region(rng)
        return jax.random.uniform(rng, (2,), minval=low, maxval=high)

    x = np.asarray(jax.vmap(start)(jax.random.split(jax.random.PRNGKey(0), 2000)))
    in_box = np.array([[np.all((xm >= b.lower - 1e-6) & (xm <= b.upper + 1e-6)) for b in UNION] for xm in x])
    assert np.all(in_box.any(axis=1))
    only_first, only_second = np.mean(in_box[:, 0] & ~in_box[:, 1]), np.mean(~in_box[:, 0] & in_box[:, 1])
    assert only_first > 0.3 and only_second > 0.3


def test_union_plot():
    matplotlib.use('Agg')
    fig, ax = plt.subplots()
    patch = plot_initial_states(ax, grid_model(UNION), [0, 1])
    assert len(ax.patches) == 2 and patch.get_label() == 'Initial states'
    assert plot_initial_states(ax, grid_model(Box.point([0.5, 0.0])), [0, 1]) is None
    plt.close(fig)

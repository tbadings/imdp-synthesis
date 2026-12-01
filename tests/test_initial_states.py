'''
Tests for the initial states x0 of a benchmark, a Box: a single initial state (Box.point) or a set of initial states.

Checks the cells taken as initial states (the cells that overlap x0; for a point, the cell x2state finds), the
benchmark check of x0, the start states of the Monte Carlo simulations and of the RL rollouts, the stopping check
of the SVMDP dynamic program over several initial states, and the x0 boxes of the Q4 benchmarks. Run from the
repository root with: python -m pytest tests
'''

import numpy as np
import pytest

import benchmarks
from benchmarks.affine import AffineDynamics
from core.abstraction.partition import (DensePartition, IndexedActions, SparsePartition, box2grid_idxs,
                                        grid_bounds)
from core.abstraction.svmdp.dynprog import _initial_value_and_gap
from core.box import Box
from core.options import parse_arguments
from core.rl.config import RLConfig
from core.rl.env import BenchmarkEnv
from core.utils import initial_states_names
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


def test_simulation_starts(partition):
    sim = MonteCarloSim.__new__(MonteCarloSim)
    sim.partition, sim.iterations, sim.random_initial_state = partition, 500, False
    sim.model = grid_model(Box.point([0.5, 0.0]))

    # A single initial state: every run starts in it, in the cell x2state finds
    x, s0 = sim.initial_states(Box.point([1.0, 2 / 3]))
    assert np.all(x == [1.0, 2 / 3]) and np.all(s0 == partition.x2state(np.array([1.0, 2 / 3]))[0])

    # A set: uniform in the box, each run in the cell of its start
    np.random.seed(0)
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
    np.testing.assert_allclose(env.reset_low, [0.0, 0.0] - 0.1 * width, rtol=0, atol=1e-6)
    np.testing.assert_allclose(env.reset_high, [1.0, 2 / 3] + 0.1 * width, rtol=0, atol=1e-6)

    env = BenchmarkEnv(grid_model(Box([-3.0, -2 / 3], [-1.0, 2 / 3])), cfg)
    np.testing.assert_allclose(env.reset_low, [-3.0, -2 / 3] - 0.1 * width, rtol=0, atol=1e-6)
    np.testing.assert_allclose(env.reset_high, [-1.0, 2 / 3] + 0.1 * width, rtol=0, atol=1e-6)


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

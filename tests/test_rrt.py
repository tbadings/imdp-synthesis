'''
Tests for the kinodynamic RRT that can replace RL (core/rrt.py, Main_SVMDP.py --rrt): the tube around a path against a
brute-force computation (with and without a wrapping dimension), and the planner on a small double integrator
(determinism, the planned path against the dynamics and the specification, the tube, and the partition built from it).
Run from the repository root with: python -m pytest tests
'''

from itertools import product

import matplotlib

matplotlib.use('Agg')

import numpy as np
import pytest

from benchmarks.affine import AffineDynamics
from core.abstraction.partition import IndexedActions, SparsePartition, boxes2grid_idxs, grid_bounds, input_grid_points
from core.box import Box
from core.options import parse_arguments
from core.rrt import build_tube, find_active


class TubeModel(AffineDynamics):
    '''3D model on a 20 x 12 x 10 grid over [0, 10] x [-3, 3] x [-pi, pi]; with wrap, the last dimension wraps around.'''

    def __init__(self, args, wrap):
        AffineDynamics.__init__(self, args, A=np.eye(3), B=np.eye(3)[:, :1], q=np.zeros(3),
                                gaussian=dict(variance=[0.01, 0.01, 0.01], cells=[1, 1, 1]))
        self.wrapped = ('x3',) if wrap else ()
        self.plot_dimensions = [0, 1]
        self.state_space = Box([0.0, -3.0, -np.pi], [10.0, 3.0, np.pi], names=self.state_variables)
        self.state_grid = [20, 12, 10]
        self.input_space, self.input_grid = Box([-1.0], [1.0]), [3]
        # Initial states away from the path, so the tube must add their cells
        self.x0 = Box([8.0, 2.0, 0.0], [8.6, 2.4, 0.3])


class PlannerModel(AffineDynamics):
    '''
    Double integrator on [-4, 4] x [-2, 2] (32 x 16 cells): reach position >= 2.5 from (-3, 0), without passing
    positions [-1, 1] at velocity >= 1, and without leaving the velocity bounds.
    '''

    def __init__(self, args):
        AffineDynamics.__init__(self, args, A=[[1, 0.5], [0, 0.9]], B=[[0.125], [0.5]], q=[0, 0],
                                gaussian=dict(variance=[0.01, 0.01], cells=[5, 5]))
        self.plot_dimensions = [0, 1]
        self.state_space = Box([-4.0, -2.0], [4.0, 2.0], names=self.state_variables)
        self.state_grid = [32, 16]
        self.input_space, self.input_grid = Box([-1.0], [1.0]), [5]
        self.goal = [self.state_space.restrict(x1=(2.5, 4.0))]
        self.critical = [self.state_space.restrict(x1=(-1.0, 1.0), x2=(1.0, 2.0))]
        self.x0 = Box.point([-3.0, 0.0])


def brute_force_distance(path, model, radius):
    '''
    Per grid cell (in lexicographic order), the distance from the path to the cell, in units of the radius (a cell is
    in the tube iff this is at most 1), by sampling every segment densely.
    '''
    low, high, counts = (np.asarray(a, dtype=float) for a in grid_bounds(model))
    counts = counts.astype(int)
    wrap = np.asarray(model.wrap)
    grid = (path - low) / (high - low) * counts
    cells = np.stack(np.meshgrid(*[np.arange(c) for c in counts], indexing='ij'), axis=-1).reshape(-1, model.n)
    shifts = list(product(*[(-c, 0, c) if w else (0,) for c, w in zip(counts, wrap)]))
    t = np.linspace(0, 1, 1001)[:, None]
    distance = np.full(len(cells), np.inf)
    for a, b in zip(grid, np.vstack([grid[1:], grid[-1:]])):
        points = a + t * np.where(wrap, (b - a + counts / 2) % counts - counts / 2, b - a)
        for shift in shifts:
            lo = cells + np.asarray(shift)
            gap = np.maximum(np.maximum(lo[:, None] - points[None], points[None] - (lo[:, None] + 1)), 0) / radius
            distance = np.minimum(distance, np.sqrt((gap ** 2).sum(-1).min(-1)))
    return cells, distance


@pytest.mark.parametrize('wrap', [False, True])
@pytest.mark.parametrize('radius', [[1, 1, 1], [2, 1, 3]])
def test_tube_matches_brute_force(wrap, radius):
    model = TubeModel(parse_arguments(['--model', 'none']), wrap)
    model.check()
    # Starts near the lower bound of the first dimension; crosses the seam of the third dimension (+-pi)
    path = np.array([[0.2, 0.0, 2.5], [2.0, 0.5, 3.0], [3.0, 1.0, -3.0], [4.0, 0.5, -2.4], [4.3, -1.0, -2.0]])
    radius = np.asarray(radius, dtype=float)

    tube = {tuple(c) for c in build_tube(path, model, radius)}
    cells, distance = brute_force_distance(path, model, radius)
    x0_cells = {tuple(c) for c in boxes2grid_idxs(model.x0, *grid_bounds(model))}
    inside = {tuple(c) for c in cells[distance <= 1 - 1e-2]} | x0_cells
    outside = {tuple(c) for c in cells[distance >= 1 + 1e-2]} - x0_cells

    assert x0_cells.isdisjoint({tuple(c) for c in cells[distance <= 1 + 1e-2]}), 'x0 should be away from the path'
    assert inside <= tube, f'{len(inside - tube)} cells near the path are missing from the tube'
    assert tube.isdisjoint(outside), f'{len(tube & outside)} cells far from the path are in the tube'


def rrt_args(tmp_path, *extra):
    args = parse_arguments(['--model', 'none', '--rrt', '--rrt_iterations', '300', '--rrt_tube_radius', '1',
                            '--rrt_clearance', '1', *extra])
    args.output_dir = tmp_path
    return args


@pytest.fixture(scope='module')
def planned(tmp_path_factory):
    '''The planner run twice with the same seed (each with its own output folder).'''
    model = PlannerModel(parse_arguments(['--model', 'none']))
    model.check()
    runs = []
    for i in range(2):
        out = tmp_path_factory.mktemp(f'rrt{i}')
        active, actions, metrics = find_active(model, rrt_args(out))
        runs.append(dict(out=out, active=active, actions=actions, metrics=metrics,
                         reference=dict(np.load(out / 'rrt_reference.npz'))))
    return model, runs


def test_planner_is_deterministic(planned):
    _, (first, second) = planned
    assert np.array_equal(first['active'], second['active'])
    for key in ('states', 'controls', 'noise'):
        assert np.array_equal(first['reference'][key], second['reference'][key])


def test_planned_path(planned):
    model, (run, _) = planned
    states, controls, noise = (run['reference'][key] for key in ('states', 'controls', 'noise'))
    assert len(states) == len(controls) + 1 == run['metrics']['planner_path_steps'] + 1
    np.testing.assert_array_equal(states[0], model.x0.lower.astype(np.float32))
    # The path follows the dynamics under its inputs (discrete inputs of the abstraction) and noise
    assert set(controls.ravel()) <= set(input_grid_points(model)[0])
    for k in range(len(controls)):
        np.testing.assert_allclose(states[k + 1], model.step(states[k], controls[k], noise[k]), rtol=0, atol=1e-6)

    # Every state of the path is in the state space and in a tube cell that is not critical, the last in a goal cell
    partition = SparsePartition(model=model, active_states=run['active'], active_actions=run['actions'])
    ids = []
    for x in states:
        s, exists = partition.x2state(x)
        assert exists, f'path state {x} is not in the tube'
        ids.append(s)
    assert not np.any(np.asarray(partition.critical['bools'])[ids])
    assert np.asarray(partition.goal['bools'])[ids[-1]]
    assert not np.any(np.asarray(partition.goal['bools'])[ids[:-1]]), 'the path should stop at the goal'
    assert partition.initial_states(model.x0)[1]


def test_planner_outputs(planned):
    model, (run, _) = planned
    active, actions = run['active'], run['actions']
    # All discrete inputs in every state of the tube
    table = np.array(list(product(*input_grid_points(model))), dtype=np.float32)
    assert isinstance(actions, IndexedActions) and actions.shape == (len(active), len(table), model.p)
    assert np.array_equal(actions[:], np.broadcast_to(table, actions.shape))
    assert run['metrics']['tube_states'] == len(active) == len(np.unique(active, axis=0))
    assert (run['out'] / 'rrt_tree.pdf').exists() and (run['out'] / 'rrt_tree.npz').exists()


def test_rrt_options(tmp_path):
    with pytest.raises(ValueError, match='--rrt and --dense'):
        parse_arguments(['--model', 'none', '--rrt', '--dense'])
    model = PlannerModel(parse_arguments(['--model', 'none']))
    with pytest.raises(ValueError, match='--rrt_tube_radius'):
        find_active(model, rrt_args(tmp_path, '--rrt_tube_radius', '1', '2', '3'))
    # The defaults are the settings of the paper's RRT experiment
    args = parse_arguments(['--model', 'none'])
    assert (args.rrt, args.rrt_iterations, args.rrt_step_horizon, args.rrt_control_samples, args.rrt_parent_candidates,
            args.rrt_goal_bias, args.rrt_time_weight, args.rrt_clearance) == (False, 15000, 1, 16, 16, 0.1, 0.01, [2])

'''
Checks of the logRASM benchmarks (experiment Q3) that need no abstraction: every benchmark builds, its initial states
are the cells documented below and neither goal nor unsafe, and its successor bounds (step_set) contain the successors
of sampled states; for CollisionAvoidance, also on every cell near the obstacles and every input.
'''

import itertools

import jax
import numpy as np
import pytest

from benchmarks import create_model
from benchmarks.lograsm import LOGRASM_BENCHMARKS
from core.abstraction.partition import DensePartition, input_grid_points
from core.box import as_boxes
from core.jax_config import configure_jax
from core.options import parse_arguments


def build(name):
    args = parse_arguments(['--model', name, '--dense'])
    configure_jax(args)
    return create_model(args)


# Number of initial cells: the cells that overlap the initial boxes (worked out by hand from the grids)
INITIAL_CELLS = {
    'CollisionAvoidance': 2 * 3 * 30,        # Two boxes of 3 x 30 cells
    'TripleIntegrator': 2 * 3 * 3 * 10,      # Two boxes of 3 x 3 x 10 cells
    'PlanarRobot': 5 * 5 * 6,
    'Drone4D_logRASM': 6 * 4 * 6 * 2,
}


@pytest.mark.parametrize('name', sorted(LOGRASM_BENCHMARKS))
def test_initial_states(name):
    model = build(name)
    partition = DensePartition(model=model)
    S0, exists = partition.initial_states(model.x0)
    assert exists and len(S0) == INITIAL_CELLS[name]
    assert not np.any(np.asarray(partition.goal['bools'])[S0]), f'{name}: an initial cell is in the goal'
    assert not np.any(np.asarray(partition.critical['bools'])[S0]), f'{name}: an initial cell is unsafe'

    # The cells whose interior meets an initial box, as the CAV_benchmarks branch selected them
    lb, ub = np.asarray(partition.regions['lower_bounds']), np.asarray(partition.regions['upper_bounds'])
    meets = np.zeros(len(lb), dtype=bool)
    for box in as_boxes(model.x0):
        meets |= np.all((lb < box.upper - 1e-7) & (ub > box.lower + 1e-7), axis=1)
    assert set(S0.tolist()) == set(np.asarray(partition.regions['idxs'])[meets].tolist())


@pytest.mark.parametrize('name', sorted(LOGRASM_BENCHMARKS))
def test_step_set_contains_successors(name):
    '''The bounds of sampled grid cells and inputs contain the noise-free successors of points in the cell.'''
    model = build(name)
    rng = np.random.default_rng(0)
    lower = model.state_space.lower
    width = model.state_space.width / np.asarray(model.state_grid)
    u_grid = input_grid_points(model)
    step = jax.jit(jax.vmap(model.step, in_axes=(0, None, None)))
    for _ in range(200):
        box_lb = lower + rng.integers(0, model.state_grid) * width
        u = np.array([rng.choice(g) for g in u_grid])
        next_lb, next_ub = (np.asarray(v) for v in model.step_set(box_lb, box_lb + width, u, u))
        successors = np.asarray(step(box_lb + rng.random((64, model.n)) * width, u, np.zeros(model.n)))
        tol = 1e-5 * (1 + np.abs(successors))
        assert np.all(successors >= next_lb - tol) and np.all(successors <= next_ub + tol), \
            f'{name}: a successor lies outside the bounds of box [{box_lb}, {box_lb + width}] under input {u}'


def test_collision_avoidance_bounds_near_obstacles():
    '''
    Around the obstacles the successor is not monotone in the state; the bounds contain the successors of a 21 x 21
    grid of points in every cell within 0.4 of an obstacle center, under every input. This includes the cell where
    bounds from the corners and center alone (as on the CAV_benchmarks branch) miss a successor by 0.005.
    '''
    model = build('CollisionAvoidance')
    width = model.state_space.width / np.asarray(model.state_grid)
    grid = np.stack(np.meshgrid(np.linspace(0, 1, 21), np.linspace(0, 1, 21)), axis=-1).reshape(-1, 2)
    step = jax.jit(jax.vmap(model.step, in_axes=(0, None, None)))
    inputs = [np.array(u) for u in itertools.product(*input_grid_points(model))]

    # The cell and input of that miss: the successor of (-0.2748, -0.88) has x' = 0.125 > 0.12
    box_lb, u = np.array([-0.28, -0.92]), np.array([1.0, -1.0])
    next_lb, next_ub = (np.asarray(v) for v in model.step_set(box_lb, box_lb + width, u, u))
    successor = np.asarray(model.step(np.array([-0.2748, -0.88]), u, np.zeros(2)))
    assert successor[0] > 0.12 and np.all(successor >= next_lb) and np.all(successor <= next_ub)

    centers = model.centers
    for i, j in itertools.product(range(model.state_grid[0]), range(model.state_grid[1])):
        box_lb = model.state_space.lower + np.array([i, j]) * width
        if np.min(np.linalg.norm(box_lb + width / 2 - centers, axis=1)) > 0.4:
            continue
        points = box_lb + grid * width
        for u in inputs:
            next_lb, next_ub = (np.asarray(v) for v in model.step_set(box_lb, box_lb + width, u, u))
            successors = np.asarray(step(points, u, np.zeros(2)))
            assert np.all(successors >= next_lb - 1e-6) and np.all(successors <= next_ub + 1e-6), \
                f'CollisionAvoidance: a successor lies outside the bounds of cell {box_lb} under input {u}'

'''
Collision avoidance from the logRASM benchmarks: a point s in [-1, 1]^2 moves by its input u in [-1, 1]^2, while two
obstacles push it away within a radius of 0.3 around their centers c1 = (0, 1) and c2 = (0, -1):

    s' = s + 0.2 (r2 (2 u r1 + (1 - r1) f1) + (1 - r2) f2) + w,   r_i = clip(|s - c_i| / 0.3, 0, 1),

with the pushes f1 = (0, 1) and f2 = (0, -1), and Gaussian noise w of standard deviation 0.05. The target is
[-0.2, 0.2]^2, the unsafe sets are [-0.3, 0.3] x [0.7, 1] and [-0.3, 0.3] x [-1, -0.7], and the initial states are the
union of [-1, -0.9] x [-0.6, 0.6] and [0.9, 1] x [-0.6, 0.6].

The successor bounds use interval arithmetic on 8 x 8 sub-boxes of a box. The CAV_benchmarks branch evaluated the dynamics only at the corners and
the center of a box, which is not sound: where a radius-0.3 circle crosses a box, the successor is not monotone in the
state, and its extremes can lie on an edge of the box (a successor 0.005 outside those bounds, on cells of width 0.04).
'''

import jax
import jax.numpy as jnp
import numpy as np

from benchmarks.archcomp.common import stack
from benchmarks.base import Benchmark
from benchmarks.dynamics import setmath
from core.box import Box
from core.rl.config import RLConfig


class CollisionAvoidance(Benchmark):
    '''Collision avoidance with two repelling obstacles, on 50 x 50 cells with 7 x 7 inputs.'''

    centers = np.array([[0.0, 1.0], [0.0, -1.0]])   # Obstacle centers c1, c2 (they push along +y and -y)
    radius = 0.3
    step_size = 0.2
    subdivisions = 8   # The successor bounds of a box are the hull of those of its 8 x 8 sub-boxes

    def __init__(self, args):
        self.state_variables = ['x', 'y']
        self.plot_dimensions = [0, 1]
        halfwidth = np.array([0.05, 0.05])
        self.set_noise(args, gaussian=dict(variance=halfwidth ** 2, cells=[10, 10]),
                       triangular=dict(halfwidth=halfwidth, cells=[10, 10]))

        self.state_space = Box([-1.0, -1.0], [1.0, 1.0], names=self.state_variables)
        self.state_grid = [50, 50]
        self.input_space = Box([-1.0, -1.0], [1.0, 1.0])
        self.input_grid = [7, 7]

        region = self.state_space.restrict
        self.goal = [region(x=(-0.2, 0.2), y=(-0.2, 0.2))]
        self.critical = [region(x=(-0.3, 0.3), y=(0.7, 1.0)), region(x=(-0.3, 0.3), y=(-1.0, -0.7))]
        self.x0 = [region(x=(-1.0, -0.9), y=(-0.6, 0.6)), region(x=(0.9, 1.0), y=(-0.6, 0.6))]

        self.rl_config = RLConfig(
            rl_algo='ppo',
            total_timesteps=100000,
            RL_actions_per_state=9,
            inflation_rate=[(-2, 2), (-2, 2)],
            per_step_cost=0.05,
            proximity_penalty=0.5,
            reset_margin=0.0,
        )

    def _repulsion(self, state, center):
        '''Repulsion factor r = clip(|s - c| / radius, 0, 1): 0 at the center, 1 from the radius on.'''
        return jnp.clip(jnp.linalg.norm(state - center) / self.radius, 0.0, 1.0)

    def step(self, state, action, noise):
        u = 2.0 * jnp.clip(action, self.input_space.lower, self.input_space.upper)
        r1, r2 = self._repulsion(state, self.centers[0]), self._repulsion(state, self.centers[1])
        push1, push2 = jnp.array([0.0, 1.0]), jnp.array([0.0, -1.0])
        return state + self.step_size * (r2 * (u * r1 + (1.0 - r1) * push1) + (1.0 - r2) * push2) + noise

    def _repulsion_bounds(self, state_min, state_max, center):
        '''Bounds on the repulsion factor over a box: at the box's nearest and farthest points from the center.'''
        nearest = jnp.clip(center, state_min, state_max)
        farthest = jnp.where(jnp.abs(state_min - center) > jnp.abs(state_max - center), state_min, state_max)
        return self._repulsion(nearest, center), self._repulsion(farthest, center)

    def successor_bounds(self, state_min, state_max, action_min, action_max):
        # Interval arithmetic treats x and the repulsion factors as independent, while near an obstacle they are not:
        # on a whole cell, the bounds can be 2 cells wider than the successors' range. Splitting the box into 8 x 8
        # boxes and taking the hull of their bounds cuts this to 0.25 cells (0.005 on average; sampled on all cells
        # and inputs).
        k = self.subdivisions
        t = np.arange(k + 1) / k
        # Edges of the sub-boxes per dimension; the outer ones are the box's own bounds, so the sub-boxes cover it
        edges = [jnp.where(t == 0, state_min[d], jnp.where(t == 1, state_max[d],
                                                           state_min[d] + t * (state_max[d] - state_min[d])))
                 for d in range(2)]
        sub_min = jnp.stack(jnp.meshgrid(edges[0][:-1], edges[1][:-1], indexing='ij'), axis=-1).reshape(-1, 2)
        sub_max = jnp.stack(jnp.meshgrid(edges[0][1:], edges[1][1:], indexing='ij'), axis=-1).reshape(-1, 2)
        lower, upper = jax.vmap(self._interval_bounds, in_axes=(0, 0, None, None))(sub_min, sub_max, action_min,
                                                                                   action_max)
        return jnp.min(lower, axis=0), jnp.max(upper, axis=0)

    def _interval_bounds(self, state_min, state_max, action_min, action_max):
        # With the pushes along the y axis, the successor is
        #     x' = x + 0.2 r1 r2 (2 u_x),   y' = y + 0.2 (r2 (r1 (2 u_y - 1) + 2) - 1),
        # in which each of r1, r2, and u occurs once; bounding each over the box and multiplying the intervals is sound.
        r1 = self._repulsion_bounds(state_min, state_max, self.centers[0])
        r2 = self._repulsion_bounds(state_min, state_max, self.centers[1])
        u_min, u_max = 2.0 * action_min, 2.0 * action_max

        dx = setmath.mult(setmath.mult(r1, r2), (u_min[0], u_max[0]))
        inner = setmath.mult(r1, (u_min[1] - 1.0, u_max[1] - 1.0))
        dy = setmath.mult(r2, (inner[0] + 2.0, inner[1] + 2.0))

        lower = state_min + self.step_size * stack(dx[0], dy[0] - 1.0)
        upper = state_max + self.step_size * stack(dx[1], dy[1] - 1.0)
        return lower, upper

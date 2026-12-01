'''
Planar robot from the logRASM benchmarks: state (x, y, velocity) in [-1, 1]^3 and input u in [-1, 1]^2, where u1 sets
the acceleration and u2 the heading pi u2:

    v' = v + 0.4 u1,   x' = x + 0.2 v' cos(pi u2),   y' = y + 0.2 v' sin(pi u2),

plus Gaussian noise of standard deviation 0.01 on x and y. The target is x in [-1, -0.6], y in [0.6, 1], four boxes in
the (x, y) plane are unsafe, and the initial states are [0.4, 0.6] x [-0.8, -0.6] x [-0.1, 0.1].

The successor bounds use interval arithmetic (as on the CAV_benchmarks branch).
'''

import jax.numpy as jnp
import numpy as np

from benchmarks.archcomp.common import stack
from benchmarks.base import Benchmark
from benchmarks.dynamics import setmath
from core.box import Box
from core.rl.config import RLConfig


class PlanarRobot(Benchmark):
    '''Planar robot with acceleration and heading inputs, on 50 x 50 x 50 cells with 5 x 5 inputs.'''

    delta = 0.2

    def __init__(self, args):
        self.state_variables = ['x', 'y', 'velocity']
        self.plot_dimensions = [0, 1]
        halfwidth = np.array([0.01, 0.01, 0.0])
        self.set_noise(args, gaussian=dict(variance=halfwidth ** 2, cells=[10, 10, 1]),
                       triangular=dict(halfwidth=halfwidth, cells=[10, 10, 1]))

        self.state_space = Box([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0], names=self.state_variables)
        self.state_grid = [50, 50, 50]
        self.input_space = Box([-1.0, -1.0], [1.0, 1.0])
        self.input_grid = [5, 5]

        region = self.state_space.restrict
        self.goal = [region(x=(-1.0, -0.6), y=(0.6, 1.0))]
        self.critical = [
            region(x=(-1.0, -0.8), y=(-1.0, 0.0)),
            region(x=(-0.1, 1.0), y=(0.8, 1.0)),
            region(x=(0.8, 1.0), y=(0.0, 0.8)),
            region(x=(-0.4, 0.0), y=(-0.4, 0.1)),
        ]
        self.x0 = region(x=(0.4, 0.6), y=(-0.8, -0.6), velocity=(-0.1, 0.1))

        self.rl_config = RLConfig(
            rl_algo='ppo',
            total_timesteps=2000000,
            RL_actions_per_state=9,
            inflation_rate=[(-2, 2), (-2, 2), (-2, 2)],
            per_step_cost=0.05,
            proximity_dims=[0, 1],
            proximity_penalty=0.5,
            reset_margin=0.0,
        )

    def step(self, state, action, noise):
        u = jnp.clip(action, self.input_space.lower, self.input_space.upper)
        v = state[2] + self.delta * 2.0 * u[0]
        heading = jnp.pi * u[1]
        return jnp.array([state[0] + self.delta * v * jnp.cos(heading) + noise[0],
                          state[1] + self.delta * v * jnp.sin(heading) + noise[1],
                          v + noise[2]])

    def successor_bounds(self, state_min, state_max, action_min, action_max):
        v = (state_min[2] + self.delta * 2.0 * action_min[0], state_max[2] + self.delta * 2.0 * action_max[0])
        dx = setmath.mult(v, setmath.cos(jnp.pi * action_min[1], jnp.pi * action_max[1]))
        dy = setmath.mult(v, setmath.sin(jnp.pi * action_min[1], jnp.pi * action_max[1]))
        lower = stack(state_min[0] + self.delta * dx[0], state_min[1] + self.delta * dy[0], v[0])
        upper = stack(state_max[0] + self.delta * dx[1], state_max[1] + self.delta * dy[1], v[1])
        return lower, upper

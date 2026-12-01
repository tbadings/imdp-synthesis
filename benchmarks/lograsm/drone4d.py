'''
Drone (4D) from the logRASM benchmarks: positions x1, x2 and velocities v1, v2 in [-0.5, 0.5]^4, inputs u in
[-0.5, 0.5]^2, with time step tau = 0.5, cubic damping, and a crosswind that depends on x1:

    x1' = x1 + tau v1 + tau^2/2 u1,   v1' = v1 + tau (-0.02 v1^3 + u1),
    x2' = x2 + tau v2 + tau^2/2 u2,   v2' = v2 + tau (-0.01 v2^3 + u2 - 0.1 sin(pi x1)),

plus Gaussian noise of standard deviation 0.01 on the velocities. The target is x1, x2 in [0.3, 0.5], three boxes in
the (x1, x2) plane are unsafe, and the initial states are [-0.45, -0.35] x [-0.1, 0.1] x [-0.45, -0.35] x [0.25, 0.35].

The CAV_benchmarks branch defined three layouts and used the second one, which is the one here; the paper's Q3 table
calls it Drone4D. Its layout is much simpler than that of Quadcopter2D.
'''

import jax.numpy as jnp
import numpy as np

from benchmarks.base import Benchmark
from benchmarks.dynamics import setmath
from core.box import Box
from core.rl.config import RLConfig


class Drone4D_logRASM(Benchmark):
    '''Drone with cubic damping and crosswind, on 50 x 20 x 50 x 20 cells with 5 x 5 inputs.'''

    tau = 0.5
    damping = (0.02, 0.01)   # Cubic damping of v1 and v2
    wind = -0.1

    def __init__(self, args):
        self.state_variables = ['x1', 'v1', 'x2', 'v2']
        self.plot_dimensions = [0, 2]
        halfwidth = np.array([0.0, 0.01, 0.0, 0.01])
        self.set_noise(args, gaussian=dict(variance=halfwidth ** 2, cells=[1, 10, 1, 10]),
                       triangular=dict(halfwidth=halfwidth, cells=[1, 10, 1, 10]))

        self.state_space = Box([-0.5, -0.5, -0.5, -0.5], [0.5, 0.5, 0.5, 0.5], names=self.state_variables)
        self.state_grid = [50, 20, 50, 20]
        self.input_space = Box([-0.5, -0.5], [0.5, 0.5])
        self.input_grid = [5, 5]

        region = self.state_space.restrict
        self.goal = [region(x1=(0.3, 0.5), x2=(0.3, 0.5))]
        self.critical = [
            region(x1=(0.2, 0.5), x2=(-0.5, -0.3)),
            region(x1=(0.0, 0.2), x2=(-0.5, -0.1)),
            region(x1=(-0.5, 0.0), x2=(0.4, 0.5)),
        ]
        self.x0 = region(x1=(-0.45, -0.35), v1=(-0.1, 0.1), x2=(-0.45, -0.35), v2=(0.25, 0.35))

        self.rl_config = RLConfig(
            rl_algo='ppo',
            total_timesteps=1000000,
            RL_actions_per_state=9,
            inflation_rate=[(-4, 4), (-4, 4), (-4, 4), (-4, 4)],
            proximity_dims=[0, 2],
            proximity_penalty=0.5,
            per_step_cost=0.05,
            reset_margin=0.0,
        )

    def step(self, state, action, noise):
        u = jnp.clip(action, self.input_space.lower, self.input_space.upper)
        x1, v1, x2, v2 = state
        d1, d2 = self.damping
        return jnp.array([
            x1 + self.tau * v1 + (self.tau ** 2 / 2.0) * u[0] + noise[0],
            v1 + self.tau * (-d1 * v1 ** 3 + u[0]) + noise[1],
            x2 + self.tau * v2 + (self.tau ** 2 / 2.0) * u[1] + noise[2],
            v2 + self.tau * (-d2 * v2 ** 3 + u[1] + self.wind * jnp.sin(jnp.pi * x1)) + noise[3],
        ])

    def successor_bounds(self, state_min, state_max, action_min, action_max):
        x1_min, v1_min, x2_min, v2_min = state_min
        x1_max, v1_max, x2_max, v2_max = state_max
        d1, d2 = self.damping

        # v - tau d v^3 increases in v for |v| < 1 / sqrt(3 tau d) (5.8 and 8.2 here), so on the state space it
        # takes its bounds at the bounds of v
        v1_damped = (v1_min - self.tau * d1 * v1_min ** 3, v1_max - self.tau * d1 * v1_max ** 3)
        v2_damped = (v2_min - self.tau * d2 * v2_min ** 3, v2_max - self.tau * d2 * v2_max ** 3)

        # Crosswind tau * wind * sin(pi x1), for a wind of either sign
        sin_min, sin_max = setmath.sin(jnp.pi * x1_min, jnp.pi * x1_max)
        wind_min = jnp.minimum(self.tau * self.wind * sin_min, self.tau * self.wind * sin_max)
        wind_max = jnp.maximum(self.tau * self.wind * sin_min, self.tau * self.wind * sin_max)

        lower = jnp.array([
            x1_min + self.tau * v1_min + (self.tau ** 2 / 2.0) * action_min[0],
            v1_damped[0] + self.tau * action_min[0],
            x2_min + self.tau * v2_min + (self.tau ** 2 / 2.0) * action_min[1],
            v2_damped[0] + self.tau * action_min[1] + wind_min,
        ])
        upper = jnp.array([
            x1_max + self.tau * v1_max + (self.tau ** 2 / 2.0) * action_max[0],
            v1_damped[1] + self.tau * action_max[0],
            x2_max + self.tau * v2_max + (self.tau ** 2 / 2.0) * action_max[1],
            v2_damped[1] + self.tau * action_max[1] + wind_max,
        ])
        return lower, upper

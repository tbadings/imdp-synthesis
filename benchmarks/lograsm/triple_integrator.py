'''
Triple integrator from the logRASM benchmarks: linear dynamics x' = A x + B u + w with state (absement, position,
velocity) in [-1, 1]^3, input u in [-1, 1], and Gaussian noise w of standard deviation (0.01, 0.01, 0.005). The target
is [-0.2, 0.2]^3, the unsafe sets are [-1, -0.9]^2 x [-1, 0] and [0.9, 1]^2 x [0, 1], and the initial states are the
union of [-0.25, -0.2]^2 x [-0.1, 0.1] and [0.2, 0.25]^2 x [-0.1, 0.1].

Differences from the CAV_benchmarks branch: the successor bounds are those of AffineDynamics (exact for affine
dynamics, as the branch's bounds from the corners of the box were).
'''

import numpy as np

from benchmarks.affine import AffineDynamics
from core.box import Box
from core.rl.config import RLConfig


class TripleIntegrator(AffineDynamics):
    '''Triple integrator, on 100 x 100 x 100 cells with 11 inputs.'''

    def __init__(self, args):
        A = [[1.0, 0.045, 0.0],
             [0.0, 1.0, 0.045],
             [0.0, 0.0, 0.9]]
        B = [[0.35],
             [0.45],
             [0.5]]
        halfwidth = np.array([0.01, 0.01, 0.005])
        AffineDynamics.__init__(self, args, A=A, B=B, q=[0, 0, 0],
                                gaussian=dict(variance=halfwidth ** 2, cells=[10, 10, 10]),
                                triangular=dict(halfwidth=halfwidth, cells=[10, 10, 10]),
                                state_variables=['absement', 'position', 'velocity'])
        self.plot_dimensions = [0, 1]

        self.state_space = Box([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0], names=self.state_variables)
        self.state_grid = [100, 100, 100]
        self.input_space = Box([-1.0], [1.0])
        self.input_grid = [11]

        region = self.state_space.restrict
        self.goal = [region(absement=(-0.2, 0.2), position=(-0.2, 0.2), velocity=(-0.2, 0.2))]
        self.critical = [region(absement=(-1.0, -0.9), position=(-1.0, -0.9), velocity=(-1.0, 0.0)),
                         region(absement=(0.9, 1.0), position=(0.9, 1.0), velocity=(0.0, 1.0))]
        self.x0 = [region(absement=(-0.25, -0.2), position=(-0.25, -0.2), velocity=(-0.1, 0.1)),
                   region(absement=(0.2, 0.25), position=(0.2, 0.25), velocity=(-0.1, 0.1))]

        self.rl_config = RLConfig(
            rl_algo='ppo',
            total_timesteps=500000,
            RL_actions_per_state=5,
            inflation_rate=[(-5, 5), (-5, 5), (-5, 5)],
            per_step_cost=0.05,
            reset_margin=0.0,
        )

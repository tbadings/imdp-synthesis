'''
Mountain car benchmark (as in Gymnasium, with a continuous force): drive an underpowered car up the right hill.
'''

import math

import jax.numpy as jnp
from matplotlib import animation
from matplotlib import pyplot as plt
from matplotlib.patches import Polygon, Circle
import numpy as np
import numpy as onp

from benchmarks.base import Benchmark
from benchmarks.dynamics import setmath
from core.box import Box
from core.rl.config import RLConfig


class MountainCarDynamics(Benchmark):
    '''Mountain car (as in Gymnasium, with a continuous force input) with state (position, velocity).'''

    def __init__(self, args):
        self.tau = 1
        self.state_variables = ['position', 'velocity']

        # Parameters
        self.max_speed = 0.07
        self.gravity = 0.0025
        self.power = 0.0015

        self.set_noise(args,
                       gaussian=dict(variance=np.array([0.005, 0.0005])**2, cells=[10, 10]),
                       triangular=dict(halfwidth=[0.005, 0.0005], cells=[10, 10]))

    def step(self, state, action, noise):

        position, velocity = state[0], state[1]

        velocity = velocity + self.tau * (action[0] * self.power - self.gravity * jnp.cos(3 * position))
        velocity = self.saturate(velocity, -self.max_speed, self.max_speed)
        position = position + self.tau * velocity + noise[0]
        velocity = velocity + noise[1]

        return jnp.array([position, velocity])

    def successor_bounds(self, state_min, state_max, action_min, action_max):
        state_min, state_max = setmath.box(jnp.array(state_min), jnp.array(state_max))
        [pos_min, velo_min] = state_min
        [pos_max, velo_max] = state_max

        action_min, action_max = setmath.box(jnp.array(action_min), jnp.array(action_max))
        u_min = action_min[0]
        u_max = action_max[0]

        velo_next = jnp.array([velo_min, velo_max]) + \
                    setmath.tuple2box(self.tau * -self.gravity * setmath.tuple2box(setmath.cos(3 * pos_min, 3 * pos_max)) ) + \
                    setmath.tuple2box(self.tau * self.power * jnp.array([u_min, u_max]))

        # Match the real dynamics (see step): velocity saturates at the speed limit before it
        # drives the position update. The clip is monotone, so applying it to the [lb, ub]
        # interval is exact. Without it, high-velocity cells (the goal-approach corridor) overshoot
        # the velocity grid boundary (±max_speed) and get mapped to the absorbing/failure state.
        velo_next = self.saturate(velo_next, -self.max_speed, self.max_speed)

        pos_next = jnp.array([pos_min, pos_max]) + self.tau * velo_next

        state_next = jnp.vstack((pos_next, velo_next))

        return jnp.min(state_next, axis=1), jnp.max(state_next, axis=1)


class MountainCar(MountainCarDynamics):
    '''
    Mountain car benchmark: reach the top of the right hill.
    '''

    def __init__(self, args):
        MountainCarDynamics.__init__(self, args)

        self.plot_dimensions = [0, 1]

        self.state_space = Box([-1.2, -0.07], [0.6, 0.07], names=self.state_variables)
        self.state_grid = [180, 280]
        self.input_space = Box([-1], [1])
        self.input_grid = [3]

        self.goal = [self.state_space.restrict(position=(0.45, 0.6), velocity=(0, 0.07))]
        self.critical = []

        self.x0 = Box.point([-0.6, 0])

        # RL configuration: networks, PPO training, reward function, and the tube
        # grown around the RL rollouts to form the abstraction.
        self.rl_config = RLConfig(
            rl_algo='sac',
            total_timesteps=1000000,
            per_step_cost=0.05,
            eval_episodes=100,
            inflation_rate=[(-50, 50), (-50, 50)],
        )

    def plot_simulation(self, args, stamp, partition, traces):
        print('Plot MountainCar gif...')
        self.plot_trajectory_gif(np.array(traces[0]['x'])[:, 0],
                                 filename=str(args.output_dir / f'mountaincar_{stamp}.gif'))

    def plot_trajectory_gif(self, positions, filename="mountaincar.gif", fps=30, dpi=300):
        """
        Create and export a MountainCar-like GIF given a 1D array of positions.
        """

        xs = onp.asarray(positions, dtype=float).ravel()
        if xs.size == 0:
            raise ValueError("positions must be a non-empty 1D array.")

        xmin, xmax = -1.2, 0.6
        goal_x = 0.5
        xs = onp.clip(xs, xmin, xmax)

        def hill(x):
            return onp.sin(3.0 * x) * 0.45 + 0.55

        def slope(x):
            return 3.0 * onp.cos(3.0 * x) * 0.45

        # Track
        track_x = onp.linspace(xmin, xmax, 1000)
        track_y = hill(track_x)
        y_min = track_y.min() - 0.25
        y_max = track_y.max() + 0.25

        # Figure
        fig, ax = plt.subplots(figsize=(6, 4), dpi=dpi)
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(y_min, y_max)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title("MountainCar")

        # Ground and track
        ax.fill_between(track_x, y_min, track_y, color=(0.62, 0.51, 0.40), zorder=0)
        ax.plot(track_x, track_y, color="black", linewidth=1.5, zorder=1)

        # Goal flag
        fx = float(onp.clip(goal_x, xmin, xmax))
        fy = float(hill(fx))
        flagpole_h = 0.12
        ax.plot([fx, fx], [fy, fy + flagpole_h], color="black", linewidth=2, zorder=2)
        flag_tri = onp.array([
            [fx, fy + flagpole_h],
            [fx, fy + flagpole_h - 0.03],
            [fx + 0.05, fy + flagpole_h - 0.015],
        ])
        ax.add_patch(Polygon(flag_tri, closed=True, facecolor=(0.85, 0.25, 0.25), edgecolor="black", zorder=3))

        # Car geometry and patches
        car_w, car_h = 0.1, 0.06
        wheel_r = 0.02
        car_poly = Polygon(onp.zeros((4, 2)), closed=True, facecolor="black", edgecolor="black", linewidth=1.0, zorder=4)
        wheel_l = Circle((0, 0), wheel_r, facecolor="gray", edgecolor="gray", zorder=5)
        wheel_rp = Circle((0, 0), wheel_r, facecolor="gray", edgecolor="gray", zorder=5)
        ax.add_patch(car_poly)
        ax.add_patch(wheel_l)
        ax.add_patch(wheel_rp)

        fig.tight_layout()

        def car_pose(x):
            th = math.atan(slope(x))
            ct, st = math.cos(th), math.sin(th)
            # Normal offset to keep the car resting on the surface
            n_hat = onp.array([-st, ct])
            center = onp.array([x, hill(x)]) + n_hat * (wheel_r + car_h / 2.0)
            R = onp.array([[ct, -st], [st, ct]])
            # Car body rectangle (centered)
            rect_local = onp.array([
                [-car_w / 2, -car_h / 2],
                [ car_w / 2, -car_h / 2],
                [ car_w / 2,  car_h / 2],
                [-car_w / 2,  car_h / 2],
            ])
            rect_world = rect_local @ R.T + center
            # Wheels at the bottom corners in local frame
            wl_local = onp.array([-car_w * 0.25, -car_h / 2.0])
            wr_local = onp.array([ car_w * 0.25, -car_h / 2.0])
            wl = wl_local @ R.T + center
            wr = wr_local @ R.T + center
            return rect_world, wl, wr

        def init():
            v, wl, wr = car_pose(xs[0])
            car_poly.set_xy(v)
            wheel_l.center = tuple(wl)
            wheel_rp.center = tuple(wr)
            return [car_poly, wheel_l, wheel_rp]

        def update(i):
            v, wl, wr = car_pose(xs[i])
            car_poly.set_xy(v)
            wheel_l.center = tuple(wl)
            wheel_rp.center = tuple(wr)
            return [car_poly, wheel_l, wheel_rp]

        anim = animation.FuncAnimation(
            fig,
            update,
            frames=len(xs),
            init_func=init,
            blit=True,
            interval=1000.0 / max(1, fps),
        )
        writer = animation.PillowWriter(fps=fps)
        anim.save(filename, writer=writer)
        plt.close(fig)

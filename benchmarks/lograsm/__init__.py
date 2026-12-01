'''
Benchmarks of Badings et al. (CAV 2025), on which experiment Q3 compares against their neural certificates (logarithmic
reach-avoid supermartingales, "logRASM"): CollisionAvoidance, TripleIntegrator, PlanarRobot, and Drone4D_logRASM.

The dynamics, sets, grids, and RL settings follow the version on the CAV_benchmarks branch that its ICLR_Q3.py runs
(commit 56a46ce); each module lists where it differs. The noise of each benchmark is given by a half-width per
dimension, used as the standard deviation of the Gaussian noise (the default --noise_distr, which Q3 ran with) and as
the half-width of the triangular noise. The RL rollouts start in the cells of the initial states without a margin
(reset_margin=0), the closest to that branch, which started them in the initial boxes themselves.
'''

from .collision_avoidance import CollisionAvoidance
from .drone4d import Drone4D_logRASM
from .planar_robot import PlanarRobot
from .triple_integrator import TripleIntegrator

LOGRASM_BENCHMARKS = {cls.__name__: cls for cls in (
    CollisionAvoidance, TripleIntegrator, PlanarRobot, Drone4D_logRASM,
)}

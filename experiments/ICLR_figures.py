"""
Fixed-arguments launcher for experimentation: the runs that produce the paper figures.

The RL settings (PPO training, reward function, and the tube around the rollouts) live in
each benchmark's `rl_config` in `benchmarks/`; only what is not benchmark-specific is passed
here. Any RL option can still be overridden per run by adding e.g. "--total_timesteps",
"1000" to its arguments below, which takes precedence over the benchmark's `rl_config`.
"""

from experiment_runs import run_queue

# Folder of the runs' output folders, relative to the repository root
OUTPUT_ROOT = "experiments/figures"

# Every run: a label and its arguments
RUNS = [
    # Quadcopter2D for overview figure
    ("Quadcopter2D (ppo, seed 0): overview figure",
     ["--model","Quadcopter2D", "--solver","jax", "--seed","0", "--algo", "ppo", "--eval_episodes", "100", "--save_checkpoint", "--paper_figures"]),
    # Figure for in appendix
    ("Quadcopter2D with damping (ppo, seed 0): appendix figure",
     ["--model","Quadcopter2D", "--solver","jax", "--damping","0.1", "--seed","0", "--algo","ppo", "--eval_episodes", "100", "--plot_SA_tube", "--save_checkpoint"]),

    ### TRAJECTORY PLOTS ###
    ("Quadcopter3D (ppo, seed 0): trajectory plot",
     ["--model","Quadcopter3D", "--solver","jax", "--seed","0", "--algo","ppo", "--save_checkpoint", "--paper_figures"]),
    ("CartPole (ppo, seed 0): trajectory plot",
     ["--model","CartPole", "--solver","jax", "--seed","0", "--algo","ppo", "--save_checkpoint", "--paper_figures"]),
    ("Quadcopter2D (ppo, seed 0): trajectory plot",
     ["--model","Quadcopter2D", "--solver","jax", "--seed","0", "--algo","ppo", "--save_checkpoint", "--paper_figures"]),
    ("Dubins4D (sac, seed 0): trajectory plot",
     ["--model","Dubins4D", "--solver","jax", "--seed","0", "--algo","sac", "--save_checkpoint", "--paper_figures"]),
    ("Quadcopter2D_battery (ppo, seed 0): trajectory plot",
     ["--model","Quadcopter2D_battery", "--solver","jax", "--seed","0", "--algo","ppo", "--save_checkpoint", "--paper_figures"]),
    ("MountainCar (ppo, seed 0): trajectory plot",
     ["--model","MountainCar", "--solver","jax", "--seed","0", "--algo","ppo", "--save_checkpoint", "--paper_figures"]),
    ("Pendulum (ppo, seed 0): trajectory plot",
     ["--model","Pendulum", "--solver","jax", "--seed","0", "--algo","ppo", "--save_checkpoint", "--paper_figures"]),
]

if __name__ == "__main__":
    run_queue([(label, [*args, "--output_root", OUTPUT_ROOT]) for label, args in RUNS])

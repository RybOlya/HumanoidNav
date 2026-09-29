"""nav_knobs.py  –  THE ONLY FILE THE RESEARCH LOOP EDITS.

All tunable parameters for the G1 room-navigation policy live here.
The two existing configs import these knobs directly:
  - source/.../navigation_env_cfg.py   (rewards, velocity clip)
  - source/.../agents/rsl_rl_ppo_cfg.py (PPO settings)

The research loop must NOT touch anything else.

Values below are the Isaac Lab hierarchical navigation task
(Isaac-Navigation-Flat-Anymal-C-v0), copied from:
  external/IsaacLab/.../navigation/config/anymal_c/navigation_env_cfg.py
  external/IsaacLab/.../navigation/config/anymal_c/agents/rsl_rl_ppo_cfg.py
That task is the published setup for a high-level pose policy over a
frozen locomotion policy. Reward terms that are not in that file
(forward-velocity bonus, obstacle proximity) are turned off.
"""

# ---------------------------------------------------------------------------
# Reward weights — Isaac-Navigation-Flat-Anymal-C-v0
# ---------------------------------------------------------------------------
# termination_penalty = RewTerm(func=mdp.is_terminated, weight=-400.0)
TERM_PENALTY_WEIGHT: float = -400.0

# position_tracking: tanh kernel, weight 0.5, std 2.0
POS_TRACK_WEIGHT: float = 0.5
POS_TRACK_STD: float = 2.0

# position_tracking_fine_grained: tanh kernel, weight 0.5, std 0.2
POS_TRACK_FINE_WEIGHT: float = 0.5
POS_TRACK_FINE_STD: float = 0.2

# Not in the reference task. None disables the term.
FORWARD_VEL_WEIGHT: float | None = None

# orientation_tracking: absolute heading error, weight -0.2
HEADING_WEIGHT: float = -0.2

# The reference task is an empty plane and has no obstacle term.
# The room still has a torso range scanner (see navigation_env_cfg);
# this weight stays 0 so the reward matches the paper setup.
RANGE_MAX_DIST: float = 4.0
OBSTACLE_MARGIN: float = 0.35
OBSTACLE_PROX_WEIGHT: float = 0.0

# ---------------------------------------------------------------------------
# Low-level velocity clip
# Published Isaac-Velocity-Flat-G1 training ranges:
#   vx ∈ [0, 1] m/s,  vy ∈ [-0.5, 0.5] m/s,  wz ∈ [-1, 1] rad/s
# ---------------------------------------------------------------------------
CMD_CLIP_MAX: list[float] = [1.0, 0.5, 1.0]   # [vx_max, vy_max, wz_max]
CMD_CLIP_MIN: list[float] = [0.0, -0.5, -1.0]  # [vx_min, vy_min, wz_min]

# ---------------------------------------------------------------------------
# PPO runner settings
# ---------------------------------------------------------------------------
NUM_STEPS_PER_ENV: int = 8
MAX_ITERATIONS: int = 1500       # full run; train-nav-search overrides to 300
SAVE_INTERVAL: int = 50

# Actor / critic hidden dims
ACTOR_HIDDEN_DIMS: list[int] = [128, 128]
CRITIC_HIDDEN_DIMS: list[int] = [128, 128]

# Gaussian distribution initial std. Reference: init_noise_std=0.5
INIT_STD: float = 0.5

# PPO algorithm — NavigationEnvPPORunnerCfg
LEARNING_RATE: float = 1.0e-3
CLIP_PARAM: float = 0.2
ENTROPY_COEF: float = 0.005
NUM_LEARNING_EPOCHS: int = 5
NUM_MINI_BATCHES: int = 4
GAMMA: float = 0.99
LAM: float = 0.95
DESIRED_KL: float = 0.01
MAX_GRAD_NORM: float = 1.0
VALUE_LOSS_COEF: float = 1.0

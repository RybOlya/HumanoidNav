"""nav_knobs.py  –  THE ONLY FILE THE RESEARCH LOOP EDITS.

All tunable parameters for the G1 room-navigation policy live here.
The two existing configs import these knobs directly:
  - source/.../navigation_env_cfg.py   (rewards, velocity clip)
  - source/.../agents/rsl_rl_ppo_cfg.py (PPO settings)

The research loop must NOT touch anything else.

Current values are the BASELINE (iteration 1 of autoresearch/sep23).
Change this file, commit, run train-nav-search, score, decide keep/discard.
"""

# ---------------------------------------------------------------------------
# Reward weights
# ---------------------------------------------------------------------------
# Termination: penalise falls.
# ANYmal nav uses -400.  Previous G1 run used -50 (too weak to deter falling).
TERM_PENALTY_WEIGHT: float = -50.0

# Position tracking – coarse kernel (std=2.0 covers up to ~4 m).
# Main task signal.  Increase if position error stays flat.
POS_TRACK_WEIGHT: float = 1.0
POS_TRACK_STD: float = 2.0

# Position tracking – fine kernel (last ~1 m).
POS_TRACK_FINE_WEIGHT: float = 0.5
POS_TRACK_FINE_STD: float = 0.2

# Forward-velocity bonus (raw x-speed).  Set to None to disable entirely.
# robot_rl's walker tracks a commanded velocity; a raw-speed bonus fights the pose.
# Previous run: weight=0.05, paid ~0.003/step.  Plan says delete this.
FORWARD_VEL_WEIGHT: float | None = 0.05

# Heading alignment penalty.  Negative = penalise facing away from goal.
# ANYmal nav uses -0.2.  Previous G1 run used -0.05.
HEADING_WEIGHT: float = -0.2

# Forward range scan (180 deg fan on the torso). Hits closer than the
# margin pay OBSTACLE_PROX_WEIGHT * (margin - nearest_range).
RANGE_MAX_DIST: float = 4.0
OBSTACLE_MARGIN: float = 0.35
OBSTACLE_PROX_WEIGHT: float = -2.0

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

# Gaussian distribution initial std.
# Previous run grew from 0.5 → 1.52 (noise replaced task signal).
INIT_STD: float = 0.5

# PPO algorithm
LEARNING_RATE: float = 3.0e-4
CLIP_PARAM: float = 0.2
ENTROPY_COEF: float = 0.005   # 0 = pure exploitation, prevents noise growth
NUM_LEARNING_EPOCHS: int = 4
NUM_MINI_BATCHES: int = 4
GAMMA: float = 0.99
LAM: float = 0.95
DESIRED_KL: float = 0.01
MAX_GRAD_NORM: float = 0.5
VALUE_LOSS_COEF: float = 1.0

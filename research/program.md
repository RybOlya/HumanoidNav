# G1 Room-Navigation Autoresearch

Inspired by [karpathy/autoresearch](https://github.com/karpathy/autoresearch).

You are an autonomous researcher improving the G1 humanoid room-navigator.
Read this file first, then loop forever until the human stops you.

---

## Setup

1. Confirm you are on branch `autoresearch/sep23`.
2. Read these files for full context — never modify them:
   - `research/nav_knobs.py`  — the file you edit (read initial values first)
   - `research/score.py`      — read-only scoring harness
   - `source/humanoidnav_tasks/humanoidnav_tasks/manager_based/navigation/config/g1/navigation_env_cfg.py`
   - `source/humanoidnav_tasks/humanoidnav_tasks/manager_based/navigation/config/g1/agents/rsl_rl_ppo_cfg.py`
3. Verify `assets/policies/isaac_velocity_flat_g1_policy.pt` exists (frozen walker).
4. Initialize `research/results.tsv` with just the header row — leave it untracked by git.
5. Confirm setup, then kick off the first (baseline) run immediately.

---

## What you CAN do

- Edit **`research/nav_knobs.py`** — this is the ONLY file you modify.
  Every knob in that file is fair game: reward weights, velocity clip bounds,
  PPO algorithm settings, network hidden dims, initial noise std.

## What you CANNOT do

- Modify `research/score.py`.
- Modify `navigation_env_cfg.py` or `agents/rsl_rl_ppo_cfg.py`.
- Modify the scene geometry, the low-level observation group, or the TorchScript
  policy path (`assets/policies/isaac_velocity_flat_g1_policy.pt`).
- Install new packages.

---

## The experiment loop

Work on branch `autoresearch/sep23`. LOOP FOREVER:

1. Choose one experimental idea (see "Ideas" below for the ordered list).
2. Edit `research/nav_knobs.py`.
3. `git commit -m "nav_knobs: <short description>"`
4. Run: `pixi run train-nav-search > research/run.log 2>&1`
   - Budget: 300 iterations (~8 min learning + Isaac startup).
   - Kill and treat as crash if it exceeds 20 minutes wall-clock.
5. Score: `python research/score.py >> research/run.log 2>&1 && tail -5 research/run.log`
6. Log to `research/results.tsv` (tab-separated, NOT comma-separated):
   ```
   commit	success_rate	error_pos	fall_rate	action_std	status	description
   ```
   - `commit`: 7-char git hash
   - `status`: `keep`, `discard`, or `crash`
7. Keep rule: keep this commit if **all** of:
   - `success_rate` ≥ best-so-far + 0.02, OR (`success_rate` ≥ best-so-far AND `action_std` < best-so-far `action_std`)
   - `action_std` ≤ 0.80
   - `fall_rate` ≤ best-so-far `fall_rate` + 0.05
   Otherwise `git reset --soft HEAD~1` (revert nav_knobs.py, keep results.tsv).
8. If the run crashed (OOM, bug): fix and re-run if trivial; else log `crash` and skip.

---

## Done bar (stop iterating, run confirmation)

Once you have a kept run with:
- `success_rate` ≥ 0.35 on the 300-iteration budget

Run a full confirmation: `pixi run train-nav-g1-room > research/confirm.log 2>&1`
(800 iterations — the `--max_iterations 800` flag in the task).
Then score it. If the confirmation achieves:
- Last-50 `success_rate` ≥ 0.60
- Last-50 `error_pos` ≤ 0.80 m
- Last-50 `fall_rate` ≤ 0.25
- Final `action_std` ≤ 0.80

the project goal is met. Report results to the human and stop.

---

## Ideas (ordered from most to least expected impact)

Work through these in order. If one fails, try the next.
If you exhaust the list, combine previous near-misses or try smaller variants.

### 1 — Baseline (first run, always)
Keep `nav_knobs.py` as-is. This establishes the 300-iteration baseline.

### 2 — Stop the noise growth
The 1500-iteration run had `action_std` growing from 0.50 → 1.52.
Noise replaced task signal. Set:
```python
ENTROPY_COEF = 0.0
INIT_STD      = 0.25
```

### 3 — Delete the forward-velocity bonus
`robot_rl`'s velocity walker tracks a commanded `(vx, vy, wz)`.
A raw-speed bonus fights the pose command by paying for any forward motion,
not just motion toward the goal. Disable it:
```python
FORWARD_VEL_WEIGHT = None
```

### 4 — Strengthen the fall penalty (toward ANYmal)
ANYmal uses `TERM_PENALTY_WEIGHT = -400`. This env uses -50.
Falls stay near 40% — the policy has little reason to stay upright.
Try `TERM_PENALTY_WEIGHT = -200`, then `-400` if still high.

### 5 — Strengthen heading alignment
ANYmal heading weight is `-0.2`. This env uses `-0.05`.
The robot randomly faces away from the goal; the walker ignores yaw for navigation.
Try `HEADING_WEIGHT = -0.1`, then `-0.2`.

### 6 — Progress reward (distance decrease)
The tanh kernels have a large flat region far from the goal.
Add a dense progress signal: reward the decrease in Euclidean distance
each step. This requires a new reward term in the MDP — if the research loop
cannot add a reward term without touching the frozen files, skip this idea.
Note: `mdp.progress_command_error` may already exist in the nav mdp module.

### 7 — Widen velocity commands at short distances
The published G1 walker is trained on `vx ∈ [0, 1]`. Near the goal the robot
needs to decelerate but the policy receives the same commands. Try narrowing
the clip near the end of an episode by reducing `CMD_CLIP_MAX[0]` (from 1.0
to 0.5). This may reduce overshooting.

### 8 — Larger network
The current [128, 128] is the ANYmal nav baseline. Try [256, 256] or [256, 128, 128].
Only apply this after the policy is decisive (action_std < 0.8).

### 9 — Increase rollout length
`NUM_STEPS_PER_ENV = 8` means 8 × nav-steps = 8 steps per update. With a
40-step episode this is very short. Try `NUM_STEPS_PER_ENV = 16` or `24`.

### 10 — Curriculum: start goals closer
The goal is sampled uniformly from the whole room (up to ~3.6 m away).
The walker range is 0–1 m/s. At 0.2 s/step × 30 steps × 0.5 m/s = 3 m max range.
Try restricting the initial goal range to within 2 m and expanding later.
This requires modifying `GOAL_X_RANGE` and `GOAL_Y_RANGE`, which are in the
frozen env file. Skip if that is not possible from `nav_knobs.py` alone.

---

## robot_rl constraints (do not violate these)

From [Zolkin1/robot_rl](https://github.com/Zolkin1/robot_rl) `vanilla` G1 walking:
- The walker was trained with `lin_vel_x = (0.6, 0.6)` (fixed forward speed).
  The published NVIDIA policy was trained on `[0, 1]`. Never send `vx > 1.0`.
- Entropy coefficient in the walking task is near `0.008`.  Navigation has no
  gait to maintain, so `0.0` is safe and preferred.
- robot_rl never trains heading in the low-level policy; all heading control
  must come from the navigator's `wz` command. Do not disable `orientation_tracking`.

---

## Logging

`research/results.tsv` header:
```
commit	success_rate	error_pos	fall_rate	action_std	status	description
```

The baseline row (first run):
```
<hash>	0.169021	1.297470	0.372891	1.523540	keep	baseline (1500-iter reference)
```
(These are the last-50 means from the 1500-iteration run in `logs/rsl_rl/g1_room_nav/2026-09-23_09-32-25`.)
Add a new row for each 300-iteration run.

---

## NEVER STOP

Once the loop begins, do NOT pause to ask whether to continue.
The human may be away. If you run out of ordered ideas, combine previous
near-misses or try smaller variants. Loop until the done bar is hit or
the human interrupts you.

# RGB humanoid navigation in a Gaussian-splat warehouse: method

Task `Isaac-Navigation-Warehouse-G1-v0`. Code: `source/humanoidnav_tasks/.../navigation/`
(`mdp/warehouse.py`, `config/g1/warehouse_env_cfg.py`, `splat/*`), knobs in
`research/warehouse_knobs.py`.

## 1. What the policy sees and what it outputs

One decision every 0.2 s (5 Hz; physics 200 Hz, walker 50 Hz).

**Actor input (463 numbers)**: only what a real G1 has:

| Term | Dim | Meaning |
|---|---|---|
| `base_lin_vel` | 3 | torso linear velocity, body frame |
| `base_ang_vel` | 3 | torso angular velocity, body frame |
| `projected_gravity` | 3 | gravity direction in body frame (tilt) |
| `goal` | 3 | unit direction to the goal in the robot's yaw frame (x, y) and straight-line distance / 5 |
| `last_action` | 3 | previous command |
| `camera` | 448 | head RGB -> frozen DINOv2-S -> 3x4 pooled patch features (12 x 32 PCA) + global token (64 PCA) |

The actor gets **no map, no path, no depth and no obstacle positions**. The goal is given as a
straight-line vector, which points through racks when the route goes around them.

**Critic input (574 numbers)**: actor input plus training-only information:

| Term | Dim | Meaning |
|---|---|---|
| `geodesic` | 3 | walking distance to the goal along the walkable map, and the route direction |
| `scan` | 108 | 3 x 36 ray ranges around the torso against the scan mesh and inserted boxes |

**Output (3 numbers)**: velocity command `(v_x, v_y, w_z)`, clipped to
`v_x in [0, 1] m/s`, `v_y in [-0.5, 0.5] m/s`, `w_z in [-1, 1] rad/s`, fed to the frozen
Isaac Lab G1 velocity walker (`assets/policies/isaac_velocity_flat_g1_policy.pt`), which
turns it into joint targets at 50 Hz. The navigator never controls joints.

## 2. How input and output are tied together: rewards and episode ends

Each episode (30 s max, `WH_EPISODE_S=30` in all reported runs): the robot is placed at a random walkable spot with random heading and a
goal 1.5-8 m away by walking distance (both sampled together from precomputed route fields).
With obstacles on, up to 4 boxes are placed on or near that route (a flood fill checks the goal
stays reachable).

| Reward term | Weight | Signal |
|---|---|---|
| route progress | +2.0 per m | decrease of the **walking** distance to the goal per step (clamped to +-1 m); from `rgb_route_overnight` on, measured around the episode's boxes (`WH_ROUTE_AROUND_BOXES`) |
| success | +10 | ends the episode when within 0.5 m of the goal |
| collision | -10 | ends the episode when any body other than the ankles touches something (> 1 N) |
| fall | -10 | ends the episode when tilt > 0.8 rad or pelvis < 0.45 m |
| proximity | -0.5 | `relu(0.4 - nearest scan range) / 0.4`, using the critic's scan |
| time | -0.01 | per step, so faster is better |
| action rate | -0.01 | squared change of the command, so it is smooth |

PPO with 192 robots x 24 steps = 4608 transitions per iteration, gamma 0.99 (about 20 s
horizon), 5 epochs x 4 minibatches, adaptive learning rate (KL target 0.01), observation
normalization, initial action std 0.35.

## 3. Why the robot follows the path

No path is ever given to the actor. The **reward** measures progress along the shortest
*walkable* route (Dijkstra on a 0.1 m grid of the scan, precomputed to 384 goal points), not along
the straight line. Walking straight at the goal into a rack earns nothing and then -10, while
going around the rack earns the full progress reward. The critic knows the route (`geodesic`),
so it can predict which states lead to reward. The actor has to reproduce that route from what
it sees and from the goal vector.

## 4. Why it avoids obstacles, and why that has to be visual

- The collision and proximity penalties are the only obstacle signal. The actor never
  receives obstacle positions; the critic's scan turns them into good value estimates
  (asymmetric actor-critic), so the actor learns faster which images precede a crash.
- **In the scan-only warehouse this is weak evidence of vision.** The layout never changes, so a
  policy can memorize it. A blind policy (no camera) reaches 91.5% success against 93.5% for
  RGB, but collides twice as often (6.6% vs 3.4%). The camera mainly buys obstacle avoidance.
- **Inserted boxes force vision.** Each episode, pallets, carton stacks, crates and poles appear at
  new places on the route. They exist in physics (kinematic bodies) and are drawn into the
  camera image where they are closer than the splat surface (ray-box intersection against the
  splat's depth, with shading, texture and a contact shadow). Their positions can only be known
  from the camera, so avoiding them must come from the image. The policy trained without boxes
  hits them (34% collisions when a box is on the route); fine-tuning with boxes is running.
- **Safety shield (evaluation, `mdp/safety_shield.py`)**: it uses the head depth (splat + boxes;
  on the robot, the head RealSense), treats non-floor points below head height inside the robot's
  swept path as obstacles, and caps speed at `(free distance - 0.3 m) / 0.7 s`. Turning is never
  limited. It cut collisions from 25% to 6% for the policy trained without boxes, at the cost of
  timeouts.

## 5. What the Gaussian splat contributes, and what comes from Flexion

The NuRec USDZ capture of the Linden warehouse contains both a Gaussian splat (appearance) and
a mesh (geometry) in the same frame. `scripts/splat/prepare_scene.py` straightens the scan
(floor to z = 0, aisles to the axes), cuts the mesh into a collision mesh, and builds the
walkable map, route fields and a 2M-gaussian subset.

- **Splat = what the robot sees.** Each step, every robot's camera pose (torso pose + mount
  offset, randomized per episode) is rendered by gsplat in one batch (224x126, 90 deg). The
  splat has no physics role. Its depth is used only to occlude inserted boxes and for the shield.
- **Mesh = what the robot touches.** Collisions, the walkable map, route distances and the critic
  scan all come from the same capture, so what is seen and what is hit agree.
- **Domain randomization** on the render (brightness, contrast, saturation, colour gain, noise,
  camera pitch and height) keeps the policy from overfitting to exact splat colours and artifacts.

Taken from Flexion's published recipe:
1. Train in a reconstruction of the real site: photoreal splat for vision, mesh for physics, from
   the same capture.
2. Hierarchy: the learned navigator outputs velocity commands, and a separate walker executes them.
3. Frozen, offline-pretrained image encoder plus heavy visual randomization; RL learns only a
   small network on top.
4. Many robots in one shared reconstruction instead of one copy per robot.
5. Evaluation on fixed start/goal pairs, each episode ending as success, collision, fall or timeout.

Added here (not from Flexion):
- batched gsplat rendering inside the RL loop;
- scan straightening and route (geodesic) fields;
- the route-progress reward and asymmetric critic;
- the blind and depth baselines;
- obstacle insertion into the splat image;
- the depth safety shield;
- the DINOv2/DINOv3 encoder comparison and figures (`scripts/splat/visualize_encoder.py`).

## 6. Results so far (fixed 1024 start/goal pairs unless noted)

| Policy | Test | Success | Collision | Fall | Timeout |
|---|---|---|---|---|---|
| shortest-path controller (upper bound for the walker) | scan only | 95.3% | 2.7% | 2.0% | 0% |
| RGB, DINOv2 (`rgb_main`, 1500 it) | scan only | 95.8% | 2.6% | 1.6% | 0% |
| blind (`blind_main`, 1500 it, last 50 training it) | scan only | 91.5% | 6.6% | 3.7% | 0% |
| RGB `rgb_main`, 48 episodes | boxes on route | 57% | 34% | 9% | 0% |
| RGB `rgb_main` + shield, 48 episodes | boxes on route | 37% | 9% | 3% | 51% |

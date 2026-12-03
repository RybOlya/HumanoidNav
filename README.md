# HumanoidNav

**[Project page](https://rybolya.github.io/HumanoidNav/) · [Slides](https://rybolya.github.io/HumanoidNav/presentation/) · [Videos](https://rybolya.github.io/HumanoidNav/#video)**

[![Project page](https://img.shields.io/badge/project-page-2a6f97)](https://rybolya.github.io/HumanoidNav/)
[![Slides](https://img.shields.io/badge/slides-reveal.js-1d2433)](https://rybolya.github.io/HumanoidNav/presentation/)

[![Teaser](docs/assets/img/fair_chase_045s.jpg)](https://rybolya.github.io/HumanoidNav/#video)

RGB-only navigation for the Unitree G1 humanoid in a photorealistic Gaussian-splat digital twin of a warehouse. A navigation policy is trained with RL in Isaac Lab on top of a frozen walking controller (the Isaac Lab G1 velocity policy or NVIDIA SONIC, the controller of the real G1), using a frozen DINOv3 image encoder and a bird's-eye-view (BEV) memory. The policy is evaluated on fixed route sets with boxes, walking people and a mobile robot, and compared with a classical Nav2 baseline. Master's thesis project, Lviv Polytechnic National University, 2026.

![Final evaluation scenarios](research/zapyska/figures/final_scenarios_en.png)

## Key results

Success rate over 360 identical routes (3 seeds × 120 episodes, 60 s timeout).

| Setting | Walker | Success |
|---|---|---|
| Boxes, people, mobile robot, realistic odometry noise (run 10) | Isaac Lab | 85.0 % |
| Same, fine-tuned for the real-robot walker, 0.4 m/s (run 22) | SONIC | 71.7 % (0 falls) |
| Realistic layout (boxes near racks, social-force people) | Isaac Lab / SONIC | 92.5 % / 90.0 % |

Per-run summaries are in `final_eval/**/*_eval.json` (episode-level data in `*_episodes.csv`).

## Project page

The static site lives in `docs/` (project page in `docs/index.html`, slides in `docs/presentation/`, compressed figures and clips in `docs/assets/`); no build step. To publish it: GitHub repository Settings → Pages → Source: *Deploy from a branch*, branch `main`, folder `/docs`. Preview locally with `python3 -m http.server -d docs 8000`.

## Repository layout

| Path | Contents |
|---|---|
| `source/humanoidnav_tasks/` | Isaac Lab extension: G1 navigation tasks, splat rendering, encoder, BEV memory, rewards |
| `scripts/splat/` | Scene preparation, evaluation (`eval_nav.py`), plotting, training/eval launch scripts |
| `scripts/sonic/` | SONIC walker setup and model conversion |
| `scripts/nav2/` | Nav2 / slam_toolbox baseline (separate pixi env) |
| `research/` | Experiment knobs (`warehouse_knobs.py`), method notes, thesis and article build scripts |
| `docs/` | Project page and slides (GitHub Pages) |
| `final_eval/` | Final evaluation summaries (JSON/CSV) |
| `assets/` | Scene alignment and walker policies |
| `patches/` | Local changes to Isaac Lab |
| `external/` | Isaac Lab (git submodule) |
| `apps/` | Isaac Sim kit app file |

## Setup

Requires Linux, an NVIDIA GPU and [pixi](https://pixi.sh).

```bash
git clone --recursive https://github.com/RybOlya/HumanoidNav.git
cd HumanoidNav
git -C external/IsaacLab apply ../../patches/isaaclab_local.patch
pixi install
pixi run install-isaaclab-rl
pixi run install-humanoidnav-tasks
pixi run check-gpu
```

The warehouse splat scene is not included (only `assets/scenes/linden_warehouse/alignment.json`); place it under `assets/scenes/linden_warehouse/` and run `scripts/splat/prepare_scene.py`. For SONIC, see `scripts/sonic/setup_sonic.sh`.

## Training and evaluation

Experiments are configured through `WH_*` environment variables defined in `research/warehouse_knobs.py`; the launch scripts in `scripts/splat/` (e.g. `run24.sh`, `isaac_seeds.sh`, `eval_sonic.sh`) show complete configurations.

```bash
# evaluate a checkpoint on 120 routes
pixi run isaacsim-python scripts/splat/eval_nav.py --headless --num_envs 16 --episodes 120 \
    --obstacle_prob 1.0 --checkpoint logs/rsl_rl/g1_warehouse_nav/<run>/model_<N>.pt
```

### Nav2 baseline

`scripts/nav2/run_nav2.sh` maps the empty warehouse with slam_toolbox, then runs AMCL + Nav2 over the same evaluation routes through `scripts/splat/nav2_bridge.py`:

```bash
scripts/nav2/run_nav2.sh map  isaac final_eval/nav2/map_isaac
scripts/nav2/run_nav2.sh eval isaac final_eval/nav2/eval_isaac final_eval/nav2/map_isaac 11 120
```

## Citation

```bibtex
@mastersthesis{rybenchuk2026humanoidnav,
  author = {Olha Rybenchuk},
  title  = {RGB Navigation of a Humanoid Robot in a Gaussian-Splat Digital Twin of a Warehouse},
  school = {Lviv Polytechnic National University},
  year   = {2026}
}
```

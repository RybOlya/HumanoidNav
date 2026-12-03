#!/bin/bash
# Set the robot's goals yourself on a top-down map of the warehouse.
#   scripts/splat/map_goals.sh [isaac|sonic] [realistic|stress] [fast|side|full]
# fast (default, real time): map only. side (~0.6x real time: Isaac renders the robot body): + live side view.
# full: + side view, the camera / memory / hazard window and their videos.
# Operator window: map with tools (goal, low box, tote, bollard, pallet), live side view; q or Esc quits.
# Camera / memory / hazard window opens alongside; the video is saved to /tmp/map_goals/.
cd "$(dirname "$0")/../.."
walker=${1:-isaac}; layout=${2:-realistic}; mode=${3:-fast}
for v in $(env | grep -oE '^WH_[A-Z_0-9]+'); do unset "$v"; done
if [ "$walker" = sonic ]; then
  set -a; . research/warehouse/sonic_run22.env; set +a
  ckpt=logs/rsl_rl/g1_warehouse_nav/2026-11-17_23-18-27_rgb_dinov3_sonic_body/model_9044.pt
else
  set -a; . research/warehouse/isaac_run10.env; set +a
  ckpt=logs/rsl_rl/g1_warehouse_nav/2026-10-01_22-55-04_rgb_dinov3_dock_10cm/model_3550.pt
fi
export WH_DYNAMIC_MODEL=sfm WH_PEOPLE_SPRITES=1 WH_SCENE_LAYOUT=$layout WH_PERSON_SPEED='[0.6, 1.3]' \
       WH_AMR_SPEED='[0.3, 0.8]' WH_CROWD_LEVEL_INIT=1.0 WH_BOX_PHOTO_PROB=0.0 WH_NUM_ENVS=1
if [ "$mode" = full ]; then
  extra="--live --record 100000 --chase side --chase_res 960x720 --chase_fps 10"
elif [ "$mode" = side ]; then
  extra="--chase side --chase_res 640x480 --chase_fps 5 --chase_gaussians 2500000"
else
  extra=""
fi
pixi run isaacsim-python scripts/splat/eval_nav.py --headless --num_envs 1 --obstacle_prob 1.0 \
  --checkpoint "$ckpt" --waypoints 1000 --click_map --timeout_s 90 $extra \
  --stills_every 100000 \
  --out /tmp/map_goals --tag "_${walker}_${layout}"

#!/usr/bin/env bash
# Run 10 model_3550 on the Isaac Lab walker with calm traffic: 120-route eval (seed 11, camera video) and
# two 1080p chase videos.
#   scripts/train_tmux.sh isaac research/warehouse/isaac_proof.log scripts/splat/isaac_proof.sh
set -u
cd "$(dirname "$0")/../.."
E=research/warehouse/isaac_run10.env
CK=logs/rsl_rl/g1_warehouse_nav/2026-10-01_22-55-04_rgb_dinov3_dock_10cm/model_3550.pt
OUT=research/warehouse/final_eval/isaac10_calm
SC=research/warehouse/showcase
CALM=(WH_PERSON_SPEED='[0.4, 0.8]' WH_AMR_SPEED='[0.3, 0.6]' WH_DYNAMIC_ATTENTIVE=1.0 WH_DYNAMIC_HEAD_ON=0.3
      WH_DYNAMIC_MIN_AHEAD=4.0 WH_DYNAMIC_REACT=0.0 WH_CROWD_LEVEL_INIT=1.0 WH_BOX_PHOTO_PROB=0.0)
src() { for v in $(env | grep -oE '^WH_[A-Z_0-9]+'); do unset "$v"; done; set -a; . "$E"; set +a; export "${CALM[@]}"; }
mkdir -p "$OUT"
src; export WH_NUM_ENVS=16
timeout 2700 pixi run isaacsim-python scripts/splat/eval_nav.py --headless --num_envs 16 --episodes 120 \
  --obstacle_prob 1.0 --seed 11 --out "$OUT" --checkpoint "$CK" --tag _i10_calm_s11 --record 3000 < /dev/null
echo "== done eval $(date +%H:%M)"
for v in "chase 3" "side 7"; do
  set -- $v
  src; export WH_NUM_ENVS=1
  timeout 2400 pixi run isaacsim-python scripts/splat/eval_nav.py --headless --num_envs 1 --waypoints 5 \
    --obstacle_prob 1.0 --seed "$2" --new_obstacles --checkpoint "$CK" --out "$SC" --tag "_i10_$1_$2" \
    --chase "$1" --chase_res 1920x1080 --stills_every 5 < /dev/null
  echo "== done video $1 $2 $(date +%H:%M)"
done
echo "== finished $(date +%T)"

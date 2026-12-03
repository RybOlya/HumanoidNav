#!/usr/bin/env bash
# Run 10 model_3550 capped at 0.6 m/s forward at evaluation (no fine-tuning), same routes as isaac_trace.sh:
# 120 routes (seed 11) and one 8-goal chained run (seed 3).
#   scripts/train_tmux.sh trace research/warehouse/isaac_trace.log scripts/splat/isaac_trace.sh
set -u
cd "$(dirname "$0")/../.."
E=research/warehouse/isaac_run10.env
CK=logs/rsl_rl/g1_warehouse_nav/2026-10-01_22-55-04_rgb_dinov3_dock_10cm/model_3550.pt
OUT=research/warehouse/final_eval/isaac10_slow06
CALM=(WH_PERSON_SPEED='[0.4, 0.8]' WH_AMR_SPEED='[0.3, 0.6]' WH_DYNAMIC_ATTENTIVE=1.0 WH_DYNAMIC_HEAD_ON=0.3
      WH_DYNAMIC_MIN_AHEAD=4.0 WH_DYNAMIC_REACT=0.0 WH_CROWD_LEVEL_INIT=1.0 WH_BOX_PHOTO_PROB=0.0 WH_CMD_CLIP_MAX='[0.6, 0.5, 1.0]')
src() { for v in $(env | grep -oE '^WH_[A-Z_0-9]+'); do unset "$v"; done; set -a; . "$E"; set +a; export "${CALM[@]}"; }
mkdir -p "$OUT"
src; export WH_NUM_ENVS=16
timeout 2700 pixi run isaacsim-python scripts/splat/eval_nav.py --headless --num_envs 16 --episodes 120 \
  --obstacle_prob 1.0 --seed 11 --out "$OUT" --checkpoint "$CK" --tag _i10_slow06_s11 --trace < /dev/null
echo "== done eval $(date +%H:%M)"
src; export WH_NUM_ENVS=1
timeout 2400 pixi run isaacsim-python scripts/splat/eval_nav.py --headless --num_envs 1 --waypoints 8 \
  --obstacle_prob 1.0 --seed 3 --new_obstacles --checkpoint "$CK" --out "$OUT" --tag _i10_slow06_wp3 --trace \
  --record 100000 < /dev/null
echo "== finished $(date +%T)"

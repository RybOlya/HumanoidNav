#!/usr/bin/env bash
# Run 10 model_3550, calm traffic, seeds 12-13 at the original 1.0 m/s cap and at 0.6 m/s (no fine-tuning).
#   scripts/train_tmux.sh seeds research/warehouse/isaac_seeds.log scripts/splat/isaac_seeds.sh
set -u
cd "$(dirname "$0")/../.."
E=research/warehouse/isaac_run10.env
CK=logs/rsl_rl/g1_warehouse_nav/2026-10-01_22-55-04_rgb_dinov3_dock_10cm/model_3550.pt
CALM=(WH_PERSON_SPEED='[0.4, 0.8]' WH_AMR_SPEED='[0.3, 0.6]' WH_DYNAMIC_ATTENTIVE=1.0 WH_DYNAMIC_HEAD_ON=0.3
      WH_DYNAMIC_MIN_AHEAD=4.0 WH_DYNAMIC_REACT=0.0 WH_CROWD_LEVEL_INIT=1.0 WH_BOX_PHOTO_PROB=0.0 WH_NUM_ENVS=16)
for s in 12 13; do
  for cap in 1.0 0.6; do
    for v in $(env | grep -oE '^WH_[A-Z_0-9]+'); do unset "$v"; done; set -a; . "$E"; set +a; export "${CALM[@]}"
    out=research/warehouse/final_eval/isaac10_trace tag=_i10_s$s
    [ $cap = 0.6 ] && { export WH_CMD_CLIP_MAX='[0.6, 0.5, 1.0]'; out=research/warehouse/final_eval/isaac10_slow06; tag=_i10_slow06_s$s; }
    timeout 1200 pixi run isaacsim-python scripts/splat/eval_nav.py --headless --num_envs 16 --episodes 120 \
      --obstacle_prob 1.0 --seed $s --out "$out" --checkpoint "$CK" --tag "$tag" < /dev/null
    echo "== $(date +%T) done seed $s cap $cap"
  done
done
echo "== finished $(date +%T)"

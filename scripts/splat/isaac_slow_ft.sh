#!/usr/bin/env bash
# Run 10 model_3550 fine-tuned with the forward command capped at 0.6 m/s (Isaac Lab walker), 150 iterations,
# then the calm-traffic benchmark on seeds 11-13 (seed 11 traced) and the 8-goal chained run (seed 3).
# Waits for running evaluations (isaac_slow.sh) to finish first.
#   scripts/train_tmux.sh slowft research/warehouse/isaac_slow_ft.log scripts/splat/isaac_slow_ft.sh
set -u
cd "$(dirname "$0")/../.."
while pgrep -f "^[^ ]*python[^ ]* .*(eval_nav|train).py" > /dev/null; do sleep 30; done
L=logs/rsl_rl/g1_warehouse_nav
E=research/warehouse/isaac_run10.env
SLOW=(WH_CMD_CLIP_MAX='[0.6, 0.5, 1.0]')
CALM=(WH_PERSON_SPEED='[0.4, 0.8]' WH_AMR_SPEED='[0.3, 0.6]' WH_DYNAMIC_ATTENTIVE=1.0 WH_DYNAMIC_HEAD_ON=0.3
      WH_DYNAMIC_MIN_AHEAD=4.0 WH_DYNAMIC_REACT=0.0 WH_CROWD_LEVEL_INIT=1.0 WH_BOX_PHOTO_PROB=0.0)
src() { for v in $(env | grep -oE '^WH_[A-Z_0-9]+'); do unset "$v"; done; set -a; . "$E"; set +a; export "${SLOW[@]}"; }

echo "== $(date +%T) fine-tuning 150 iterations from run 10 model_3550 at 0.6 m/s"
src
timeout 5400 pixi run isaacsim-python external/IsaacLab/scripts/reinforcement_learning/train.py --rl_library rsl_rl \
  --task Isaac-Navigation-Warehouse-G1-v0 --headless --max_iterations 150 --run_name rgb_dinov3_slow06 \
  --resume --load_run 2026-10-01_22-55-04_rgb_dinov3_dock_10cm --checkpoint model_3550.pt < /dev/null
R=$(ls -d $L/*_rgb_dinov3_slow06 | tail -1)
CK=$(ls $R/model_*.pt | sort -V | tail -1)
echo "== $(date +%T) training done: $CK"

OUT=research/warehouse/final_eval/isaac10_slowft
mkdir -p "$OUT"
for s in 11 12 13; do
  tr=""; [ $s = 11 ] && tr="--trace"
  src; export "${CALM[@]}" WH_NUM_ENVS=16
  timeout 1800 pixi run isaacsim-python scripts/splat/eval_nav.py --headless --num_envs 16 --episodes 120 \
    --obstacle_prob 1.0 --seed $s --out "$OUT" --checkpoint "$CK" --tag _i10ft_s$s $tr < /dev/null
  echo "== $(date +%T) done eval seed $s"
done
src; export "${CALM[@]}" WH_NUM_ENVS=1
timeout 1800 pixi run isaacsim-python scripts/splat/eval_nav.py --headless --num_envs 1 --waypoints 8 \
  --obstacle_prob 1.0 --seed 3 --new_obstacles --checkpoint "$CK" --out "$OUT" --tag _i10ft_wp3 --trace \
  --record 100000 < /dev/null
echo "== finished $(date +%T)"

#!/usr/bin/env bash
# Eval-only runs for the thesis figures (about 3 h on one GPU):
#   1. run 20 on the 360-route SONIC benchmark, shield off and on
#   2. memory ablation on 360 routes (old walker): model_2850 (no memory) vs model_3200 (BEV memory)
#   3. run 22 without moving agents, same routes: what people and the AMR cost
#   4. run 22 seed 11 with --trace: trajectories and time to collision
#
#   scripts/train_tmux.sh thesis_runs research/zapyska/thesis_runs.log research/zapyska/thesis_runs.sh
set -u
cd "$(dirname "$0")/../.."
L=logs/rsl_rl/g1_warehouse_nav
EV=research/warehouse/final_eval
R22=$L/2026-11-17_23-18-27_rgb_dinov3_sonic_body/model_9044.pt

ev() {  # env file ("" for none), checkpoint, tag, seed, out, extra args, then KEY=VAL env
  local envf=$1 ck=$2 tag=$3 s=$4 out=$5 extra=$6; shift 6
  for v in $(env | grep -oE '^WH_[A-Z_0-9]+'); do unset "$v"; done
  [ -n "$envf" ] && { set -a; . "$envf"; set +a; }
  export "$@"
  mkdir -p "$out"
  timeout 2700 pixi run isaacsim-python scripts/splat/eval_nav.py --headless --num_envs 16 --episodes 120 \
    --obstacle_prob 1.0 --seed "$s" --out "$out" --checkpoint "$ck" --tag "_${tag}_s$s" $extra < /dev/null &
  local pid=$! f="$out/policy_${tag}_s${s}_eval.json"
  while kill -0 $pid 2>/dev/null; do
    if [ -f "$f" ] && [ $(( $(date +%s) - $(stat -c %Y "$f") )) -gt 90 ]; then
      pkill -9 -f "eval_nav.py.*--tag _${tag}_s$s"; break
    fi
    sleep 15
  done
  wait $pid
  echo "== done $tag s$s"
}

SONIC_BENCH=(WH_NUM_ENVS=16 WH_CROWD_LEVEL_INIT=1.0 WH_DYNAMIC_REACT=0.0 WH_SOFT_CONTACT_STEPS=0 WH_BOX_PHOTO_PROB=0.0)
OLD_BENCH=(WH_SMALL_BOXES=4 "WH_GOAL_DIST_RANGE=[2.0, 16.0]" WH_EPISODE_S=45 WH_OBS_MODE=rgb WH_RENDER_CHUNK=4)

# 1. run 20
scripts/splat/eval_sonic.sh research/warehouse/sonic_run20.env \
  $L/2026-10-18_23-12-45_rgb_dinov3_sonic_shieldcost/model_8045.pt m20 $EV/sonic20

# 2. memory ablation, 360 routes
for s in 11 12 13; do
  ev "" $L/2026-09-29_21-20-08_rgb_route_overnight/model_2850.pt m2850 $s $EV/memory360 "" "${OLD_BENCH[@]}"
  ev "" $L/2026-09-30_01-16-13_rgb_bev_memory_warm/model_3200.pt m3200 $s $EV/memory360 "" "${OLD_BENCH[@]}" WH_MEMORY=bev
done

# 3. run 22 without people and AMR
for s in 11 12 13; do
  ev research/warehouse/sonic_run22.env $R22 m22_static $s $EV/sonic22_static "" "${SONIC_BENCH[@]}" WH_HAZARD_SHIELD=0 WH_DYNAMIC=0
done

# 4. run 22 trace
ev research/warehouse/sonic_run22.env $R22 m22_trace 11 $EV/sonic22_trace "--trace" "${SONIC_BENCH[@]}" WH_HAZARD_SHIELD=0

echo "== thesis runs finished"

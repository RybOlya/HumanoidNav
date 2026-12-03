#!/usr/bin/env bash
# Overnight eval runs for the thesis and the slides (about 5 h on one GPU):
#   1. run 22 without moving agents (what people and the AMR cost)
#   2. "fair-start" benchmark: agents start >= 6 m ahead, boxes >= 2 m ahead, 30 % head-on, half sidestep;
#      runs 22 (shield off / on) and 21, so no route opens with an unavoidable encounter
#   3. traces of run 22 on both benchmarks (trajectories, time to collision)
#   4. showcase videos of run 22 on the fair-start settings, chase and side cameras, 1080p
#
#   tmux new -d -s night 'bash research/zapyska/night_runs.sh 2>&1 | tee research/zapyska/night_runs.log'
set -u
cd "$(dirname "$0")/../.."
L=logs/rsl_rl/g1_warehouse_nav
EV=research/warehouse/final_eval
SC=research/warehouse/showcase
R22=$L/2026-11-17_23-18-27_rgb_dinov3_sonic_body/model_9044.pt
R21=$L/2026-11-09_20-03-42_rgb_dinov3_sonic_snap/model_8045.pt

ev() {  # env file, checkpoint, tag, seed, out, extra args, then KEY=VAL env
  local envf=$1 ck=$2 tag=$3 s=$4 out=$5 extra=$6; shift 6
  local f="$out/policy_${tag}_s${s}_eval.json"
  [ -f "$f" ] && { echo "== skip $tag s$s"; return; }
  for v in $(env | grep -oE '^WH_[A-Z_0-9]+'); do unset "$v"; done
  set -a; . "$envf"; set +a
  export "$@"
  mkdir -p "$out"
  timeout 2700 pixi run isaacsim-python scripts/splat/eval_nav.py --headless --num_envs 16 --episodes 120 \
    --obstacle_prob 1.0 --seed "$s" --out "$out" --checkpoint "$ck" --tag "_${tag}_s$s" $extra < /dev/null &
  local pid=$!
  while kill -0 $pid 2>/dev/null; do
    if [ -f "$f" ] && [ $(( $(date +%s) - $(stat -c %Y "$f") )) -gt 90 ]; then
      pkill -9 -f "eval_nav.py.*--tag _${tag}_s$s"; break
    fi
    sleep 15
  done
  wait $pid
  echo "== done $tag s$s $(date +%H:%M)"
}

video() {  # checkpoint, tag, camera, seed
  local ck=$1 tag=$2 cam=$3 s=$4
  [ -f "$SC/policy_${tag}.mp4" ] && { echo "== skip video $tag"; return; }
  for v in $(env | grep -oE '^WH_[A-Z_0-9]+'); do unset "$v"; done
  set -a; . research/warehouse/sonic_run22.env; set +a
  export WH_NUM_ENVS=1 WH_HAZARD_SHIELD=0 "${FAIR[@]}"
  timeout 2400 pixi run isaacsim-python scripts/splat/eval_nav.py --headless --num_envs 1 --waypoints 5 \
    --obstacle_prob 1.0 --seed "$s" --new_obstacles --checkpoint "$ck" --out "$SC" --tag "_$tag" \
    --chase "$cam" --chase_res 1920x1080 --stills_every 5 < /dev/null
  echo "== done video $tag $(date +%H:%M)"
}

BENCH=(WH_NUM_ENVS=16 WH_CROWD_LEVEL_INIT=1.0 WH_DYNAMIC_REACT=0.0 WH_SOFT_CONTACT_STEPS=0 WH_BOX_PHOTO_PROB=0.0)
FAIR=(WH_DYNAMIC_MIN_AHEAD=6.0 WH_BOX_MIN_AHEAD=2.0 WH_DYNAMIC_HEAD_ON=0.3 WH_DYNAMIC_REACT=0.5
      WH_CROWD_LEVEL_INIT=1.0 WH_SOFT_CONTACT_STEPS=0 WH_BOX_PHOTO_PROB=0.0 WH_NUM_ENVS=16)
E22=research/warehouse/sonic_run22.env
E21=research/warehouse/sonic_run21.env

# 1. no moving agents
for s in 11 12 13; do ev $E22 $R22 m22_static $s $EV/sonic22_static "" "${BENCH[@]}" WH_HAZARD_SHIELD=0 WH_DYNAMIC=0; done

# 2. fair-start benchmark
for s in 11 12 13; do
  rec=""; [ $s = 11 ] && rec="--record 3000"
  ev $E22 $R22 m22_fair $s $EV/sonic22_fair "$rec" "${FAIR[@]}" WH_HAZARD_SHIELD=0
done
for s in 11 12 13; do ev $E22 $R22 m22_fair_shield $s $EV/sonic22_fair "" "${FAIR[@]}" WH_HAZARD_SHIELD=1; done
for s in 11 12 13; do ev $E21 $R21 m21_fair $s $EV/sonic21_fair "" "${FAIR[@]}" WH_HAZARD_SHIELD=0; done

# 3. traces
ev $E22 $R22 m22_trace 11 $EV/sonic22_trace "--trace" "${BENCH[@]}" WH_HAZARD_SHIELD=0
ev $E22 $R22 m22_fair_trace 11 $EV/sonic22_trace "--trace" "${FAIR[@]}" WH_HAZARD_SHIELD=0

# 4. showcase videos
video $R22 r22_fair_chase chase 3
video $R22 r22_fair_side side 3
video $R22 r22_fair_chase_b chase 7

echo "== night runs finished $(date +%H:%M)"

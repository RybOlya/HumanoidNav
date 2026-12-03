#!/usr/bin/env bash
# Run 23 (see research/warehouse/sonic_run23.env): 3-iteration smoke test, 1000 iterations from Run 22
# model_9044, then the 360-route benchmark (shield off), the same routes without moving agents, and showcase
# videos. The benchmark keeps the old box placement (BOX_PASS_RADIUS=0.4) so results compare with runs 17-22.
#   scripts/train_tmux.sh run23 research/warehouse/run23.log scripts/splat/run23.sh
set -u
cd "$(dirname "$0")/../.."
while pgrep -f "^[^ ]*python[^ ]* .*(eval_nav|train).py" > /dev/null; do sleep 30; done
L=logs/rsl_rl/g1_warehouse_nav
E23=research/warehouse/sonic_run23.env
src() { for v in $(env | grep -oE '^WH_[A-Z_0-9]+'); do unset "$v"; done; set -a; . "$E23"; set +a; }
LOAD_RUN=2026-11-17_23-18-27_rgb_dinov3_sonic_body LOAD_CK=model_9044.pt ITERS=1000
# an interrupted Run 23: continue from its last checkpoint up to iteration 10044, no smoke test
PREV=$(ls -d $L/*_rgb_dinov3_sonic_tuck 2>/dev/null | tail -1)
if [ -n "$PREV" ] && ls $PREV/model_*.pt > /dev/null 2>&1; then
  LOAD_CK=$(basename "$(ls $PREV/model_*.pt | sort -V | tail -1)")
  LOAD_RUN=$(basename "$PREV") ITERS=$((10044 - ${LOAD_CK//[^0-9]/}))
  SKIP_SMOKE=1
fi
train() {  # run_name, iterations, extra env...
  local name=$1 it=$2; shift 2
  src; export "$@"
  pixi run isaacsim-python external/IsaacLab/scripts/reinforcement_learning/train.py --rl_library rsl_rl \
    --task Isaac-Navigation-Warehouse-G1-v0 --headless --max_iterations "$it" --run_name "$name" \
    --resume --load_run "$LOAD_RUN" --checkpoint "$LOAD_CK" < /dev/null
}
if [ -z "${SKIP_SMOKE:-}" ]; then
echo "== $(date +%T) smoke test"
train smoke23 3 WH_NUM_ENVS=16 > /tmp/smoke23.log 2>&1
if ! ls $L/*_smoke23/model_*.pt > /dev/null 2>&1; then
  echo "== smoke test failed, see /tmp/smoke23.log"; grep -n -A12 Traceback /tmp/smoke23.log | head -50; exit 1
fi
grep -E "Episode_Termination|limb_clearance|rack_clearance" /tmp/smoke23.log | sort -u | tail -12
rm -rf $L/*_smoke23
echo "== $(date +%T) smoke ok"
fi
echo "== $(date +%T) training $ITERS iterations from $LOAD_RUN/$LOAD_CK"
train rgb_dinov3_sonic_tuck "$ITERS"
echo "== $(date +%T) training done"

R23=$(ls -d $L/*_rgb_dinov3_sonic_tuck | tail -1)
CK=$(ls $R23/model_*.pt | sort -V | tail -1)
echo "== checkpoint $CK"
source <(sed -n '/^ev() {/,/^}/p' research/zapyska/night_runs.sh)
EV=research/warehouse/final_eval
# calm-traffic benchmark: same routes and boxes as runs 17-22, people as in sonic_run23.env
CALM=(WH_PERSON_SPEED='[0.4, 0.8]' WH_AMR_SPEED='[0.3, 0.6]' WH_DYNAMIC_ATTENTIVE=1.0 WH_DYNAMIC_HEAD_ON=0.3
      WH_DYNAMIC_MIN_AHEAD=4.0)
B=(WH_NUM_ENVS=16 WH_CROWD_LEVEL_INIT=1.0 WH_DYNAMIC_REACT=0.0 WH_SOFT_CONTACT_STEPS=0 WH_BOX_PHOTO_PROB=0.0
   WH_BOX_PASS_RADIUS=0.4 WH_HAZARD_SHIELD=0 "${CALM[@]}")
R22=$L/2026-11-17_23-18-27_rgb_dinov3_sonic_body/model_9044.pt
for s in 11 12 13; do ev research/warehouse/sonic_run22.env $R22 m22_calm $s $EV/sonic22_calm "" "${B[@]}"; done
for s in 11 12 13; do
  rec=""; [ $s = 11 ] && rec="--record 3000"
  ev $E23 "$CK" m23 $s $EV/sonic23 "$rec" "${B[@]}" WH_DOCK_LEVEL=1
done
for s in 11 12 13; do ev $E23 "$CK" m23_static $s $EV/sonic23 "" "${B[@]}" WH_DOCK_LEVEL=1 WH_DYNAMIC=0; done
ev $E23 "$CK" m23_trace 11 $EV/sonic23 "--trace" "${B[@]}" WH_DOCK_LEVEL=1

SC=research/warehouse/showcase
for v in "chase 3" "side 3" "chase 7"; do
  set -- $v
  src; export WH_NUM_ENVS=1 WH_HAZARD_SHIELD=0 WH_DOCK_LEVEL=1
  timeout 2400 pixi run isaacsim-python scripts/splat/eval_nav.py --headless --num_envs 1 --waypoints 5 \
    --obstacle_prob 1.0 --seed "$2" --new_obstacles --checkpoint "$CK" --out "$SC" --tag "_r23_$1_$2" \
    --chase "$1" --chase_res 1920x1080 --stills_every 5 < /dev/null
  echo "== done video $1 $2 $(date +%H:%M)"
done
echo "== run 23 finished $(date +%T)"

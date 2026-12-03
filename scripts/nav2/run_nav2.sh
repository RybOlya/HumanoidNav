#!/usr/bin/env bash
# Nav2 baseline, one phase per call.
#   run_nav2.sh map  <isaac|sonic> <out_dir>                      slam_toolbox maps the empty warehouse, saves map.yaml/pgm
#   run_nav2.sh eval <isaac|sonic> <out_dir> <map_dir> <seed> <episodes> [layout]   AMCL + Nav2 over the evaluation routes
set -u
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
NAV="$ROOT/scripts/nav2"
mode=$1 walker=$2 out=$3
mkdir -p "$out"; out=$(cd "$out" && pwd)
export ROS_DOMAIN_ID=77 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
nav() { (cd "$NAV" && pixi run "$@"); }
nav python make_params.py $walker $out/params.yaml > /dev/null
nav python make_slam_params.py $out/slam.yaml > /dev/null
cleanup() { pkill -f "ros2 launch" ; pkill -f slam_toolbox; pkill -f episode_helper; pkill -f eval_nav.py; pkill -f nav2_ ; pkill -f amcl; sleep 3; }
trap cleanup EXIT
cd "$ROOT"
for v in $(env | grep -oE '^WH_[A-Z_0-9]+'); do unset "$v"; done
envf=isaac_run10; [ $walker = sonic ] && envf=sonic_run22
set -a; . research/warehouse/$envf.env; set +a
export WH_NUM_ENVS=1 WH_DOCK_LEVEL=1
HL="--headless"; [ "${VIEW:-0}" = 1 ] && HL="--viz kit"     # VIEW=1: open the Isaac viewer
SYS_ROS="PYTHONPATH=/opt/ros/jazzy/lib/python3.12/site-packages LD_LIBRARY_PATH=/opt/ros/jazzy/lib:${LD_LIBRARY_PATH:-}"
if [ $mode = map ]; then
  export WH_DYNAMIC=0 WH_SMALL_BOXES=0 WH_OBSTACLE_PROB=0.0
  (cd "$NAV" && pixi run ros2 launch slam_toolbox online_async_launch.py use_sim_time:=true slam_params_file:=$out/slam.yaml > $out/slam.log 2>&1) &
  sleep 12
  env $SYS_ROS pixi run isaacsim-python scripts/splat/eval_nav.py $HL --num_envs 1 --controller nav2 --nav2_mode map \
      --obstacle_prob 0.0 --seed 1 --out $out --tag _map --map_goals ${MAP_GOALS:-14} < /dev/null > $out/sim_map.log 2>&1
  grep -q MAP_DONE $out/sim_map.log || { echo "mapping failed"; tail -20 $out/sim_map.log; exit 1; }
  (cd "$NAV" && pixi run ros2 run nav2_map_server map_saver_cli -f $out/map --ros-args -p use_sim_time:=true -p save_map_timeout:=20.0) > $out/saver.log 2>&1
  cp $out/nav2_map_map_origin.json $out/map_origin.json
  ls -la $out/map.*; grep MAP_DONE $out/sim_map.log
else
  mapdir=$(cd "$4" && pwd) seed=$5 eps=$6 layout=${7:-realistic}
  export WH_DYNAMIC_MODEL=sfm WH_PEOPLE_SPRITES=1 WH_SCENE_LAYOUT=$layout WH_PERSON_SPEED='[0.6, 1.3]' \
         WH_AMR_SPEED='[0.3, 0.8]' WH_CROWD_LEVEL_INIT=1.0 WH_BOX_PHOTO_PROB=0.0
  (cd "$NAV" && pixi run ros2 launch nav2_bringup bringup_launch.py map:=$mapdir/map.yaml params_file:=$out/params.yaml \
      use_sim_time:=true autostart:=true use_composition:=False > $out/nav2.log 2>&1) &
  (cd "$NAV" && pixi run python episode_helper.py > $out/helper.log 2>&1) &
  sleep 20
  tag=_${walker}_${layout}_s${seed}
  rec=""; [ $seed = 11 ] && rec="--record 1500"
  env $SYS_ROS pixi run isaacsim-python scripts/splat/eval_nav.py $HL --num_envs 1 --episodes $eps --obstacle_prob 1.0 \
      --controller nav2 --nav2_map_dir $mapdir --seed $seed --out $out --tag $tag --trace $rec < /dev/null > $out/log${tag}.txt 2>&1
  grep -o '"success_rate[^,]*,[^,]*,[^,]*,[^,]*' $out/log${tag}.txt | head -1
fi

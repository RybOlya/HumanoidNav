"""Nav2 parameters for the G1 walkers: nav2_bringup's defaults patched for sim time, a 5 Hz control loop (the
navigator's own rate), the walker's velocity limits, the dock tolerances of the evaluation and the head-lidar scan.
Usage: make_params.py <isaac|sonic> <out.yaml>   (run inside the nav2 pixi environment)"""
import os
import sys

import yaml

walker, out = sys.argv[1], sys.argv[2]
LIM = {  # vx_max, vx_min, vy_max, wz_max, goal xy [m], goal yaw [rad]: inside the dock tolerance of the env
    "isaac": dict(vx=0.8, vxmin=0.0, vy=0.4, wz=1.0, xy=0.07, yaw=0.20),
    "sonic": dict(vx=0.4, vxmin=-0.1, vy=0.25, wz=0.8, xy=0.18, yaw=0.30),
}[walker]
src = os.path.join(os.environ["CONDA_PREFIX"], "share/nav2_bringup/params/nav2_params.yaml")
P = yaml.safe_load(open(src))


def walk(d):
    if isinstance(d, dict):
        for k in list(d):
            if k == "use_sim_time":
                d[k] = True
            walk(d[k])
    elif isinstance(d, list):
        for x in d:
            walk(x)


walk(P)
for node in P.values():
    if isinstance(node, dict) and "ros__parameters" in node:
        node["ros__parameters"]["use_sim_time"] = True

c = P["controller_server"]["ros__parameters"]
c["controller_frequency"] = 5.0
c["min_x_velocity_threshold"] = 0.001
c["min_y_velocity_threshold"] = 0.001
c["progress_checker"]["required_movement_radius"] = 0.3
c["progress_checker"]["movement_time_allowance"] = 15.0
g = c["general_goal_checker"]
g["xy_goal_tolerance"], g["yaw_goal_tolerance"] = LIM["xy"], LIM["yaw"]
f = c["FollowPath"]
f.update(time_steps=15, model_dt=0.2, batch_size=2000, ax_max=1.5, ax_min=-1.5, ay_max=1.5, ay_min=-1.5, az_max=2.0,
         vx_std=0.15, vy_std=0.1, wz_std=0.3, vx_max=LIM["vx"], vx_min=LIM["vxmin"], vy_max=LIM["vy"],
         wz_max=LIM["wz"], motion_model="Omni", visualize=False)
f["PreferForwardCritic"]["enabled"] = True
f["CostCritic"]["consider_footprint"] = True
f["GoalCritic"]["threshold_to_consider"] = 1.0

for name in ("local_costmap", "global_costmap"):
    cm = P[name][name]["ros__parameters"]
    cm.pop("robot_radius", None)
    cm["footprint"] = "[[0.28, 0.25], [0.28, -0.25], [-0.28, -0.25], [-0.28, 0.25]]"
    cm["update_frequency"] = 5.0 if name == "local_costmap" else 2.0
    layer = "voxel_layer" if name == "local_costmap" else "obstacle_layer"
    sc = cm[layer]["scan"]
    sc.update(obstacle_max_range=6.0, raytrace_max_range=7.0, obstacle_min_range=0.15, max_obstacle_height=1.8)
    cm["inflation_layer"]["inflation_radius"] = 0.55
    cm["inflation_layer"]["cost_scaling_factor"] = 4.0
P["local_costmap"]["local_costmap"]["ros__parameters"].update(width=5, height=5)
P["global_costmap"]["global_costmap"]["ros__parameters"]["track_unknown_space"] = False

vs = P["velocity_smoother"]["ros__parameters"]
vs.update(smoothing_frequency=10.0, max_velocity=[LIM["vx"], LIM["vy"], LIM["wz"]],
          min_velocity=[LIM["vxmin"], -LIM["vy"], -LIM["wz"]], max_accel=[1.5, 1.5, 2.0], max_decel=[-2.0, -2.0, -2.5])
cmn = P["collision_monitor"]["ros__parameters"]
cmn["base_frame_id"] = "base_link"
cmn["scan"].update(min_height=0.0, max_height=3.0)
P["amcl"]["ros__parameters"].update(scan_topic="scan", base_frame_id="base_link", odom_frame_id="odom",
                                    set_initial_pose=False, update_min_d=0.05, update_min_a=0.05, min_particles=500,
                                    max_particles=2000, alpha1=0.15, alpha2=0.15, alpha3=0.15, alpha4=0.15,
                                    laser_max_range=9.0, max_beams=120)
if os.environ.get("NAV2_GT", "0") == "1":     # the simulator publishes map -> odom from the true pose
    P["amcl"]["ros__parameters"]["tf_broadcast"] = False
for name in ("local_costmap", "global_costmap"):
    P[name][name]["ros__parameters"]["footprint_padding"] = 0.05
P["bt_navigator"]["ros__parameters"]["global_frame"] = "map"
P["bt_navigator"]["ros__parameters"]["robot_base_frame"] = "base_link"
yaml.safe_dump(P, open(out, "w"), sort_keys=False)
print("wrote", out)

"""slam_toolbox parameters for the head-lidar scan: the online async defaults with sim time and our frames."""
import os
import sys

import yaml

P = yaml.safe_load(open(os.path.join(os.environ["CONDA_PREFIX"], "share/slam_toolbox/config/mapper_params_online_async.yaml")))
a = P["slam_toolbox"]["ros__parameters"]
a.update(use_sim_time=True, odom_frame="odom", map_frame="map", base_frame="base_link", scan_topic="/scan", mode="mapping",
         resolution=0.05, max_laser_range=9.0, minimum_travel_distance=0.15, minimum_travel_heading=0.15,
         map_update_interval=2.0, transform_publish_period=0.05, throttle_scans=1, scan_queue_size=20,
         minimum_time_interval=0.2, do_loop_closing=True)
yaml.safe_dump(P, open(sys.argv[1], "w"), sort_keys=False)

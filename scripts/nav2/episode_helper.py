"""Clears Nav2's costmaps when the simulator starts a new episode (/sim/reset). Run inside the nav2 pixi env."""
import rclpy
from nav2_msgs.srv import ClearEntireCostmap
from rclpy.node import Node
from std_msgs.msg import Empty


class Helper(Node):
    def __init__(self):
        super().__init__("episode_helper", parameter_overrides=[rclpy.parameter.Parameter("use_sim_time", value=True)])
        self.cl = [self.create_client(ClearEntireCostmap, f"/{n}/clear_entirely_{n}") for n in ("local_costmap", "global_costmap")]
        self.create_subscription(Empty, "/sim/reset", self.on_reset, 10)

    def on_reset(self, _):
        for c in self.cl:
            if c.service_is_ready():
                c.call_async(ClearEntireCostmap.Request())


rclpy.init()
rclpy.spin(Helper())

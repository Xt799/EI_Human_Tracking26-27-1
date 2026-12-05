#!/usr/bin/env python3
"""Print live send_pos_2.py messages as one JSON object per line.

Connect both machines to the same LAN and activate the same ROS 2 distribution
on each. In both launch terminals, use the same ROS_DOMAIN_ID (default 0).
On Jazzy with DDS, unset ROS_LOCALHOST_ONLY and set
ROS_AUTOMATIC_DISCOVERY_RANGE=SUBNET. On Humble, set ROS_LOCALHOST_ONLY=0.

Start send_pos_2.py on the camera machine. On the receiving machine, run
`python3 subscribe_positions.py` with ROS 2's Python. Press Ctrl+C to stop.
"""

import json
import sys
from functools import partial
from uuid import uuid4

import rclpy
from geometry_msgs.msg import Pose2D
from rclpy.executors import ExternalShutdownException


def print_pose(topic: str, message: Pose2D) -> None:
    print(json.dumps({
        "topic": topic,
        "x": message.x,
        "y": message.y,
        "theta": message.theta,
    }), flush=True)


def main() -> None:
    rclpy.init()
    node = rclpy.create_node(f"cap_position_listener_{uuid4().hex[:8]}")
    try:
        for topic in ("/robot_position", "/toy_pose"):
            node.create_subscription(Pose2D, topic, partial(print_pose, topic), 10)
        print("Listening for /robot_position and /toy_pose. Press Ctrl+C to stop.",
              file=sys.stderr)
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()

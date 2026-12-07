#!/usr/bin/env bash
set -e
cd -- "$(dirname -- "$0")"
source /opt/ros/jazzy/setup.bash
export ROS_DOMAIN_ID=87
export ROS_LOCALHOST_ONLY=1
exec python3 test_ros_bridge.py "$@"

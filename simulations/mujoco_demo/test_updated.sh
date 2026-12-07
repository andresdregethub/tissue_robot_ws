#!/usr/bin/env bash
set -e
cd -- "$(dirname -- "$0")"
source /opt/ros/jazzy/setup.bash
export ROS_DOMAIN_ID=86 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
vision="$(cd ../.. && pwd)/src/vision_system"
export FACE_MODEL="$vision/models/face_landmarker.task"
export HAND_MODEL="$vision/models/hand_landmarker.task"
python="${1:-$HOME/.venvs/achoo-bot/bin/python}"
exec "$python" test_updated_perception.py

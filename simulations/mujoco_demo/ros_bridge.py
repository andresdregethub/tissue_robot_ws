"""Forward the team's combined MediaPipe/YAMNet ROS event to Windows MuJoCo."""
import argparse,time
from pathlib import Path
import rclpy
from std_msgs.msg import Bool
import events

def main():
    p=argparse.ArgumentParser();p.add_argument('--event-file',type=Path);p.add_argument('--cooldown',type=float,default=8);args=p.parse_args()
    if args.event_file:events.FLAG=args.event_file
    rclpy.init();node=rclpy.create_node('achoo_mujoco_perception_bridge')
    previous=False;last=-float('inf')
    def detected(message):
        nonlocal previous,last
        rising=message.data and not previous;previous=message.data;now=time.monotonic()
        if rising and now-last>=args.cooldown:
            events.send(source='team_mediapipe_yamnet_ros');last=now
            print('Team perception trigger -> MuJoCo',flush=True)
    node.create_subscription(Bool,'/perception/sneeze_detected',detected,10)
    print('Bridge ready: /perception/sneeze_detected -> '+str(events.FLAG),flush=True)
    try:rclpy.spin(node)
    except KeyboardInterrupt:pass
    finally:
        node.destroy_node()
        if rclpy.ok():rclpy.shutdown()
if __name__=='__main__':main()

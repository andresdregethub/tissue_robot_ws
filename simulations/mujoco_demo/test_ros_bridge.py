"""ROS integration test. Sends synthetic Bool messages, not actual sneeze audio."""
import argparse,os,signal,subprocess,time,json
from pathlib import Path
import rclpy
from std_msgs.msg import Bool
ROOT=Path(__file__).resolve().parent
def main():
    p=argparse.ArgumentParser();p.add_argument('--drive-arm',action='store_true');args=p.parse_args()
    path=ROOT/('sneeze.json' if args.drive_arm else 'bridge_test_event.json')
    path.unlink(missing_ok=True)
    process=subprocess.Popen(['python3','ros_bridge.py','--event-file',str(path),'--cooldown','0'])
    rclpy.init();node=rclpy.create_node('achoo_bridge_integration_test');pub=node.create_publisher(Bool,'/perception/sneeze_detected',10)
    def publish(value,seconds):
        until=time.monotonic()+seconds
        while time.monotonic()<until:pub.publish(Bool(data=value));rclpy.spin_once(node,timeout_sec=.05)
    try:
        deadline=time.monotonic()+10
        while pub.get_subscription_count()<1 and time.monotonic()<deadline:rclpy.spin_once(node,timeout_sec=.1)
        assert pub.get_subscription_count()>0,'Bridge did not subscribe'
        publish(False,.3);publish(True,1)
        if not args.drive_arm:
            assert path.exists(),'No trigger file'
            original=path.read_text();data=json.loads(original);assert data['source']=='team_mediapipe_yamnet_ros' and data['hand_uv'] is None
            path.unlink();publish(True,.6);assert not path.exists(),'Repeated True generated duplicate event'
            publish(False,.3);publish(True,.5);assert path.exists(),'False-to-True did not rearm'
            path.unlink()
            print('PASS: ROS forwarding, source/schema, repeated-True suppression, false-to-true rearm',flush=True)
        else:print('Sent synthetic ROS trigger for Windows MuJoCo integration test.',flush=True)
    finally:
        node.destroy_node();rclpy.shutdown();process.send_signal(signal.SIGINT);process.wait(timeout=5)
if __name__=='__main__':main()

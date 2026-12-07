"""Exercise updated monitor/model startup, cue matching, and ROS event rearming.

No microphone/webcam capture; synthetic messages and local test ports only.
"""
import os,sys,time,json,subprocess,signal,threading
from pathlib import Path
from collections import deque
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT.parents[1]))
os.environ.update(CAMERA_PORT='19999',AUDIO_PORT='19998',SHOW_WINDOW='0',WRITE_LEGACY_FLAG='0',USE_ROS='1')
import sneeze_monitor as monitor
import numpy as np

def main():
    assert monitor.SNEEZE_THRESHOLD==.05
    model,si,ci=monitor.load_yamnet();print('PASS: YAMNet loaded and warmed up',flush=True)
    detector=monitor.Vision();detector.hand_samples=deque([(100.,.2,.3),(101.,.4,.5)])
    assert detector.nearest_hand_sample(100.8)==(101.,.4,.5)
    assert detector.nearest_hand_sample(104.) is None;detector.close()
    print('PASS: MediaPipe models loaded and temporal cue matching',flush=True)
    frames=monitor.LatestFrame();frames.put((1,b'old'));frames.put((2,b'new'));assert frames.get(.1)==(2,b'new');assert frames.get(.01) is None
    print('PASS: newest-frame behavior',flush=True)
    path=ROOT/'updated_bridge_test.json';path.unlink(missing_ok=True)
    bridge=subprocess.Popen(['python3',str(ROOT/'ros_bridge.py'),'--event-file',str(path),'--cooldown','0'])
    ros=monitor.RosBridge()
    try:
        assert ros.ok
        deadline=time.monotonic()+10
        while ros.pub['event'].get_subscription_count()<1 and time.monotonic()<deadline:time.sleep(.05)
        assert ros.pub['event'].get_subscription_count()>0
        for _ in range(2):
            ros.event();deadline=time.monotonic()+3
            while not path.exists() and time.monotonic()<deadline:time.sleep(.02)
            assert json.loads(path.read_text())['source']=='team_mediapipe_yamnet_ros';path.unlink();time.sleep(.2)
        print('PASS: two successive detector events independently forwarded to MuJoCo',flush=True)
    finally:
        ros.close();bridge.send_signal(signal.SIGINT);bridge.wait(timeout=5);path.unlink(missing_ok=True)
if __name__=='__main__':main()

"""Windows supervisor for the existing WSL perception and Windows senders."""
import argparse,json,os,subprocess,time,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def main():
    p=argparse.ArgumentParser();p.add_argument('--distro',default='Ubuntu');p.add_argument('--user');p.add_argument('--vision-python');p.add_argument('--sender-python',type=Path,default=Path(sys.executable));p.add_argument('--mic-device',type=int);p.add_argument('--threshold',type=float,default=.05);p.add_argument('--check',action='store_true');args=p.parse_args()
    wsl=['wsl.exe','-d',args.distro]
    if args.user:wsl+=['-u',args.user]
    sender_root=ROOT.parents[1]
    for path in [args.sender_python,sender_root/'camera_sender.py',sender_root/'mic_sender.py']:
        if not path.is_file():raise FileNotFoundError(path)
    linux_root=subprocess.check_output(wsl+['--','wslpath','-a',str(ROOT)],text=True).strip()
    workspace=subprocess.check_output(wsl+['--','wslpath','-a',str(sender_root)],text=True).strip()
    address=subprocess.check_output(wsl+['--','hostname','-I'],text=True).strip().split()[0]
    state=ROOT/'team_status.json';stop=ROOT/'team_stop';logs=ROOT/'logs';logs.mkdir(exist_ok=True)
    state.unlink(missing_ok=True);stop.unlink(missing_ok=True)
    env=os.environ.copy();env['WSL_IP']=address;env['PYTHONUNBUFFERED']='1'
    children=[];files=[];stack=None
    try:
        log=(logs/'stack.log').open('w');files.append(log)
        command=wsl+['--cd',linux_root,'--','bash','run_team.sh','--workspace',workspace,'--threshold',str(args.threshold)]
        if args.vision_python:command+=['--vision-python',args.vision_python]
        if args.check:command+=['--check']
        stack=subprocess.Popen(command,stdout=log,stderr=log)
        print('Loading the existing team perception system. Logs: '+str(logs),flush=True)
        start=time.monotonic();last_print=0
        while True:
            status=json.loads(state.read_text()) if state.exists() else {'state':'starting'}
            if status['state']=='ready':break
            if status['state']=='error':raise RuntimeError(status['detail'])
            if stack.poll() is not None:raise RuntimeError('WSL perception exited; see logs/stack.log')
            if time.monotonic()-start>110:raise RuntimeError('Perception did not become ready; see logs.')
            if time.monotonic()-last_print>5:print(status.get('detail',status['state']),flush=True);last_print=time.monotonic()
            time.sleep(.2)
        if args.check:
            import socket,struct,cv2,numpy as np
            # Exercise the actual cross-platform wire format with synthetic media.
            # No microphone or webcam is opened and no recording is saved.
            ok,jpeg=cv2.imencode('.jpg',np.zeros((240,320,3),dtype=np.uint8));assert ok
            payload=jpeg.tobytes()
            with socket.create_connection((address,19999),timeout=5) as camera, socket.create_connection((address,19998),timeout=5) as microphone:
                for _ in range(6):
                    camera.sendall(struct.pack('!I',len(payload))+payload);microphone.sendall(bytes(16000));time.sleep(.5)
                deadline=time.monotonic()+15
                while time.monotonic()<deadline:
                    output=(logs/'perception.log').read_text(errors='replace')
                    if 'Webcam connected' in output and 'Microphone connected' in output and '[AUDIO] sneeze=' in output:break
                    time.sleep(.2)
                else:raise RuntimeError('Synthetic media transport did not reach inference; see perception.log')
            print('PASS: clean-checkout models, bridge, Windows-to-WSL JPEG/PCM transport and audio inference; no devices opened.',flush=True);return
        for name in ['camera_sender.py','mic_sender.py']:
            log=(logs/(name+'.log')).open('w');files.append(log)
            command=[str(args.sender_python),str(sender_root/name)]
            if name=='mic_sender.py' and args.mic_device is not None:command+=['--device',str(args.mic_device)]
            children.append(subprocess.Popen(command,env=env,stdout=log,stderr=log))
        print('Team camera + microphone senders running. MediaPipe/YAMNet ROS detections now trigger MuJoCo. Ctrl+C stops this stack.',flush=True)
        while True:
            if stack.poll() is not None or any(c.poll() is not None for c in children):raise RuntimeError('A component stopped. Check logs; close this session before restarting.')
            status=json.loads(state.read_text()) if state.exists() else {}
            if status.get('state')=='error':raise RuntimeError(status['detail'])
            time.sleep(.5)
    except KeyboardInterrupt:print('Stopping perception...',flush=True)
    finally:
        stop.write_text('stop')
        for child in children:
            if child.poll() is None:child.terminate();child.wait(timeout=5)
        if stack and stack.poll() is None:
            try:stack.wait(timeout=15)
            except subprocess.TimeoutExpired:stack.terminate();stack.wait(timeout=5)
        for f in files:f.close()
if __name__=='__main__':main()

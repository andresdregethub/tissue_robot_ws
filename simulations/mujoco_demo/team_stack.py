"""WSL supervisor: existing teammate detector + ROS bridge. No model changes."""
import argparse,json,os,signal,subprocess,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def listening():
    ports=set()
    for name in ['/proc/net/tcp','/proc/net/tcp6']:
        for line in Path(name).read_text().splitlines()[1:]:
            fields=line.split()
            if fields[3]=='0A':ports.add(int(fields[1].split(':')[-1],16))
    return ports
def main():
    p=argparse.ArgumentParser();p.add_argument('--workspace',type=Path,required=True);p.add_argument('--threshold',type=float,default=.05);p.add_argument('--vision-python',type=Path);p.add_argument('--check',action='store_true');args=p.parse_args()
    state=ROOT/'team_status.json';stop=ROOT/'team_stop';logs=ROOT/'logs';logs.mkdir(exist_ok=True)
    def status(value,detail=''):
        tmp=state.with_suffix('.tmp');tmp.write_text(json.dumps({'state':value,'detail':detail}));tmp.replace(state)
    children=[];files=[]
    try:
        ports={19998,19999} if args.check else {9998,9999}
        if ports&listening():raise RuntimeError('Camera/audio receiver ports already in use. Stop the previous perception session first.')
        vision=args.workspace/'src/vision_system';python=args.vision_python or Path.home()/'.venvs/achoo-bot/bin/python'
        if not python.is_file() and not args.vision_python:python=vision/'.venv/bin/python'
        for path in [python,vision/'models/face_landmarker.task',vision/'models/hand_landmarker.task']:
            if not path.is_file():raise FileNotFoundError(path)
        env=os.environ.copy();env['PYTHONUNBUFFERED']='1'
        env.update(FACE_MODEL=str(vision/'models/face_landmarker.task'),HAND_MODEL=str(vision/'models/hand_landmarker.task'),WRITE_LEGACY_FLAG='0',USE_ROS='1',SNEEZE_THRESHOLD=str(args.threshold),FUSION_MODE='both')
        if args.check:env.update(CAMERA_PORT='19999',AUDIO_PORT='19998',SHOW_WINDOW='0',ROS_DOMAIN_ID='85',ROS_AUTOMATIC_DISCOVERY_RANGE='LOCALHOST',AUDIO_VERBOSE='1')
        for name,command,cwd in [('bridge',['python3','ros_bridge.py','--cooldown','3'],ROOT),('perception',[str(python),str(args.workspace/'sneeze_monitor.py')],vision)]:
            log=(logs/(name+'.log')).open('w');files.append(log)
            children.append(subprocess.Popen(command,cwd=cwd,env=env,stdout=log,stderr=log,start_new_session=True))
        status('loading','Loading the team MediaPipe/YAMNet models')
        started=time.monotonic();ready=False
        while not stop.exists():
            if any(c.poll() is not None for c in children):raise RuntimeError('A perception/bridge process exited; see logs.')
            if not ready:
                if ports<=listening():ready=True;status('ready','Camera and microphone receivers are listening')
                elif time.monotonic()-started>90:raise RuntimeError('Perception startup exceeded 90 seconds; see logs/perception.log')
            time.sleep(.2)
        status('stopping')
    except Exception as exc:status('error',str(exc));print(str(exc),flush=True)
    finally:
        for child in children:
            if child.poll() is None:
                os.killpg(child.pid,signal.SIGINT)
                try:child.wait(timeout=5)
                except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
        for f in files:f.close()
if __name__=='__main__':main()

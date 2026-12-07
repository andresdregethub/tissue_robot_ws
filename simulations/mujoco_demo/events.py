"""One local, atomic JSON trigger shared by receiver and simulator."""
import json,os,time
from pathlib import Path
FLAG=Path(__file__).resolve().parent/'sneeze.json'
def send(hand=None,source='manual'):
    data={'timestamp':time.time(),'source':source,'hand_uv':list(hand) if hand is not None else None}
    temporary=FLAG.with_suffix('.tmp');temporary.write_text(json.dumps(data));os.replace(temporary,FLAG)
def receive():
    if not FLAG.exists():return None
    try:
        data=json.loads(FLAG.read_text());FLAG.unlink(missing_ok=True)
        if not -1<=time.time()-float(data['timestamp'])<3:return None
        uv=data.get('hand_uv')
        if uv is not None and (len(uv)!=2 or not all(isinstance(v,(float,int)) and 0<=v<=1 for v in uv)):return None
        return data
    except (OSError,ValueError,KeyError,TypeError):return None
if __name__=='__main__':send();print('Manual trigger sent. Start the simulator first.')

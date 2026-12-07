import json
from pathlib import Path
from physical_demo import Trial
ROOT=Path(__file__).resolve().parent
result=[]
for seed in [0,1,2]:
    t=Trial(seed,flexible=True)
    try:ok=t.run();reason='' if ok else 'Teacher did not satisfy physical contact/lift/handoff checks'
    except RuntimeError as exc:ok=False;reason=str(exc)
    result.append({'seed':seed,'completed':bool(ok),'two_finger_contact':bool(t.both),'max_lift_m':float(t.lift),'reason':reason,'events':t.records})
(ROOT/'flexible_pickup_results.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))

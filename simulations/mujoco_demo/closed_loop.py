"""Hierarchical imitation baseline: learned goals and transitions, feedback guards.

The policy learns option goals, grip and next-option transitions from recorded
physical demonstrations. It chooses when to advance using live observations,
not a global clock. Explicit completion/stop/retry guards remain programmed.
"""
import json,time
from pathlib import Path
import numpy as np
import mujoco
from physical_demo import Trial,HOME
ROOT=Path(__file__).resolve().parent

def observation(t):
    tissue=t.d.body('tissue').xpos.copy();hand=t.d.mocap_pos[t.m.body('palm').mocapid[0]].copy()
    return tissue,hand

def features(tissue,hand):
    return np.r_[1,(tissue-[.35,0,.12])/.15,(hand-[.30,-.20,.22])/.15]

def randomize(t,seed):
    rng=np.random.default_rng(seed+10000);yaw=float(rng.uniform(-.08,.08));mass=float(rng.uniform(.006,.012));friction=float(rng.uniform(.8,1.5))
    bid=t.m.body('tissue').id;t.m.body_inertia[bid]*=mass/t.m.body_mass[bid];t.m.body_mass[bid]=mass;t.m.geom_friction[t.m.geom('paper').id,0]=friction;mujoco.mj_setConst(t.m,mujoco.MjData(t.m))
    j=t.m.body('tissue').jntadr[0];q=t.m.jnt_qposadr[j];t.d.qpos[q+3:q+7]=[np.cos(yaw/2),0,0,np.sin(yaw/2)];mujoco.mj_forward(t.m,t.d)
    return {'yaw_rad':yaw,'mass_kg':mass,'friction':friction}

def fit():
    records=[];attempts=[]
    for seed in range(200,240):
        t=Trial(seed);parameters=randomize(t,seed) if seed%2 else {};ok=t.run();attempts.append({'seed':seed,'success':bool(ok),'parameters':parameters})
        if not ok:continue
        previous='START';initial=t.box.copy()
        for item in t.decisions:
            records.append({'previous':previous,'option':item['name'],'features':features(initial,t.hand).tolist(),'target':item['target'].tolist(),'grip':item['grip'],'seed':seed});previous=item['name']
        records.append({'previous':previous,'option':'DONE','seed':seed})
    if len(records)<100:raise RuntimeError('Insufficient successful demonstrations')
    names=sorted({r['option'] for r in records if r['option']!='DONE'});weights={};transitions={};grips={}
    for name in names:
        rows=[r for r in records if r['option']==name];x=np.array([r['features'] for r in rows]);y=np.array([r['target'] for r in rows]);weights[name]=np.linalg.lstsq(x,y,rcond=None)[0].tolist();grips[name]=float(np.mean([r['grip'] for r in rows]))
    for previous in {r['previous'] for r in records}:
        options=[r['option'] for r in records if r['previous']==previous];transitions[previous]=max(set(options),key=options.count)
    model={'weights':weights,'grips':grips,'transitions':transitions,'training_seeds':[r['seed'] for r in attempts if r['success']]}
    (ROOT/'closed_loop_policy.json').write_text(json.dumps(model,indent=2));(ROOT/'demonstrations.json').write_text(json.dumps(records));(ROOT/'training_results.json').write_text(json.dumps({'attempts':attempts,'successes':sum(r['success'] for r in attempts),'decision_samples':len(records)},indent=2))
    print('Fitted',len(records),'decisions',flush=True)

def rollout(t,viewer=None,moving=False,no_grip=False,miss_once=False,camera=None):
    model=json.loads((ROOT/'closed_loop_policy.json').read_text());initial_hand=t.hand.copy();initial_tissue=t.box.copy();option=model['transitions']['START'];stable=0;entered=t.d.time;held=False;released=False;pre_release=False;retried=False;t.records=[];lost=0
    def finish(reason):
        t.support=t.contact('palm_surface');t.records.append({'reason':reason,'pre_release_contact':bool(pre_release),'retry_used':retried,'palm_support':bool(t.support),'final_tissue':t.d.body('tissue').xpos.tolist()});return reason=='completed'
    visual_tissue=None;visual_hand=None;last_hand_seen=0.
    for step in range(3000):
        if moving:
            hand=initial_hand+np.array([.012*np.sin(t.d.time),.012*np.sin(.7*t.d.time),0]);t.d.mocap_pos[t.m.body('palm').mocapid[0]]=hand;t.d.mocap_pos[t.m.body('recipient').mocapid[0]]=hand-[.22,.53,.38]
        if camera is None:tissue,hand=observation(t)
        else:
            if step%10==0:
                measured_tissue,measured_hand=camera.read()
                if measured_tissue is not None and option in ('approach','descend','recovery'):visual_tissue=measured_tissue
                if measured_hand is not None:visual_hand=measured_hand;last_hand_seen=t.d.time
            if visual_tissue is None or visual_hand is None:return finish('camera did not localize tissue and hand')
            if step==0:initial_tissue=visual_tissue.copy()
            if option in ('carry','offer') and t.d.time-last_hand_seen>2:return finish('camera hand observation stale')
            tissue,hand=visual_tissue,visual_hand
        contact=t.contact('pad_left') and t.contact('pad_right')
        if option=='DONE':
            return finish('completed' if held and released and pre_release and t.contact('palm_surface') and np.linalg.norm(t.d.site_xpos[t.site]-HOME)<.02 else 'physical success criteria not met')
        if option=='recovery':
            goal=np.array([tissue[0],tissue[1],.28]);grip=.03
        else:
            # Recompute learned targets from current object/hand positions. After
            # pickup, the pickup anchor stays fixed so carrying does not chase itself.
            anchor=tissue if option in ('approach','descend','close') else initial_tissue
            anchor=anchor.copy();anchor[2]=.121
            goal=features(anchor,hand)@np.array(model['weights'][option]);grip=model['grips'][option]
        if no_grip or (miss_once and not retried and option=='close'):grip=.03
        if option=='release' and not released:
            pre_release=contact;released=True
            if not pre_release:return finish('lost grasp before permitted release')
        try:position=t.tick(goal,grip)
        except RuntimeError as exc:return finish(str(exc))
        contact=t.contact('pad_left') and t.contact('pad_right');held|=t.both and t.lift>.08
        reached=np.linalg.norm(t.d.site_xpos[t.site]-goal)<.006
        # Guards explicitly measure the physical outcome, rather than advancing
        # based on elapsed episode time. Dwell only debounces contact/settling.
        condition=reached
        if option=='close':condition=condition and contact
        if option=='lift':condition=condition and contact and position[2]>initial_tissue[2]+.08
        if option in ('carry','offer'):condition=condition and contact
        if option=='release':condition=condition and t.contact('palm_surface') and not contact
        stable=stable+1 if condition else 0
        if option in ('lift','carry','offer'):
            lost=lost+1 if not contact else 0
            if lost>25:return finish('lost tissue during transport')
        else:lost=0
        if viewer:
            if not viewer.is_running():return finish('viewer closed')
            viewer.sync();time.sleep(.02)
        if stable>=({'close':35,'release':35}.get(option,10)):
            t.records.append({'option':option,'time':float(t.d.time),'contact':bool(contact),'tissue':position.tolist()});print(option,position.round(3),flush=True)
            if option=='recovery':option=model['transitions']['START']
            else:option=model['transitions'][option]
            entered=t.d.time;stable=0
        elif t.d.time-entered>({'close':3,'release':5}.get(option,15)):
            if option=='close' and not retried and not no_grip and position[2]<.16 and np.linalg.norm(position[:2]-initial_tissue[:2])<.06:
                retried=True;option='recovery';entered=t.d.time;stable=0;print('Recovery: reopen and reapproach observed tissue',flush=True)
            else:return finish('timeout: '+option)
    return finish('episode watchdog')

def evaluate():
    results=[]
    for mode,seeds in [('nominal',range(300,310)),('moving',range(310,315)),('miss_retry',range(320,325)),('randomized',range(350,355)),('no_grip',[330])]:
        for seed in seeds:
            t=Trial(seed);parameters=randomize(t,seed) if mode=='randomized' else {};ok=rollout(t,moving=mode=='moving',miss_once=mode=='miss_retry',no_grip=mode=='no_grip');row={'mode':mode,'seed':seed,'parameters':parameters,'success':bool(ok),'lift':float(t.lift),'checks':t.records[-1]};results.append(row);print(row,flush=True)
    (ROOT/'evaluation_results.json').write_text(json.dumps(results,indent=2));assert not results[-1]['success']
if __name__=='__main__':fit();evaluate()

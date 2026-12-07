"""MuJoCo contact-only rigid tissue experiment, with randomized layouts."""
import argparse,json,time,xml.etree.ElementTree as E
from pathlib import Path
import numpy as np
import mujoco
ROOT=Path(__file__).resolve().parent
HOME=np.array([.26,0,.34])
def vec(v):return ' '.join(map(str,v))
def scene(seed,flexible=False):
    rng=np.random.default_rng(seed);box=np.array([.35+rng.uniform(-.025,.025),rng.uniform(-.025,.025),.121]);hand=np.array([.30+rng.uniform(-.02,.02),-.20+rng.uniform(-.02,.02),.22])
    r=E.parse(ROOT/'assets/source_arm.xml').getroot();r.find('compiler').set('meshdir',(ROOT/'assets/meshes').as_posix());r.find('compiler').set('texturedir',ROOT.as_posix());r.remove(r.find('keyframe'))
    r.find('option').set('timestep','.002');w=r.find('worldbody')
    for b in list(w):
        if b.tag=='body' and b.get('name')!='base_link' or b.tag=='site':w.remove(b)
    for b in w.findall('.//body'):
        if b.get('name','').startswith('carriage'):
            side=b.get('name').split('_')[-1];sign=1 if side=='left' else -1
            for g in b.findall('geom'):
                if g.get('class')=='collision':b.remove(g)
            E.SubElement(b,'geom',name='pad_'+side,type='box',size='.022 .0045 .023',pos=vec([.064,-sign*.018,0]),friction='3 .02 .002',condim='4',rgba='.3 .3 .35 1')
    r.remove(r.find('equality'))
    a=r.find('actuator');a.remove(a[-1]);
    for side in ['left','right']:E.SubElement(a,'position',name='grip_'+side,joint=side+'_carriage_joint',kp='120',kv='2',ctrlrange='0 .044',forcerange='-2 2')
    b=E.SubElement(w,'body',name='box',pos=vec([*box[:2],0]));E.SubElement(b,'geom',type='box',size='.09 .06 .04',pos='0 0 .04',rgba='.12 .55 .58 1')
    for y in [-.04,.04]:E.SubElement(b,'geom',type='box',size='.09 .0175 .005',pos=vec([0,y,.085]),rgba='.25 .72 .72 1')
    if flexible:
        r.find('option').set('integrator','discrete')
        # Prototype slot guides support the lower portion without pinning vertices.
        for y in [-.008,.008]:E.SubElement(b,'geom',type='box',size='.036 .004 .012',pos=vec([0,y,.092]),rgba='.25 .72 .72 1')
        for x in [-.038,.038]:E.SubElement(b,'geom',type='box',size='.004 .012 .012',pos=vec([x,0,.092]),rgba='.25 .72 .72 1')
        sheet=E.SubElement(w,'flexcomp',name='sheet',type='grid',dim='2',count='7 9 1',spacing='.01 .01 .01',pos=vec(box),euler=f'{np.pi/2} 0 0',radius='.002',mass='.008',rgba='.97 .97 .94 1');E.SubElement(sheet,'contact',selfcollide='none',friction='2 .01 .001');E.SubElement(sheet,'edge',equality='true');E.SubElement(sheet,'elasticity',young='10000000',poisson='.3',thickness='.001',elastic2d='bend')
    else:
        tissue=E.SubElement(w,'body',name='tissue',pos=vec(box));E.SubElement(tissue,'freejoint');E.SubElement(tissue,'geom',name='paper',type='box',size='.03 .006 .04',mass='.008',friction='2 .01 .001',rgba='.97 .97 .94 1',condim='4')
    b=E.SubElement(w,'body',name='palm',pos=vec(hand),mocap='true');E.SubElement(b,'geom',name='palm_surface',type='box',size='.065 .06 .0125',rgba='0 0 0 0',friction='1 .005 .0001')
    E.SubElement(b,'geom',name='vision_marker',type='sphere',size='.008',pos='.045 0 .018',rgba='0 0 0 0',contype='0',conaffinity='0')
    E.SubElement(w,'camera',name='overhead',pos='.33 -.10 1.1',quat='1 0 0 0',fovy='45')
    source=(ROOT/'assets/human/visuals.xml').read_text();human=E.fromstring('<root>'+source+'</root>')
    for mesh in human.find('asset'):
        mesh.set('file',(ROOT/'assets/human'/Path(mesh.get('file')).name).as_posix());r.find('asset').append(mesh)
    person=E.SubElement(w,'body',name='recipient',pos=vec(hand-[.22,.53,.38]),mocap='true')
    for g in human.findall('geom'):person.append(g)
    for pos,size in [('0 .04 -.16','.22 .22 .025'),('0 -.18 .07','.22 .025 .22')]:E.SubElement(person,'geom',type='box',pos=pos,size=size,contype='0',conaffinity='0',rgba='.12 .17 .2 1')
    w.find("geom[@name='floor']").set('rgba','0 0 0 0')
    E.SubElement(w,'geom',type='box',pos='.2 0 -.04',size='.6 .55 .04',contype='0',conaffinity='0',rgba='.48 .36 .24 1')
    E.SubElement(w,'geom',type='plane',pos='0 0 -.81',size='2 2 .05',contype='0',conaffinity='0',rgba='.25 .28 .3 1')
    for x in [-.32,.72]:
        for y in [-.46,.46]:E.SubElement(w,'geom',type='box',pos=vec([x,y,-.445]),size='.025 .025 .365',contype='0',conaffinity='0',rgba='.24 .19 .15 1')
    m=mujoco.MjModel.from_xml_string(E.tostring(r,encoding='unicode'));return m,box,hand

class Trial:
    def __init__(self,seed,flexible=False):
        self.flexible=flexible;self.m,self.box,self.hand=scene(seed,flexible);self.d=mujoco.MjData(self.m);self.site=self.m.site('ee_site').id;self.q=np.array([self.m.joint(f'joint_{i}').qposadr[0] for i in range(6)]);self.limits=self.m.jnt_range[:6];self.ikdata=mujoco.MjData(self.m);self.ikdata.qpos[self.q]=[0,1.6,1.2,.3,0,0];self.d.qpos[self.q]=self.ik(HOME);self.d.qpos[6:8]=.03;self.d.ctrl[:6]=self.d.qpos[self.q];self.d.ctrl[6:]=.03;mujoco.mj_forward(self.m,self.d);self.ref=HOME.copy();self.records=[];self.lift=0.;self.both=False;self.support=False
    def ik(self,target):
        d=self.ikdata;jp=np.zeros((3,self.m.nv));jr=jp.copy()
        for _ in range(80):
            mujoco.mj_forward(self.m,d);rot=d.site_xmat[self.site].reshape(3,3);orientation=.5*sum((np.cross(rot[:,i],np.eye(3)[:,i]) for i in range(3)),np.zeros(3));err=np.r_[target-d.site_xpos[self.site],orientation*.15]
            if np.linalg.norm(err)<.0002:break
            mujoco.mj_jacSite(self.m,d,jp,jr,self.site);j=np.r_[jp[:,:6],jr[:,:6]*.15];dq=j.T@np.linalg.solve(j@j.T+1e-5*np.eye(6),err);d.qpos[self.q]=np.clip(d.qpos[self.q]+np.clip(dq,-.1,.1),self.limits[:,0],self.limits[:,1])
        return d.qpos[self.q].copy()
    def contact(self,name):
        if self.flexible:
            gid=self.m.geom(name).id;return any(gid in c.geom and 0 in c.flex for c in self.d.contact[:self.d.ncon])
        ids={self.m.geom(name).id,self.m.geom('paper').id};return any({c.geom1,c.geom2}==ids for c in self.d.contact[:self.d.ncon])
    def tick(self,target,grip):
        delta=target-self.ref;self.ref+=delta*min(1,.06*.02/max(np.linalg.norm(delta),1e-9));self.d.ctrl[:6]=self.ik(self.ref);self.d.ctrl[6:]=grip
        for _ in range(10):
            previous=self.d.time;mujoco.mj_step(self.m,self.d)
            if self.d.time<=previous or not np.all(np.isfinite(self.d.qpos)) or np.max(np.abs(self.d.qpos))>10:raise RuntimeError('Unstable physics; episode stopped')
        p=self.d.flexvert_xpos.mean(0) if self.flexible else self.d.body('tissue').xpos.copy();self.lift=max(self.lift,p[2]-self.box[2]);self.both|=self.contact('pad_left') and self.contact('pad_right');return p
    def run(self,viewer=None):
        self.samples=[];self.decisions=[]
        x,y,z=self.box;h=self.hand;stages=[('approach',[x+.005,y,.28],.03),('descend',[x+.005,y,z+.012],.03),('close',[x+.005,y,z+.012],0),('lift',[x+.005,y,.28],0),('carry',[h[0],h[1],.35],0),('offer',h+[0,0,.085],0),('release',h+[0,0,.085],.03),('retract',h+[0,0,.13],.03),('home',HOME,.03)]
        for name,target,grip in stages:
            target=np.array(target);stable=0
            self.decisions.append({'name':name,'target':target.copy(),'grip':grip})
            for i in range(1000):
                p=self.tick(target,grip);self.samples.append(np.r_[self.d.time,self.ref,grip]);stable=stable+1 if np.linalg.norm(self.d.site_xpos[self.site]-target)<.006 else 0
                if viewer:
                    if not viewer.is_running():return False
                    viewer.sync();time.sleep(.02)
                if stable>=({'close':50,'release':75}.get(name,12)):break
            self.records.append({'stage':name,'tissue':p.tolist(),'sim_time':self.d.time,'grasp_contact':self.contact('pad_left') and self.contact('pad_right')});print(name,p.round(3),flush=True)
            if stable<12 or name=='close' and not self.both or name=='lift' and self.lift<.08:return False
            if name in ('close','lift','carry','offer') and not (self.contact('pad_left') and self.contact('pad_right')):return False
            if name=='release':self.support=self.contact('palm_surface');
            if name=='release' and not self.support:return False
        return self.support and self.contact('palm_surface')

def main():
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=0);p.add_argument('--headless',action='store_true');p.add_argument('--auto',action='store_true');p.add_argument('--teacher',action='store_true');p.add_argument('--moving-hand',action='store_true');p.add_argument('--wait-trigger',action='store_true');p.add_argument('--vision',action='store_true');p.add_argument('--miss-once',action='store_true');args=p.parse_args();t=Trial(args.seed);source='automatic'
    from closed_loop import rollout
    def execute(viewer=None):
        if args.teacher:return t.run(viewer)
        camera=None
        try:
            if args.vision:
                from camera_observer import CameraObserver
                camera=CameraObserver(t)
            return rollout(t,viewer,moving=args.moving_hand,miss_once=args.miss_once,camera=camera)
        finally:
            if camera:camera.close()
    if args.headless:
        if args.wait_trigger:
            from events import receive,FLAG
            FLAG.unlink(missing_ok=True);deadline=time.monotonic()+30;event=None
            print('Waiting for external trigger',flush=True)
            while time.monotonic()<deadline and not event:event=receive();time.sleep(.02)
            if not event:raise RuntimeError('No trigger received')
            source=event.get('source')
        ok=execute()
    else:
        import mujoco.viewer as viewer_module
        from events import receive,FLAG
        from threading import Event
        event=Event()
        FLAG.unlink(missing_ok=True)
        with viewer_module.launch_passive(t.m,t.d,key_callback=lambda k:event.set() if k==32 else None,show_left_ui=False,show_right_ui=False) as v:
            v.cam.lookat[:]=[.2,-.25,-.1];v.cam.distance=2.2
            print('Ready. Space or team perception triggers learned delivery.',flush=True)
            while v.is_running() and not (args.auto or event.is_set()):
                message=receive()
                if message:source=message.get('source');break
                v.sync();time.sleep(.02)
            ok=execute(v) if v.is_running() else False
            print('Completed' if ok else 'Failed',flush=True)
            while v.is_running():v.sync();time.sleep(.03)
    result={'seed':args.seed,'completed':bool(ok),'controller':'teacher' if args.teacher else 'closed-loop hierarchical imitation','event_source':source,'two_finger_contact':bool(t.both),'max_lift_m':float(t.lift),'palm_support':bool(t.support),'events':t.records};(ROOT/f'physical_{args.seed}.json').write_text(json.dumps(result,indent=2));print(result,flush=True)
    if not ok:raise SystemExit(1)
if __name__=='__main__':main()

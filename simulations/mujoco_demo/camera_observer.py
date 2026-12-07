"""Calibrated RGB-D prototype; no object body positions used for localization.

Bright white tissue and a magenta palm marker are segmented by color. Known
camera calibration projects depth pixels into world coordinates. This is a
controlled simulation vision experiment, not learned object detection.
"""
import numpy as np
import mujoco

class CameraObserver:
    def __init__(self,t):
        self.t=t;self.height=240;self.width=320;self.renderer=mujoco.Renderer(t.m,height=self.height,width=self.width)
        self.cam=t.m.camera('overhead').id;self.focal=self.height/(2*np.tan(np.deg2rad(t.m.cam_fovy[self.cam])/2))
        t.m.geom_rgba[t.m.geom('vision_marker').id]=[1,0,1,1]
        t.m.geom_rgba[t.m.geom('paper').id]=[1,1,1,1]
    def read(self):
        r=self.renderer;t=self.t;r.update_scene(t.d,camera='overhead');rgb=r.render().copy();r.enable_depth_rendering();depth=r.render().copy();r.disable_depth_rendering()
        yy,xx=np.indices(depth.shape);origin=t.d.cam_xpos[self.cam];rotation=t.d.cam_xmat[self.cam].reshape(3,3)
        points=np.stack([(xx+.5-self.width/2)*depth/self.focal,-(yy+.5-self.height/2)*depth/self.focal,-depth],axis=-1)@rotation.T+origin
        color=rgb.astype(float);hi=color.max(2);lo=color.min(2)
        tissue=(lo>145)&(hi-lo<30)&(points[:,:,0]>.31)&(points[:,:,0]<.40)&(abs(points[:,:,1])<.045)&(points[:,:,2]>.10)&(points[:,:,2]<.18)
        marker=(color[:,:,0]>100)&(color[:,:,2]>100)&(color[:,:,1]<.5*np.minimum(color[:,:,0],color[:,:,2]))
        def locate(mask,offset,z=None):
            if np.count_nonzero(mask)<3:return None
            p=np.median(points[mask],axis=0)-offset
            if z is not None:p[2]=z
            return p
        return locate(tissue,[0,0,0],.121),locate(marker,[.045,0,.018],.22)
    def close(self):self.renderer.close()

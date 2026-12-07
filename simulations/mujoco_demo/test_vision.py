"""Evaluate the frozen learned policy with RGB-D target observations."""
import json
from pathlib import Path
import numpy as np
from physical_demo import Trial
from closed_loop import rollout
from camera_observer import CameraObserver
ROOT=Path(__file__).resolve().parent
results=[]
for seed in range(340,345):
    t=Trial(seed);camera=CameraObserver(t)
    try:
        # Vary simulated illumination across test layouts, not camera geometry.
        light_scale=float(np.random.default_rng(seed).uniform(.85,1.15));t.m.light_diffuse[:]*=light_scale
        tissue,hand=camera.read();errors={'tissue_m':float(np.linalg.norm(tissue-t.box)) if tissue is not None else None,'hand_m':float(np.linalg.norm(hand-t.hand)) if hand is not None else None}
        ok=rollout(t,camera=camera,moving=True);row={'seed':seed,'success':bool(ok),'light_scale':light_scale,'initial_localization_error':errors,'checks':t.records[-1]};results.append(row);print(row,flush=True)
    finally:camera.close()
(ROOT/'vision_results.json').write_text(json.dumps(results,indent=2))

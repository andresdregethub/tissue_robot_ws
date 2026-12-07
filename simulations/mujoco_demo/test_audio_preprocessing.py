"""Test the teammate's WAV normalization without loading inference models."""
import ast
from pathlib import Path
from math import gcd
import numpy as np
from scipy.signal import resample_poly
source=Path(__file__).resolve().parents[2]/'evaluate_audio.py';tree=ast.parse(source.read_text());function=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='prepare_audio')
namespace={'np':np,'gcd':gcd,'resample_poly':resample_poly,'TARGET_RATE':16000,'MIN_SAMPLES':15600}
exec(compile(ast.Module(body=[function],type_ignores=[]),str(source),'exec'),namespace)
prepare=namespace['prepare_audio']
stereo=np.full((16000,2),8192,dtype=np.int16);audio,padded=prepare(stereo,16000);assert not padded and np.allclose(audio,.25)
audio,padded=prepare(np.full((16000,2),128,dtype=np.uint8),16000);assert not padded and np.allclose(audio,0)
audio,padded=prepare(np.zeros(4000,dtype=np.int16),8000);assert padded and len(audio)==15600
print('PASS: stereo integer normalization, unsigned PCM centering, resampling and short-clip padding')

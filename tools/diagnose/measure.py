import pathlib as _pl
HERE = _pl.Path(__file__).resolve().parent  # (exec'd by the next script: its __file__, the same folder)
OUT = HERE.parents[1] / "renders" / "diagnose"; OUT.mkdir(parents=True, exist_ok=True)
import json, numpy as np
from scipy.signal import stft
from mcpsynth import studio, checks
SR=48000
syn=json.load(open(str(_pl.Path.home())+'/.mcpsynth/library/matched/matched-salamander-piano.json'))
real=json.load(open(str(_pl.Path.home())+'/.mcpsynth/library/sampled/salamander-grand.json'))
def note(p,n,v=0.55,d=3.5): 
    y=studio._render_fast(studio.parse_patch(p),studio.resolve_notes(None,[{"note":n,"start":0,"dur":d,"vel":v}]),120.0,None)
    return np.asarray(y,float)
def bands(y):
    m=y.mean(0); f,t,Z=stft(m,SR,nperseg=4096,noverlap=3072); P=np.abs(Z)**2
    out={}
    for lo,hi in ((60,250),(250,1000),(1000,3000),(3000,6000),(6000,12000)):
        out[f'{lo}']=[round(float(10*np.log10(P[(f>=lo)&(f<hi)][:,(t>=a)&(t<b)].sum()+1e-20)),1) for a,b in ((0,0.1),(0.1,0.5),(0.5,1.5),(1.5,3))]
    return out

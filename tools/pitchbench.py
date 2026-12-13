"""Is the pitch and the partials' stretch read right? Checks samples.pitch_hz and audiomatch._stretch on every
instrument in the local sample store, whose zones say the key. Run: .venv/bin/python tools/pitchbench.py"""
import math
import sys
from pathlib import Path

import numpy as np
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mcpsynth import samples as s, audiomatch as A
from fractions import Fraction
from scipy import signal
IDS={p.stem:p for p in s.sample_dir().glob('*.json')}
def seg(h):
    w=s.load(h); x=np.array(w.data,float)
    if x.shape[0]==1: x=np.vstack([x,x])
    if w.sr!=A.SR:
        fr=Fraction(A.SR,int(w.sr)); x=signal.resample_poly(x,fr.numerator,fr.denominator,axis=1)
    return x
def work(j):
    h,root=j; x=seg(h); L=min(x.shape[1],int(2*A.SR)); y=A._align(x,L)
    t=440*2**((root-69)/12); f=A._f0(y[:min(L,A.SR)])
    c=lambda f0:1200*math.log2(math.sqrt(1+A._stretch(y,f0,int(A.PREROLL_S*A.SR))*144))
    return root,(1200*math.log2(f/t) if f else None),c(t),(c(f) if f else None)
def jobs():
    for i in sorted(IDS):
        z=s.load_zones(i); d={}
        for q in z:
            if q.trigger!='attack': continue
            r=getattr(q,'root',None)
            d.setdefault(q.sample,r)
        # up to 3 layers per root, spread
        by={}
        for h,r in d.items(): by.setdefault(r,[]).append(h)
        yield i,[(hs[k],r) for r,hs in sorted(by.items()) for k in sorted({0,len(hs)//2,len(hs)-1})]
if __name__=='__main__':
    with ProcessPoolExecutor(6) as p:
        for i,js in jobs():
            R=list(p.map(work,js)); bad=[r for r in R if r[1] is None or abs(r[1])>60]
            print(i[:8],len(R),'samples roots',js[0][1],'-',js[-1][1],'| wrong pitch',len(bad),f'{len(bad)/len(R):.0%}')
            print('   bad:',' '.join(f"{r[0]:g}:{'none' if r[1] is None else round(r[1]/100)}" for r in bad)[:600])
            by={}
            for r in R: by.setdefault(r[0],[]).append(round(r[2]))
            print('   stretch c at true pitch:',' '.join(f"{k:g}:{'/'.join(map(str,v))}" for k,v in by.items())[:900])

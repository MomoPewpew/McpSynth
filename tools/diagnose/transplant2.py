"""Swap the partial levels, or the peaks between the partials, between the real and the synth bass."""
import pathlib as _pl
HERE = _pl.Path(__file__).resolve().parent  # (exec'd by the next script: its __file__, the same folder)
OUT = HERE.parents[1] / "renders" / "diagnose"; OUT.mkdir(parents=True, exist_ok=True)
import json, numpy as np
from scipy.io import wavfile
exec(open(HERE/'transplant.py').read().split("V_={m:{} for m in ('real','real_full'")[0])

def lev(z,o):
    a=np.abs(z.mean(0))[o+int(0.05*SR):o+int(0.3*SR)]; return np.sqrt(np.mean(a**2))+1e-12

def relevel(P_src,o_src,P_lev,o_lev):
    """P_src's partials, each scaled to P_lev's level for that partial (total kept)."""
    g={k:(lev(P_lev[k],o_lev)/lev(z,o_src) if k in P_lev else 1.0) for k,z in P_src.items()}
    e0=sum(lev(z,o_src)**2 for z in P_src.values()); e1=sum((g[k]*lev(z,o_src))**2 for k,z in P_src.items())
    s=np.sqrt(e0/e1); return sum(g[k]*s*z.real for k,z in P_src.items())

def rms(x): return np.sqrt(np.mean(x**2))+1e-12
V_={m:{} for m in ('real','real_synthlevels','real_synthbetween','synth_reallevels','synth_realbetween')}
for n in NOTES:
    f0=440*2**((n-69)/12); a=note(real,n,V,D); b=note(syn,n,V,D); N=min(a.shape[1],b.shape[1]); a,b=a[:,:N],b[:,:N]
    Pr,orr,fr,o_r=analyse(a,f0); Ps,os_,fs,o_s=analyse(b,f0)
    pr=sum(z.real for z in Pr.values()); ps=sum(z.real for z in Ps.values())
    def shift(x,d):  # move x by d samples (onset alignment)
        y=np.zeros_like(x)
        if d>=0: y[:,d:]=x[:,:x.shape[1]-d]
        else: y[:,:d]=x[:,-d:]
        return y
    V_['real'][n]=a
    V_['real_synthlevels'][n]=relevel(Pr,o_r,Ps,o_s)+orr
    V_['synth_reallevels'][n]=relevel(Ps,o_s,Pr,o_r)+os_
    # the peaks between, at the level they have relative to their own partials
    V_['real_synthbetween'][n]=pr+shift(os_,o_r-o_s)*(rms(pr)/rms(ps))
    V_['synth_realbetween'][n]=ps+shift(orr,o_s-o_r)*(rms(ps)/rms(pr))
    print(n,'ok',flush=True)
L=int((GAP*len(NOTES)+0.5)*SR); out={}
for m,d in V_.items():
    z=np.zeros((2,L))
    for i,n in enumerate(NOTES):
        x=d[n]; s=int(i*GAP*SR); k=min(x.shape[1],L-s); z[:,s:s+k]+=x[:,:k]
    z*=0.9/max(1e-9,np.abs(z).max())
    p=f'{OUT}/tp2-{m}.wav'; wavfile.write(p,SR,z.T.astype(np.float32)); out[m]=p
print(json.dumps(out,indent=1))

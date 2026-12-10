"""The synth with the real partial levels: exact, or only their smooth trend over the partials (no notches)."""
import pathlib as _pl
HERE = _pl.Path(__file__).resolve().parent  # (exec'd by the next script: its __file__, the same folder)
OUT = HERE.parents[1] / "renders" / "diagnose"; OUT.mkdir(parents=True, exist_ok=True)
import json, numpy as np
from scipy.io import wavfile
from scipy.ndimage import median_filter, uniform_filter1d
exec(open(HERE/'transplant2.py').read().split("def rms(x): return")[0])
def target(P,o,smooth):
    ks=sorted(P); lv=np.array([20*np.log10(lev(P[k],o)) for k in ks])
    if smooth: lv=uniform_filter1d(median_filter(lv,5,mode='nearest'),5,mode='nearest')
    return dict(zip(ks,lv))
def relevel2(P_src,o_src,tgt):
    g={k:(10**((tgt[k]-20*np.log10(lev(z,o_src)))/20) if k in tgt else 1.0) for k,z in P_src.items()}
    e0=sum(lev(z,o_src)**2 for z in P_src.values()); e1=sum((g[k]*lev(z,o_src))**2 for k,z in P_src.items())
    s=np.sqrt(e0/e1); return sum(g[k]*s*z.real for k,z in P_src.items())
V_={m:{} for m in ('real','synth_full','synth_exact','synth_trend')}
for n in NOTES:
    f0=440*2**((n-69)/12); a=note(real,n,V,D); b=note(syn,n,V,D); N=min(a.shape[1],b.shape[1]); a,b=a[:,:N],b[:,:N]
    Pr,orr,fr,o_r=analyse(a,f0); Ps,os_,fs,o_s=analyse(b,f0)
    V_['real'][n]=a; V_['synth_full'][n]=fs
    V_['synth_exact'][n]=relevel2(Ps,o_s,target(Pr,o_r,False))+os_
    V_['synth_trend'][n]=relevel2(Ps,o_s,target(Pr,o_r,True))+os_
    print(n,'ok',flush=True)
L=int((GAP*len(NOTES)+0.5)*SR); out={}
for m,d in V_.items():
    z=np.zeros((2,L))
    for i,n in enumerate(NOTES):
        x=d[n]; s=int(i*GAP*SR); k=min(x.shape[1],L-s); z[:,s:s+k]+=x[:,:k]
    z*=0.9/max(1e-9,np.abs(z).max())
    p=f'{OUT}/tp3-{m}.wav'; wavfile.write(p,SR,z.T.astype(np.float32)); out[m]=p
print(json.dumps(out,indent=1))

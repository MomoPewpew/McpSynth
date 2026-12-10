"""The excited synth's bass (now with the real partial levels) plus one real ingredient at a time."""
import pathlib as _pl
HERE = _pl.Path(__file__).resolve().parent  # (exec'd by the next script: its __file__, the same folder)
OUT = HERE.parents[1] / "renders" / "diagnose"; OUT.mkdir(parents=True, exist_ok=True)
import json, numpy as np
from scipy.io import wavfile
exec(open(HERE/'transplant.py').read().split("V_={m:{} for m in ('real','real_full'")[0])
def rms(x): return np.sqrt(np.mean(x**2))+1e-12
def shift(x,d):
    y=np.zeros_like(x)
    if d>=0: y[:,d:]=x[:,:x.shape[1]-d]
    else: y[:,:d]=x[:,-d:]
    return y
V_={m:{} for m in ('real','synth','synth_realbetween','synth_realshapes','real_partialsonly','synth_lessbetween')}
for n in NOTES:
    f0=440*2**((n-69)/12); a=note(real,n,V,D); b=note(syn,n,V,D); N=min(a.shape[1],b.shape[1]); a,b=a[:,:N],b[:,:N]
    Pr,orr,fr,o_r=analyse(a,f0); Ps,os_,fs,o_s=analyse(b,f0)
    pr=sum(z.real for z in Pr.values()); ps=sum(z.real for z in Ps.values())
    V_['real'][n]=a; V_['synth'][n]=fs
    V_['synth_realbetween'][n]=ps+shift(orr,o_s-o_r)*(rms(ps)/rms(pr))
    V_['synth_realshapes'][n]=swap(Ps,o_s,Pr,o_r,N)+os_
    V_['real_partialsonly'][n]=pr
    V_['synth_lessbetween'][n]=ps+os_*((rms(orr)/rms(pr))/(rms(os_)/rms(ps)))
    print(n, f'between-peaks: real {20*np.log10(rms(orr)/rms(pr)):.1f} dB re its partials, synth {20*np.log10(rms(os_)/rms(ps)):.1f} dB', flush=True)
L=int((GAP*len(NOTES)+0.5)*SR); out={}
for m,d in V_.items():
    z=np.zeros((2,L))
    for i,n in enumerate(NOTES):
        x=d[n]; s=int(i*GAP*SR); k=min(x.shape[1],L-s); z[:,s:s+k]+=x[:,:k]
    z*=0.9/max(1e-9,np.abs(z).max())
    p=f'{OUT}/dp-{m}.wav'; wavfile.write(p,SR,z.T.astype(np.float32)); out[m]=p
print(json.dumps(out,indent=1))

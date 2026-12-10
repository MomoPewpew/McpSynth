"""The synth with partial levels from the real neighbour note, or random irregular levels around the real trend."""
import pathlib as _pl
HERE = _pl.Path(__file__).resolve().parent  # (exec'd by the next script: its __file__, the same folder)
OUT = HERE.parents[1] / "renders" / "diagnose"; OUT.mkdir(parents=True, exist_ok=True)
import json, numpy as np
from scipy.io import wavfile
exec(open(HERE/'transplant3.py').read().split("V_={m:{} for m in ('real','synth_full','synth_exact'")[0])
rng=np.random.default_rng(7)
V_={m:{} for m in ('real','synth_full','synth_exact','synth_neighbour','synth_random')}
for n in NOTES:
    f0=440*2**((n-69)/12); a=note(real,n,V,D); b=note(syn,n,V,D); N=min(a.shape[1],b.shape[1]); a,b=a[:,:N],b[:,:N]
    a2=note(real,n+1,V,D)[:,:N]
    Pr,orr,fr,o_r=analyse(a,f0); Ps,os_,fs,o_s=analyse(b,f0); Pn,_,_,o_n=analyse(a2,f0*2**(1/12))
    ex=target(Pr,o_r,False); tr=target(Pr,o_r,True); nb=target(Pn,o_n,False)
    # the neighbour's pattern around its own trend, on this note's trend
    nt=target(Pn,o_n,True); neigh={k:tr[k]+(nb[k]-nt[k]) for k in tr if k in nb}
    sd=np.std([ex[k]-tr[k] for k in tr]); rnd={k:tr[k]+rng.normal(0,sd) for k in tr}
    V_['real'][n]=a; V_['synth_full'][n]=fs
    V_['synth_exact'][n]=relevel2(Ps,o_s,ex)+os_
    V_['synth_neighbour'][n]=relevel2(Ps,o_s,neigh)+os_
    V_['synth_random'][n]=relevel2(Ps,o_s,rnd)+os_
    print(n,f'pattern spread {sd:.1f} dB',flush=True)
L=int((GAP*len(NOTES)+0.5)*SR); out={}
for m,d in V_.items():
    z=np.zeros((2,L))
    for i,n in enumerate(NOTES):
        x=d[n]; s=int(i*GAP*SR); k=min(x.shape[1],L-s); z[:,s:s+k]+=x[:,:k]
    z*=0.9/max(1e-9,np.abs(z).max())
    p=f'{OUT}/tp4-{m}.wav'; wavfile.write(p,SR,z.T.astype(np.float32)); out[m]=p
print(json.dumps(out,indent=1))

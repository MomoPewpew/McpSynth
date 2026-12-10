"""Swap the partials' envelope shapes between the real and the synth bass: each partial keeps its own level, pitch
and stereo, but takes the other's rise, swings and decay over time."""
import pathlib as _pl
HERE = _pl.Path(__file__).resolve().parent  # (exec'd by the next script: its __file__, the same folder)
OUT = HERE.parents[1] / "renders" / "diagnose"; OUT.mkdir(parents=True, exist_ok=True)
import json, numpy as np
from scipy.io import wavfile
exec(open(HERE/'rebuild2.py').read().split("V_={m:{} for m in ('real','full','smoothP'")[0])
NOTES=(31,36,43,48)

def analyse(y,f0):
    fk,amp,C=comps(y,f0); got,g,B=find_partials(fk,amp,f0)
    member=np.zeros(len(fk),bool); P={}
    for k,j in got.items():
        idx=[i for i in np.where(np.abs(fk-fk[j])<GROUP_HZ)[0] if not member[i]]; member[idx]=True
        if idx: P[k]=sum(C[i] for i in idx)
    full=sum(c.real for c in C); others=full-sum(z.real for z in P.values())
    m=y.mean(0); o=int(np.argmax(np.abs(m)>0.02*np.abs(m).max()))
    return P,others,full,o

def shape(z,o,n):
    """The mono envelope from the onset on, over its level in 0.05-0.3 s."""
    a=np.abs(z.mean(0))[o:]; L=np.sqrt(np.mean(a[int(0.05*SR):int(0.3*SR)]**2))+1e-12
    s=np.zeros(n); s[:min(n,len(a))]=a[:n]/L; return s

def swap(P_src,o_src,P_shape,o_shape,n):
    """P_src's partials (level, pitch, stereo) with P_shape's envelope shapes."""
    out=np.zeros((2,n))
    for k,z in P_src.items():
        if k not in P_shape: out+=z.real; continue
        s=shape(P_shape[k],o_shape,n-o_src)
        for ch in range(2):
            a=np.abs(z[ch]); L=np.sqrt(np.mean(a[o_src+int(0.05*SR):o_src+int(0.3*SR)]**2))
            ph=np.angle(z[ch]); A=np.zeros(n); A[o_src:]=L*s
            out[ch]+=A*np.cos(ph)
    return out

V_={m:{} for m in ('real','real_full','synth_full','synth_realshape','real_synthshape')}
for n in NOTES:
    f0=440*2**((n-69)/12); a=note(real,n,V,D); b=note(syn,n,V,D); N=min(a.shape[1],b.shape[1]); a,b=a[:,:N],b[:,:N]
    Pr,orr,fr,o_r=analyse(a,f0); Ps,os_,fs,o_s=analyse(b,f0)
    V_['real'][n]=a; V_['real_full'][n]=fr; V_['synth_full'][n]=fs
    V_['synth_realshape'][n]=swap(Ps,o_s,Pr,o_r,N)+os_
    V_['real_synthshape'][n]=swap(Pr,o_r,Ps,o_s,N)+orr
    print(n,f'{len(Pr)} real partials, {len(Ps)} synth partials, {len(set(Pr)&set(Ps))} swapped',flush=True)
L=int((GAP*len(NOTES)+0.5)*SR); out={}
for m,d in V_.items():
    z=np.zeros((2,L))
    for i,n in enumerate(NOTES):
        x=d[n]; s=int(i*GAP*SR); k=min(x.shape[1],L-s); z[:,s:s+k]+=x[:,:k]
    z*=0.9/max(1e-9,np.abs(z).max())
    p=f'{OUT}/tp-{m}.wav'; wavfile.write(p,SR,z.T.astype(np.float32)); out[m]=p
print(json.dumps(out,indent=1))

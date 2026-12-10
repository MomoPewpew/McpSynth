"""Depth: the real partials in mono; the synth's partials with the real stereo image or the real frequencies."""
import pathlib as _pl
HERE = _pl.Path(__file__).resolve().parent  # (exec'd by the next script: its __file__, the same folder)
OUT = HERE.parents[1] / "renders" / "diagnose"; OUT.mkdir(parents=True, exist_ok=True)
import json, numpy as np
from scipy.io import wavfile
exec(open(HERE/'transplant.py').read().split("V_={m:{} for m in ('real','real_full'")[0])
def stereo_like(P_src,o_src,P_img,o_img,n):
    """P_src's partials with P_img's left/right level ratio and phase offset per partial (measured 0.05-0.5 s)."""
    out=np.zeros((2,n))
    for k,z in P_src.items():
        if k not in P_img: out+=z.real; continue
        w=P_img[k][:,o_img+int(0.05*SR):o_img+int(0.5*SR)]
        c=np.sum(w[1]*np.conj(w[0]))  # right re left
        gl,gr=np.sqrt(np.mean(np.abs(w[0])**2)),np.sqrt(np.mean(np.abs(w[1])**2))
        m=z.mean(0)  # the synth partial, mono
        norm=np.sqrt(2/(gl**2+gr**2+1e-30))
        out[0]+=(m*gl*norm).real
        out[1]+=(m*gr*norm*np.exp(1j*np.angle(c))).real
    return out
def retune(P_src,o_src,P_f,o_f,n):
    t=np.arange(n)/SR; out=np.zeros((2,n))
    def fr(z,o): 
        ph=np.unwrap(np.angle(z.mean(0)[o+int(0.1*SR):o+int(0.8*SR)])); return np.polyfit(np.arange(len(ph))/SR,ph,1)[0]/(2*np.pi)
    for k,z in P_src.items():
        if k not in P_f: out+=z.real; continue
        df=fr(P_f[k],o_f)-fr(z,o_src)
        out+=(z*np.exp(2j*np.pi*df*t)).real
    return out
V_={m:{} for m in ('real','real_partials','real_partials_mono','synth','synth_realstereo','synth_realfreq')}
for n in NOTES:
    f0=440*2**((n-69)/12); a=note(real,n,V,D); b=note(syn,n,V,D); N=min(a.shape[1],b.shape[1]); a,b=a[:,:N],b[:,:N]
    Pr,orr,fr_,o_r=analyse(a,f0); Ps,os_,fs,o_s=analyse(b,f0)
    pr=sum(z.real for z in Pr.values()); ps=sum(z.real for z in Ps.values())
    V_['real'][n]=a; V_['real_partials'][n]=pr; V_['real_partials_mono'][n]=np.vstack([pr.mean(0)]*2)
    V_['synth'][n]=ps
    V_['synth_realstereo'][n]=stereo_like(Ps,o_s,Pr,o_r,N)
    V_['synth_realfreq'][n]=retune(Ps,o_s,Pr,o_r,N)
    cs=[abs(np.corrcoef(P[k][0,o+4800:o+24000].real,P[k][1,o+4800:o+24000].real)[0,1]) for P,o in ((Pr,o_r),(Ps,o_s)) for k in sorted(P)[:12]]
    print(n, f'L/R correlation of the first 12 partials: real {np.mean(cs[:12]):.2f}, synth {np.mean(cs[12:]):.2f}', flush=True)
L=int((GAP*len(NOTES)+0.5)*SR); out={}
for m,d in V_.items():
    z=np.zeros((2,L))
    for i,n in enumerate(NOTES):
        x=d[n]; s=int(i*GAP*SR); k=min(x.shape[1],L-s); z[:,s:s+k]+=x[:,:k]
    z*=0.9/max(1e-9,np.abs(z).max())
    p=f'{OUT}/dp2-{m}.wav'; wavfile.write(p,SR,z.T.astype(np.float32)); out[m]=p
print(json.dumps(out,indent=1))

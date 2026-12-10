"""Bass notes rebuilt from their peaks: smooth only the true string partials (each partial's peaks summed, so the
strings' beating goes), or drop every peak that isn't a partial."""
import pathlib as _pl
HERE = _pl.Path(__file__).resolve().parent  # (exec'd by the next script: its __file__, the same folder)
OUT = HERE.parents[1] / "renders" / "diagnose"; OUT.mkdir(parents=True, exist_ok=True)
import json, numpy as np
from scipy.io import wavfile
src=open(HERE/'rebuild.py').read().split('V_={m')[0]
exec(src)
NOTES=(31,36,43); GROUP_HZ=12.0

def comps(y,f0):
    n=y.shape[1]; t=np.arange(n)/SR; m=y.mean(0); fk,amp=peaks(m,f0)
    sos=butter(2,BW/(SR/2),output='sos'); C=[]
    for fr in fk:
        c=np.exp(-2j*np.pi*fr*t)
        b=np.array([sosfiltfilt(sos,(y[ch]*c).real)+1j*sosfiltfilt(sos,(y[ch]*c).imag) for ch in range(2)])
        C.append(2*b*np.conj(c))
    return fk,amp,C

def find_partials(fk,amp,f0):
    """Walk up the harmonics: predict k g sqrt(1+B k^2), take the strongest peak within 0.25 f0, refit g, B."""
    g,B=f0,0.0; got={}
    for k in range(1,400):
        pred=k*g*np.sqrt(1+B*k*k)
        if pred>FMAX: break
        sel=np.where(np.abs(fk-pred)<0.25*f0)[0]
        if len(sel)==0: continue
        j=sel[np.argmax(amp[sel])]; got[k]=j
        if len(got)>=3:
            kk=np.array(list(got)); ff=fk[list(got.values())]
            A=np.c_[kk**2,kk**4]; sol,*_=np.linalg.lstsq(A,ff**2,rcond=None)
            if sol[0]>0: g=np.sqrt(sol[0]); B=max(0.0,sol[1]/sol[0])
    return got,g,B

V_={m:{} for m in ('real','full','smoothP','onlyP')}
for n in NOTES:
    f0=440*2**((n-69)/12); a=note(real,n,V,D); N=a.shape[1]; t=np.arange(N)/SR
    fk,amp,C=comps(a,f0); got,g,B=find_partials(fk,amp,f0)
    member=np.zeros(len(fk),bool); groups=[]
    for k,j in got.items():
        idx=np.where(np.abs(fk-fk[j])<GROUP_HZ)[0]; idx=[i for i in idx if not member[i]]; member[idx]=True; groups.append(idx)
    full=sum(c.real for c in C); onlyP=sum(C[i].real for i in np.where(member)[0])
    others=full-onlyP; sm=np.zeros_like(full)
    for idx in groups:
        z=sum(C[i] for i in idx)
        for ch in range(2):
            A=np.abs(z[ch]); ph=np.unwrap(np.angle(z[ch]))
            A2=smooth(A,t,True); i0=int(np.argmax(A)); sl=np.polyfit(t[i0:],ph[i0:],1)[0]
            sm[ch]+=A2*np.cos(ph[i0]+sl*(t-t[i0]))
    V_['real'][n]=a; V_['full'][n]=full; V_['onlyP'][n]=onlyP; V_['smoothP'][n]=sm+others
    rms=lambda x: np.sqrt(np.mean(x**2))
    print(n,f'B {B:.2e}, {len(got)} partials found, {member.sum()} of {len(fk)} peaks are partials; the rest {20*np.log10(rms(others)/rms(full)):.1f} dB',flush=True)
L=int((GAP*len(NOTES)+0.5)*SR); out={}
for m,d in V_.items():
    z=np.zeros((2,L))
    for i,n in enumerate(NOTES):
        x=d[n]; s=int(i*GAP*SR); k=min(x.shape[1],L-s); z[:,s:s+k]+=x[:,:k]
    z*=0.9/max(1e-9,np.abs(z).max())
    p=f'{OUT}/rb3-{m}.wav'; wavfile.write(p,SR,z.T.astype(np.float32)); out[m]=p
print(json.dumps(out,indent=1))

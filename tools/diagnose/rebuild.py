"""Rebuild the real notes from their partials, then take features away one at a time."""
import pathlib as _pl
HERE = _pl.Path(__file__).resolve().parent  # (exec'd by the next script: its __file__, the same folder)
OUT = HERE.parents[1] / "renders" / "diagnose"; OUT.mkdir(parents=True, exist_ok=True)
import json, numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfiltfilt, find_peaks
from scipy.optimize import curve_fit
exec(open(HERE/'measure.py').read())
D=1.4; NOTES=(36,43,48,60); GAP=1.6; V=0.6; BW=6.0; FMAX=9000.0

def peaks(m,f0):
    seg=m[int(0.08*SR):]; N=1<<int(np.ceil(np.log2(len(seg))))+1
    S=np.abs(np.fft.rfft(seg*np.hanning(len(seg)),N)); f=np.fft.rfftfreq(N,1/SR)
    floor=np.median(S[(f>f0*0.5)&(f<FMAX)])
    pk,_=find_peaks(S,height=floor*6,distance=max(1,int(BW*2/(SR/N))))
    fk=f[pk]; a=S[pk]; ok=(fk>f0*0.6)&(fk<FMAX); return fk[ok],a[ok]

def partials(y,f0):
    """{k: complex analytic signal (2, n)} of harmonic k, its peaks heterodyned and kept below BW Hz."""
    n=y.shape[1]; t=np.arange(n)/SR; m=y.mean(0)
    fk,amp=peaks(m,f0)
    # stretch: fit f = k f0' sqrt(1+B k^2) on the strongest peaks of each low harmonic
    ks=np.round(fk/f0); lo=ks<=8
    B=0.0; g=f0
    for _ in range(3):
        kk=np.maximum(1,np.round(fk/(g*np.sqrt(1+B*np.round(fk/g)**2))))
        A=np.c_[kk**2,kk**4]; w=amp/amp.max()
        sol,*_=np.linalg.lstsq(A*w[:,None],(fk**2)*w,rcond=None); g=np.sqrt(max(sol[0],1e-6)); B=max(0.0,sol[1]/sol[0])
    kk=np.round(fk/(g*np.sqrt(1+B*np.round(fk/g)**2))).astype(int)
    sos=butter(2,BW/(SR/2),output='sos'); out={}
    for fr,k in zip(fk,kk):
        if k<1: continue
        c=np.exp(-2j*np.pi*fr*t)
        b=np.array([sosfiltfilt(sos,(y[ch]*c).real)+1j*sosfiltfilt(sos,(y[ch]*c).imag) for ch in range(y.shape[0])])
        out[(k,round(fr,2))]=2*b*np.conj(c)
    return out,g,B

def onset(m): return int(np.argmax(np.abs(m)>0.02*np.abs(m).max()))

def smooth(A,t,two):
    """Fit A(t) after its peak with one or two exponentials; keep the real rise before the peak."""
    pk=int(np.argmax(A[:int(0.3*SR)])); tt=t[pk:]-t[pk]; a=A[pk:]+1e-9
    sub=slice(None,None,96)
    try:
        if two:
            f=lambda x,l1,d1,l2,d2: np.logaddexp(l1-d1*x,l2-d2*x)
            p,_=curve_fit(f,tt[sub],np.log(a[sub]),p0=[np.log(a[0]),8,np.log(a[0])-1.5,1],maxfev=4000)
        else:
            f=lambda x,l1,d1: l1-d1*x
            p,_=curve_fit(f,tt[sub],np.log(a[sub]),p0=[np.log(a[0]),3],maxfev=4000)
        fit=np.exp(f(tt,*p))
    except Exception: fit=a
    return np.concatenate([A[:pk],fit])

def build(parts,n,mode,ref=None):
    t=np.arange(n)/SR; z=np.zeros((2,n))
    for k,s in parts.items():
        if mode=='full': z+=s.real; continue
        for ch in range(2):
            A=np.abs(s[ch]); ph=np.unwrap(np.angle(s[ch]))
            if mode in ('two','one'):
                A=smooth(A,t,mode=='two')
                # steady frequency: the phase's mean slope after the onset (no wobble from the beating)
                i0=int(np.argmax(A)); sl=np.polyfit(t[i0:],ph[i0:],1)[0]; ph=ph[i0]+sl*(t-t[i0])
            if mode in ('amp','freq','late'):
                o=onset(sum(v.real for v in parts.values()).mean(0))
                A2=smooth(A,t,True) if mode in ('amp','late') else A
                i0=int(np.argmax(A)); sl=np.polyfit(t[i0:],ph[i0:],1)[0]
                ph2=ph[i0]+sl*(t-t[i0]) if mode in ('freq','late') else ph
                if mode=='late':
                    # the real first 100 ms after the onset, then smooth (20 ms crossfade, phase-continuous)
                    c0=o+int(0.1*SR); w=np.clip((np.arange(n)-c0)/(0.02*SR),0,1)
                    ph2=ph2-(ph2[c0]-ph[c0])
                    A=(1-w)*A+w*A2; ph=(1-w)*ph+w*ph2
                else: A,ph=A2,ph2
            if mode=='levels':
                r=ref.get(k[0],0.0); A=A*r
            z[ch]+=A*np.cos(ph)
    return z

def level(parts):
    """Per harmonic, the mean amplitude over 0.05-0.3 s after the onset."""
    m=sum(s.real for s in parts.values()).mean(0); o=onset(m); sl=slice(o+int(0.05*SR),o+int(0.3*SR))
    lv={}
    for (k,_),s in parts.items(): lv[k]=lv.get(k,0.0)+float(np.mean(np.abs(s[:,sl]))**2)
    return {k:np.sqrt(v) for k,v in lv.items()}

V_={m:{} for m in ('real','full','amp','freq','late')}
for n in NOTES:
    f0=440*2**((n-69)/12)
    a=note(real,n,V,D); b=note(syn,n,V,D)
    pr,g,B=partials(a,f0); ps,_,_=partials(b,f0)
    lr,ls=level(pr),level(ps)
    ref={k:(ls.get(k,0.0)/lr[k] if lr[k]>0 else 0.0) for k in lr}
    # keep the overall level: ratio normalised so the loudest-harmonics' total matches
    tot=np.sqrt(sum((lr[k]*ref[k])**2 for k in lr)/sum(lr[k]**2 for k in lr)); ref={k:v/tot for k,v in ref.items()}
    V_['real'][n]=a
    for m in ('full','amp','freq','late'): V_[m][n]=build(pr,a.shape[1],m)
    rms=lambda x: np.sqrt(np.mean(x**2))
    print(n,f'B {B:.2e}, {len(lr)} harmonics, {len(pr)} peaks; full rebuild residual {20*np.log10(rms(a-V_["full"][n])/rms(a)):.1f} dB',flush=True)
L=int((GAP*len(NOTES)+0.5)*SR); out={}
for m,d in V_.items():
    z=np.zeros((2,L))
    for i,n in enumerate(NOTES):
        x=d[n]; s=int(i*GAP*SR); k=min(x.shape[1],L-s); z[:,s:s+k]+=x[:,:k]
    z*=0.9/max(1e-9,np.abs(z).max())
    p=f'{OUT}/rb2-{m}.wav'; wavfile.write(p,SR,z.T.astype(np.float32)); out[m]=p
print(json.dumps(out,indent=1))

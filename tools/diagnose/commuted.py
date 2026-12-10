"""Prototype commuted synthesis offline: the real Salamander notes minus their string partials (what's left: the
hammer's knock, the board and body), mixed under the synthesized strings."""
import pathlib as _pl
HERE = _pl.Path(__file__).resolve().parent  # (exec'd by the next script: its __file__, the same folder)
OUT = HERE.parents[1] / "renders" / "diagnose"; OUT.mkdir(parents=True, exist_ok=True)
import json, numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfiltfilt, find_peaks
exec(open(HERE/'measure.py').read())
D=1.4; NOTES=(36,43,48,60); GAP=1.6; V=0.6

def residual(y, f0, bw=6.0, fmax=9000.0):
    """y: (2, n). Remove every steady spectral peak (partials, the unison strings' doublets) by heterodyning each
    to 0 Hz, keeping what changes slower than bw Hz, and subtracting it."""
    n=y.shape[1]; t=np.arange(n)/SR
    m=y.mean(0); seg=m[int(0.08*SR):]
    N=1<<int(np.ceil(np.log2(len(seg))))+1
    S=np.abs(np.fft.rfft(seg*np.hanning(len(seg)),N)); f=np.fft.rfftfreq(N,1/SR)
    floor=np.median(S[(f>f0*0.5)&(f<fmax)])
    pk,_=find_peaks(S,height=floor*6,distance=max(1,int(bw*2/(SR/N))))
    fk=f[pk]; fk=fk[(fk>f0*0.6)&(fk<fmax)]
    sos=butter(2,bw/(SR/2),output='sos')
    r=y.copy()
    for fr in fk:
        c=np.exp(-2j*np.pi*fr*t)
        for ch in range(y.shape[0]):
            b=sosfiltfilt(sos,(y[ch]*c).real)+1j*sosfiltfilt(sos,(y[ch]*c).imag)
            r[ch]-=2*(b*np.conj(c)).real
    on=int(np.argmax(np.abs(m)>0.02*np.abs(m).max()))
    r[:,:max(0,on-48)]=0
    return r,len(fk)

out={}
real_n={}; syn_n={}; res_n={}
for n in NOTES:
    f0=440*2**((n-69)/12)
    a=note(real,n,V,D); b=note(syn,n,V,D)
    r,k=residual(a,f0)
    rms=lambda x: np.sqrt(np.mean(x**2))
    print(n, f'{k} peaks removed; residual {20*np.log10(rms(r)/rms(a)):.1f} dB vs the real note; synth/real level {20*np.log10(rms(b)/rms(a)):.1f} dB',flush=True)
    real_n[n]=a; syn_n[n]=b; res_n[n]=r*(rms(b)/rms(a))
L=int((GAP*len(NOTES)+0.5)*SR)
def seq(d):
    z=np.zeros((2,L))
    for i,n in enumerate(NOTES):
        x=d[n]; s=int(i*GAP*SR); m=min(x.shape[1],L-s); z[:,s:s+m]+=x[:,:m]
    return z
for tag,g in (('cur',0.0),('res05',0.5),('res1',1.0)):
    z=seq(syn_n)+g*seq(res_n)
    p=f'{OUT}/comm-{tag}.wav'; wavfile.write(p,SR,z.T.astype(np.float32)); out[tag]=p
p=f'{OUT}/comm-resonly.wav'; wavfile.write(p,SR,seq(res_n).T.astype(np.float32)); out['resonly']=p
p=f'{OUT}/comm-real.wav'; wavfile.write(p,SR,seq(real_n).T.astype(np.float32)); out['real']=p
print(json.dumps(out,indent=1))

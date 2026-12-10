import pathlib as _pl
HERE = _pl.Path(__file__).resolve().parent  # (exec'd by the next script: its __file__, the same folder)
OUT = HERE.parents[1] / "renders" / "diagnose"; OUT.mkdir(parents=True, exist_ok=True)
import math, numpy as np
from mcpsynth import engine as E
SR=E.SR; TAU=2*math.pi
def Bof(f,st): return min(E.STIFF_B*st*st*((f/261.63)**E.STIFF_EXP+E.STIFF_BASS*(65.4/f)**2),0.05)
def kof(w,w0,B):
    # partial index (continuous) at angular freq w: k sqrt(1+B k^2) = (w/w0) sqrt(1+B)
    r=(w/w0)*math.sqrt(1+B)
    return np.sqrt((np.sqrt(1+4*B*r*r)-1)/(2*B)) if B>0 else r
def design(f,B,fmax,beta=1.0,ngrid=8192):
    """Biquad allpass cascade whose phase makes the loop's partials sit at k f sqrt(1+Bk^2)/sqrt(1+B) up to fmax.
    Returns (sections [(a1,a2)], N_total_delay_samples)."""
    w0=TAU*f/SR; wm=TAU*fmax/SR
    w=np.linspace(1e-4,math.pi,ngrid)
    k=kof(w,w0,B); dk=np.gradient(k,w)            # dk/dw
    tau_need=TAU*dk                                # total loop group delay needed (samples)
    tm=float(np.interp(wm,w,tau_need))
    tau_ap=np.where(w<=wm,tau_need-tm,0.0)         # the allpass carries what exceeds the delay at fmax
    phi=np.concatenate([[0],np.cumsum((tau_ap[1:]+tau_ap[:-1])/2*np.diff(w))])
    ns=int(phi[-1]/TAU)
    if ns<1: return [],tm
    targets=TAU*(np.arange(ns)+0.5)
    wp=np.interp(targets,phi,w)
    secs=[]
    for i in range(ns):
        lo=wp[i-1] if i>0 else 0.0; hi=wp[i+1] if i<ns-1 else min(math.pi,2*wp[i]-wp[i-1])
        bw=(hi-lo)/2
        rho=math.exp(-beta*bw)
        secs.append((-2*rho*math.cos(wp[i]),rho*rho))
    return secs,tm
def ap_phase(secs,w):
    z=np.exp(-1j*w); ph=np.zeros_like(w)
    for a1,a2 in secs:
        H=(a2+a1*z+z*z)/(1+a1*z+a2*z*z); ph+=np.unwrap(np.angle(H))
    return ph
def errors(f,B,secs,fmax_eval=10000):
    """Cents error of partials when the loop = delay D + allpass, D set so the fundamental is exact."""
    w0=TAU*f/SR
    w=np.linspace(1e-4,math.pi*0.95,200000)
    pa=ap_phase(secs,w) if secs else np.zeros_like(w)
    pa0=np.interp(w0,w,pa)
    D=(TAU+pa0)/w0           # total phase at w0 = -D w0 + pa0 = -2pi
    tot=-D*w+pa              # loop phase
    ks=np.arange(1,int(fmax_eval/f)+1)
    want=ks*f*np.sqrt((1+B*ks**2)/(1+B))
    ok=want<0.45*SR; ks,want=ks[ok],want[ok]
    got=np.interp(-TAU*ks,tot[::-1],w[::-1])*SR/TAU
    return ks,want,1200*np.log2(got/want),D

def opt(f,B,fmax=5000,secs0=None,iters=200):
    from scipy.optimize import least_squares
    if secs0 is None: secs0,_=design(f,B,fmax,0.6)
    ns=len(secs0)
    th0=np.array([math.acos(max(-1,min(1,-a1/(2*math.sqrt(a2))))) for a1,a2 in secs0]); r0=np.array([math.sqrt(a2) for a1,a2 in secs0])
    x0=np.concatenate([th0,np.log(1-r0)])
    ks=np.arange(1,int(fmax/f)+1); want=ks*f*np.sqrt((1+B*ks**2)/(1+B)); ok=want<0.45*SR; ks,want=ks[ok],want[ok]
    wk=TAU*want/SR; w0=TAU*f/SR; wt=1/np.sqrt(ks)
    def secs_of(x):
        th=np.clip(x[:ns],1e-3,math.pi-1e-3); r=1-np.exp(np.minimum(x[ns:],-1e-4))
        return [(-2*ri*math.cos(ti),ri*ri) for ti,ri in zip(th,r)]
    def phase(secs,w):
        z=np.exp(-1j*np.atleast_1d(w)); ph=np.zeros(len(np.atleast_1d(w)))
        for a1,a2 in secs:
            # allpass phase via exact formula: H = (a2 + a1 z + z^2)/(1 + a1 z + a2 z^2): phase = -2 angle(1 + a1 z + a2 z^2) - 2w ... use continuous form
            den=1+a1*z+a2*z*z
            ph+=-2*w*np.ones_like(ph)*0 + (np.angle(np.conj(den)) - np.angle(den)) - 2*np.atleast_1d(w)
        return ph
    def res(x):
        s=secs_of(x)
        # phase of allpass relative: phi(w) = -2w - 2 arg(den(w)) (continuous, unwrapped via arg of den which stays in (-pi,pi) for stable)
        pk=phase(s,wk); p0=phase(s,w0)[0]
        D=(TAU+p0)/w0
        # target: -D wk + pk = -2 pi k  -> residual in cents approx: phase error / (2 pi k) * 1200/ln2
        e=(-D*wk+pk+TAU*ks)/(TAU*ks)*1200/math.log(2)
        return e*wt
    s=least_squares(res,x0,max_nfev=iters*len(x0),x_scale='jac')
    return secs_of(s.x)

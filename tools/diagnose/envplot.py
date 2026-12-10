import pathlib as _pl
HERE = _pl.Path(__file__).resolve().parent  # (exec'd by the next script: its __file__, the same folder)
OUT = HERE.parents[1] / "renders" / "diagnose"; OUT.mkdir(parents=True, exist_ok=True)
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
exec(open(HERE/'rebuild2.py').read().split("V_={m:{} for m in ('real','full','smoothP'")[0])
D=4.0; n=36; f0=440*2**((n-69)/12)
fig,ax=plt.subplots(4,4,figsize=(16,11),sharex=True)
for lbl,p,col in (('real',real,'C0'),('synth',syn,'C3')):
    a=note(p,n,V,D); t=np.arange(a.shape[1])/SR
    fk,amp,C=comps(a,f0); got,g,B=find_partials(fk,amp,f0)
    for i,k in enumerate((1,2,3,4,5,6,8,10,12,15,18,22,26,30,36,44)):
        if k not in got: continue
        j=got[k]; idx=np.where(np.abs(fk-fk[j])<GROUP_HZ)[0]
        z=sum(C[q] for q in idx).mean(0); dB=20*np.log10(np.abs(z)+1e-9)
        o=int(np.argmax(np.abs(a.mean(0))>0.02*np.abs(a).max()))
        A=ax.flat[i]; A.plot(t[o::48]-t[o],dB[o::48]-dB[o:].max(),col,lw=0.8,label=lbl); A.set_title(f'C2 partial {k} ({fk[j]:.0f} Hz)',fontsize=9); A.set_ylim(-60,3); A.grid(alpha=.3)
ax.flat[0].legend(); fig.tight_layout(); fig.savefig(f'{OUT}/env-c2.png',dpi=70); print('ok')

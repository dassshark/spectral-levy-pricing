# MLE experiments for the 2nd review (remark D). usage: mle.py MODE OUT.json
#  MODE mix025   : mixture data, grid [-0.25,0.25] (as in article, seeds 777) + share outside grid
#  MODE mixadapt : same samples, grid widened to cover all observations
#  MODE kou025 / kouadapt : correctly specified control: Kou data, Kou MLE
import os, sys, json, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core import *
from scipy.optimize import minimize
from scipy import stats
MODE, OUTF = sys.argv[1], sys.argv[2]
REP=20; NS=[1638,5*1638,20*1638]; DX=0.5/2**15
def raw_q(fam,q,xi):
    xi=np.asarray(xi,dtype=np.complex128)
    if fam=="Merton": return -0.5*q["sigma"]**2*xi**2+q["lam"]*(np.exp(1j*q["m"]*xi-0.5*q["delta"]**2*xi**2)-1)
    if fam=="Kou": return -0.5*q["sigma"]**2*xi**2+q["lam"]*(q["p"]*q["ep"]/(q["ep"]-1j*xi)+(1-q["p"])*q["em"]/(q["em"]+1j*xi)-1)
    return -np.log(1-1j*q["theta"]*q["nu"]*xi+0.5*q["sigma"]**2*q["nu"]*xi**2)/q["nu"]
FAM={"Merton":(lambda t:dict(sigma=np.exp(t[0]),lam=np.exp(t[1]),m=t[2],delta=np.exp(t[3])),np.array([np.log(.15),0.0,-0.05,np.log(.1)])),
 "Kou":(lambda t:dict(sigma=np.exp(t[0]),lam=np.exp(t[1]),p=1/(1+np.exp(-t[2])),ep=1+np.exp(t[3]),em=1+np.exp(t[4])),np.array([np.log(.15),0.0,0.0,np.log(9.),np.log(7.)])),
 "VG":(lambda t:dict(sigma=np.exp(t[0]),theta=t[1],nu=np.exp(t[2])),np.array([np.log(.3),-0.1,np.log(.2)]))}
def admissible(fam,q): return fam!="VG" or (1-q["theta"]*q["nu"]-0.5*q["sigma"]**2*q["nu"]>0)
class Grid:
    def __init__(s,half):
        s.half=half; s.NG=int(2**np.ceil(np.log2(2*half/DX))); s.dx=2*half/s.NG
        s.X=-half+s.dx*np.arange(s.NG); s.XI=2*np.pi*np.fft.fftfreq(s.NG,s.dx)
    def dens(s,t,fam,xc):
        q=FAM[fam][0](t); h=1e-5; d0=(raw_q(fam,q,h)-raw_q(fam,q,-h))/(2*h)
        phi=np.exp(DT*(raw_q(fam,q,s.XI)-s.XI*d0))
        f=np.real(np.fft.fft(phi*np.exp(1j*s.XI*s.half)))/(s.NG*s.dx)
        return np.interp(xc,s.X,f)
    def nll(s,t,xc,fam):
        q=FAM[fam][0](t)
        if not admissible(fam,q): return 1e10
        v=np.log(np.maximum(s.dens(t,fam,xc),1e-300))
        return -v.sum() if np.all(np.isfinite(v)) else 1e10
def price_param(fam,t):
    q=FAM[fam][0](t)
    if not admissible(fam,q): return np.nan
    mu=R-float(np.real(raw_q(fam,q,-1j))); psi=lambda xi: 1j*mu*np.asarray(xi)+raw_q(fam,q,xi)
    with np.errstate(all="ignore"): return float(put_spec(0.0,1.0,S0,c_put,lam30,psi)[0])
def ci95(a): a=np.asarray(a); a=a[np.isfinite(a)]; return float(stats.t.ppf(0.975,len(a)-1)*a.std(ddof=1)/np.sqrt(len(a)))
if MODE.startswith("mix"):
    fams=("Merton","Kou","VG"); seed=777; simf=sim_mix; Vtrue=lewis_put(S0,S0,1.0,psi_mix)
else:
    fams=("Kou",); seed=778; simf=lambda n,dt,rng: MU_G*dt+sim_kou(n,dt,rng); Vtrue=lewis_put(S0,S0,1.0,PSI["Kou"])
adapt=MODE.endswith("adapt")
ssm=np.random.SeedSequence(seed).spawn(len(NS)*REP); k=0; out=[]; t0=time.time()
for n in NS:
    Pr={"nonparametric":[],**{f:[] for f in fams}}; share_out=[]; share_bad={f:[] for f in fams}; halfs=[]; params={f:[] for f in fams}
    for r_ in range(REP):
        x=simf(n,DT,np.random.default_rng(ssm[k])); k+=1; xc=x-x.mean()
        share_out.append(float(np.mean(np.abs(xc)>0.25)))
        half=max(0.25,1.1*np.abs(xc).max()) if adapt else 0.25; halfs.append(half); g=Grid(half)
        Pr["nonparametric"].append(float(put_spec(0.0,1.0,S0,c_put,lam30,psi_hat_Q(x))[0]))
        for fam in fams:
            res=minimize(g.nll,FAM[fam][1],args=(xc,fam),method="Nelder-Mead",options=dict(maxfev=1200,xatol=1e-4,fatol=1e-3))
            Pr[fam].append(price_param(fam,res.x)); share_bad[fam].append(float(np.mean(g.dens(res.x,fam,xc)<=1e-300)))
            params[fam].append({kk:float(vv) for kk,vv in FAM[fam][0](res.x).items()})
        print(MODE,n,r_,round(time.time()-t0),flush=True)
    row={"n":n,"V_true":Vtrue,"share_outside_025_mean":float(np.mean(share_out)),"share_outside_025_max":float(np.max(share_out)),
         "half_max":float(np.max(halfs)),"half_mean":float(np.mean(halfs))}
    for m,v in Pr.items():
        v=np.array(v); e=np.abs(v-Vtrue)
        row[m]=dict(mae=float(np.nanmean(e)),mae_ci95=ci95(e),sd=float(np.nanstd(v,ddof=1)),bias=float(np.nanmean(v-Vtrue)),
                    bias_ci95=ci95(v-Vtrue),nan=int(np.sum(~np.isfinite(v))),prices=v.tolist())
    for f in fams: row[f]["share_density_floor"]=float(np.mean(share_bad[f])); row[f]["params"]=params[f]
    if len(fams)==3:
        errs=np.vstack([np.abs(np.array(Pr[f])-Vtrue) for f in fams])
        row["share_np_better_%"]=float(100*np.mean(np.abs(np.array(Pr["nonparametric"])-Vtrue)<np.nanmin(errs,axis=0)))
    out.append(row); json.dump(out,open(OUTF,"w"),indent=1)
print("done",time.time()-t0)

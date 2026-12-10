# Remark A: numerical check of the Esscher rule (16)-(17) on pure-jump (VG) data.
import os, sys, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core import *
from scipy.optimize import brentq
from scipy import stats
th=P["VG"]["theta"]
def psiP_vg(xi):  # sim_vg is centred: theta*(g-dt) -> exponent raw_VG - i theta xi; plus drift MU_G
    xi=np.asarray(xi,dtype=np.complex128); return 1j*(MU_G-th)*xi+raw("VG",xi)
a_m,a_p=-9.488,11.710
f=lambda t: float(np.real(psiP_vg(-1j*(1+t))-psiP_vg(-1j*t)))-R
TH=brentq(f,a_m+1e-6,a_p-1-1e-6)
psiQ_true=lambda xi: psiP_vg(np.asarray(xi,dtype=np.complex128)-1j*TH)-psiP_vg(-1j*TH)
assert abs(psiQ_true(-1j)-R)<1e-10
Vtrue=lewis_put(S0,S0,1.0,psiQ_true)
# drift-corrected "truth" for comparison of conventions
cdr=R-float(np.real(psiP_vg(-1j))); psiD=lambda xi: psiP_vg(xi)+1j*np.asarray(xi,dtype=np.complex128)*cdr
Vdrift=lewis_put(S0,S0,1.0,psiD)
def psi_hat_esscher(x,dt=DT,r=R):
    mu=x.mean()/dt; xt=x-x.mean()
    F=lambda t: mu+np.mean(np.exp(t*xt)*np.expm1(xt))/dt-r
    lo,hi=-1.0,1.0
    while F(lo)>0: lo*=2
    while F(hi)<0: hi*=2
    t=brentq(F,lo,hi,xtol=1e-12)
    w=np.exp(t*xt)
    def psi(xi):
        xi=np.atleast_1d(np.asarray(xi,dtype=np.complex128))
        return np.array([np.mean(w*np.expm1(1j*f_*xt)) for f_ in xi])/dt+1j*mu*xi
    return psi,t
def ci95(a): a=np.asarray(a); return float(stats.t.ppf(0.975,len(a)-1)*a.std(ddof=1)/np.sqrt(len(a)))
Ns=[1638,5*1638,20*1638,100*1638]; REP=50
ss=np.random.SeedSequence(2025).spawn(len(Ns)*REP); k=0; rows=[]
V_basis=float(put_spec(0.0,1.0,S0,c_put,lam30,psiQ_true)[0])
for n in Ns:
    E=[];D=[];T=[];mart=[]
    for _ in range(REP):
        x=MU_G*DT+sim_vg(n,DT,np.random.default_rng(ss[k])); k+=1
        ps,t=psi_hat_esscher(x); T.append(t); mart.append(abs(ps(-1j)[0]-R))
        E.append(float(put_spec(0.0,1.0,S0,c_put,lam30,ps)[0])); D.append(float(put_spec(0.0,1.0,S0,c_put,lam30,psi_hat_Q(x))[0]))
    E=np.array(E);D=np.array(D)
    rows.append(dict(n=n,years=n/N_H_YEAR,esscher_mae=float(np.mean(abs(E-Vtrue))),esscher_mae_ci=ci95(abs(E-Vtrue)),esscher_bias=float(np.mean(E-Vtrue)),esscher_bias_ci=ci95(E-Vtrue),
        esscher_sd=float(E.std(ddof=1)),theta_mean=float(np.mean(T)),theta_sd=float(np.std(T,ddof=1)),max_mart_err=float(max(mart)),
        drift_mae=float(np.mean(abs(D-Vtrue))),drift_bias=float(np.mean(D-Vtrue)),drift_bias_ci=ci95(D-Vtrue),drift_sd=float(D.std(ddof=1)),
        drift_mae_vs_Vdrift=float(np.mean(abs(D-Vdrift)))))
    print(rows[-1],flush=True)
json.dump(dict(theta_true=TH,V_true_esscher=Vtrue,V_true_drift=Vdrift,V_basis=V_basis,basis_err=abs(V_basis-Vtrue),rows=rows),open(sys.argv[1] if len(sys.argv)>1 else "esscher.json","w"),indent=1)

# Core copied from Spectral_Levy_final.ipynb (cells 2, 3, 22)
import numpy as np
from scipy.integrate import quad
R=0.05; S0=100.0; L=4.0
P=dict(BS=dict(sigma=0.20),Merton=dict(sigma=0.15,lam=1.5,m=-0.05,delta=0.10),
       Kou=dict(sigma=0.15,lam=2.0,p=0.6,ep=10.0,em=8.0),VG=dict(sigma=0.30,theta=-0.10,nu=0.20))
def raw(model,xi):
    xi=np.asarray(xi,dtype=np.complex128); q=P[model]
    if model=="BS": return -0.5*q["sigma"]**2*xi**2
    if model=="Merton": return -0.5*q["sigma"]**2*xi**2+q["lam"]*(np.exp(1j*q["m"]*xi-0.5*q["delta"]**2*xi**2)-1)
    if model=="Kou": return (-0.5*q["sigma"]**2*xi**2+q["lam"]*(q["p"]*q["ep"]/(q["ep"]-1j*xi)+(1-q["p"])*q["em"]/(q["em"]+1j*xi)-1))
    if model=="VG": return -np.log(1-1j*q["theta"]*q["nu"]*xi+0.5*q["sigma"]**2*q["nu"]*xi**2)/q["nu"]
def make_psi(model):
    mu=R-float(np.real(raw(model,-1j)))
    return lambda xi: 1j*mu*np.asarray(xi,dtype=np.complex128)+raw(model,xi)
PSI={m:make_psi(m) for m in P}
W,MU_G=np.array([0.4,0.3,0.3]),0.08
def psiP_mix(xi):
    xi=np.asarray(xi,dtype=np.complex128)
    return 1j*MU_G*xi+raw("Kou",W[0]*xi)+raw("Merton",W[1]*xi)+raw("VG",W[2]*xi)
_corr=R-float(np.real(psiP_mix(-1j)))
def psi_mix(xi):
    xi=np.asarray(xi,dtype=np.complex128); return psiP_mix(xi)+1j*xi*_corr
def lambdas_for(Nh,beta=1.0):
    xi=np.pi*np.arange(1,Nh+1)**beta/L; return np.concatenate([[1.0,0.0],1j*xi,-1j*xi])
Gput=lambda x: np.maximum(1-np.exp(x),0.0)
def gl_nodes(Lh=None,n_half=1000,pan=8,kinks=(0.0,)):
    Lh=L if Lh is None else Lh
    t,w=np.polynomial.legendre.leggauss(max(n_half//pan,2))
    edges=np.array([-Lh,*kinks,Lh]); xs,ws=[],[]
    for a,b in zip(edges[:-1],edges[1:]):
        e=np.linspace(a,b,pan+1)
        for i in range(pan):
            h=(e[i+1]-e[i])/2; xs.append(h*t+(e[i+1]+e[i])/2); ws.append(h*w)
    return np.concatenate(xs),np.concatenate(ws)
def fit(lam,G=Gput):
    Nh=(len(lam)-2)//2; x,w=gl_nodes(L,max(1000,4*Nh)); sw=np.sqrt(w)
    A=np.exp(x[:,None]*lam[None,:])*sw[:,None]
    return np.linalg.lstsq(A,G(x)*sw,rcond=None)[0]
def put_spec(x,tau,K,c,lam,psi):
    g=psi(-1j*lam); x=np.atleast_1d(x)
    v=(c[None,:]*np.exp(lam[None,:]*x[:,None]+g[None,:]*tau)).sum(1)
    return K*np.exp(-R*tau)*np.real(v)
def lewis_call(S,K,tau,psi,umax=200):
    x=np.log(S/K); f=lambda u: np.real(np.exp(1j*u*x+tau*psi(u-0.5j)))/(u*u+0.25)
    I=quad(f,0,umax,limit=500)[0]; return S-np.sqrt(S*K)*np.exp(-R*tau)*I/np.pi
def lewis_put(S,K,tau,psi): return lewis_call(S,K,tau,psi)+K*np.exp(-R*tau)-S
SIGMA_KOU,LAM_KOU,P_KOU,ETA_PLUS,ETA_MINUS=P["Kou"]["sigma"],P["Kou"]["lam"],P["Kou"]["p"],P["Kou"]["ep"],P["Kou"]["em"]
SIGMA_MER,LAM_MER,M_MER,DELTA_MER=P["Merton"]["sigma"],P["Merton"]["lam"],P["Merton"]["m"],P["Merton"]["delta"]
SIGMA_VG,THETA_VG,NU_VG=P["VG"]["sigma"],P["VG"]["theta"],P["VG"]["nu"]
N_H_YEAR=int(6.5*252); DT=1.0/N_H_YEAR
def sim_kou(n,dt,rng):
    dW=rng.normal(0,np.sqrt(dt),n); cnt=rng.poisson(LAM_KOU*dt,n); tot=int(cnt.sum()); js=np.zeros(n)
    if tot:
        up=rng.random(tot)<P_KOU; j=np.empty(tot); j[up]=rng.exponential(1/ETA_PLUS,up.sum()); j[~up]=-rng.exponential(1/ETA_MINUS,(~up).sum())
        np.add.at(js,np.repeat(np.arange(n),cnt),j)
    return SIGMA_KOU*dW+js
def sim_merton(n,dt,rng):
    dW=rng.normal(0,np.sqrt(dt),n); cnt=rng.poisson(LAM_MER*dt,n); tot=int(cnt.sum()); js=np.zeros(n)
    if tot: np.add.at(js,np.repeat(np.arange(n),cnt),rng.normal(M_MER,DELTA_MER,tot))
    return SIGMA_MER*dW+js
def sim_vg(n,dt,rng):
    g=rng.gamma(dt/NU_VG,NU_VG,n); return THETA_VG*(g-dt)+SIGMA_VG*np.sqrt(g)*rng.standard_normal(n)
def sim_mix(n,dt,rng): return MU_G*dt+W[0]*sim_kou(n,dt,rng)+W[1]*sim_merton(n,dt,rng)+W[2]*sim_vg(n,dt,rng)
def psi_hat_Q(x,dt=DT,r=R):
    xt=x-x.mean(); drift=(r-np.mean(np.expm1(xt))/dt)
    def psi(xi):
        xi=np.atleast_1d(np.asarray(xi,dtype=np.complex128))
        return np.array([np.mean(np.expm1(1j*f*xt)) for f in xi])/dt+1j*xi*drift
    return psi
lam30=lambdas_for(30); c_put=fit(lam30)

import numpy as np
from scipy.integrate import quad
from scipy.special import gammaln
from scipy.stats import norm
R=0.05; s,t,v=0.30,-0.10,0.20
raw=lambda u: -np.log(1-1j*t*v*u+0.5*s*s*v*u*u)/v
MU=R-float(raw(-1j).real); psi=lambda u: 1j*MU*u+raw(u)
tau=0.01; K=100.0
def lewis_put(S,U):
    x=np.log(S/K); f=lambda u: np.real(np.exp(1j*u*x+tau*psi(u-0.5j)))/(u*u+0.25)
    if U is None:
        I=quad(lambda u: np.real(np.exp(tau*psi(u-0.5j)))/(u*u+.25),0,200,weight='cos',wvar=x,limit=2000)[0] if False else None
    I=quad(f,0,U,limit=5000)[0]
    call=S-np.sqrt(S*K)*np.exp(-R*tau)*I/np.pi; return call+K*np.exp(-R*tau)-S
def vg_gamma_put(S):
    a=tau/v
    def integ(g):
        # conditional BS: X|G=g ~ N(MU*tau + t*g, s^2 g)
        m=np.log(S)+MU*tau+t*g; sd=s*np.sqrt(g)
        d=(np.log(K)-m)/sd
        put=K*norm.cdf(d)-np.exp(m+0.5*sd*sd)*norm.cdf(d-sd)
        return put*np.exp((a-1)*np.log(g)-g/v-gammaln(a)-a*np.log(v))
    return np.exp(-R*tau)*(quad(integ,0,0.02,limit=500,points=[1e-8,1e-6,1e-4])[0]+quad(integ,0.02,np.inf,limit=500)[0])
print("ATM [0,200]:",lewis_put(100,200),"gamma:",vg_gamma_put(100.0))
# spectral with 2^20-node discrete LSQ via plain projection approx: use continuous GL fit as in core (Nh large)
L=4.0
def spec_put(S,Nh):
    # exact discrete LSQ on uniform grid via FFT, as in notebook fit_spectral: approximate with direct Fourier coefficients of residual
    N=2**20; x=-L+2*L*np.arange(N)/N
    G=np.maximum(1-np.exp(x),0)
    # basis: 1, e^x, harmonics up to Nh (periodic grid) -> solve small LSQ for (1,e^x) after projecting harmonics out
    F=np.fft.fft(G)/N; E=np.fft.fft(np.exp(x))/N
    k=np.fft.fftfreq(N,1/N); keep=(np.abs(k)<=Nh)&(k!=0)
    # residual after removing harmonics: r = f - P f ; LSQ for c0,c1 on residual subspace
    def resid(f):
        Ff=np.fft.fft(f); Ff[keep]=0; return np.real(np.fft.ifft(Ff))
    A=np.stack([resid(np.ones(N)),resid(np.exp(x))],1); b=resid(G)
    c01=np.linalg.lstsq(A,b,rcond=None)[0]
    Fr=np.fft.fft(G-c01[0]-c01[1]*np.exp(x))/N
    xs=np.log(np.atleast_1d(S)/K)
    phase=np.exp(1j*np.pi*k*0)  # grid starts at -L: coefficient of e^{i pi k x/L} is Fr * e^{i pi k}
    ks=k[keep]; ck=Fr[keep]*np.exp(1j*np.pi*ks)
    xi=np.pi*ks/L
    U=c01[0]+c01[1]*np.exp(xs+R*tau)+np.real(np.exp(1j*np.outer(xs,xi))@(ck*np.exp(tau*psi(xi))))
    return K*np.exp(-R*tau)*U
for x0 in [-0.001,np.log(99.809062/100)]:
    S=K*np.exp(x0); ref=vg_gamma_put(S)
    print("x=%.5f ref=%.6f"%(x0,ref), {Nh:float(abs(spec_put(S,Nh)[0]-ref)/ref) for Nh in [4096,8192,16384]})

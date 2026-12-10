import os, sys, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core import *
out={}
for Nh in (30,60):
    lam=lambdas_for(Nh); c=fit(lam)
    xs=np.linspace(-L,L,400001)
    G=np.real(np.exp(np.outer(xs,lam))@c) if False else None
    # evaluate in chunks
    e=[]
    for ch in np.array_split(xs,40):
        e.append(np.real(np.exp(np.outer(ch,lam))@c)-Gput(ch))
    e=np.concatenate(e)
    xq,wq=gl_nodes(L,4000); eq=np.real(np.exp(np.outer(xq,lam))@c)-Gput(xq)
    out[Nh]=dict(d=complex(c[0]).real,const=complex(c[1]).real,sup_err=float(np.abs(e).max()),argsup=float(xs[np.abs(e).argmax()]),
                 sup_err_inner1=float(np.abs(e[np.abs(xs)<=1]).max()),sup_err_outside_kink=float(np.abs(e[np.abs(xs)>=0.1]).max()),
                 rms=float(np.sqrt((wq*eq**2).sum()/(2*L))),Hsup=float(np.abs(np.real(np.exp(np.outer(xs[::100],lam[1:]))@c[1:])).max()))
Lv=4.0; out["cond_lb_L4"]=float(np.sqrt(np.sinh(2*Lv)/(2*Lv))); out["cond_lb_L8"]=float(np.sqrt(np.sinh(16)/16))
lam=lambdas_for(30); x,w=gl_nodes(L,1000); A=np.exp(x[:,None]*lam[None,:])*np.sqrt(w)[:,None]; out["cond_weighted_A_Nh30"]=float(np.linalg.cond(A))
xg=np.linspace(-L,L,10000); out["cond_grid_A_Nh30"]=float(np.linalg.cond(np.exp(xg[:,None]*lam[None,:])))
# column-scaled
A2=A/np.linalg.norm(A,axis=0); out["cond_scaled_Nh30"]=float(np.linalg.cond(A2))
print(json.dumps(out,indent=1)); json.dump(out,open(sys.argv[1] if len(sys.argv)>1 else "misc.json","w"),indent=1)

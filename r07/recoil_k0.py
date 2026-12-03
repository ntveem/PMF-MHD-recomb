"""k -> 0 Lya line solve on the table grid (+-1000, 100001) with the Fokker-Planck recoil drift eta (eta = 0: no recoil);
same discretisation as hompsd/fullk.  kernels0 returns (Abar0, Cbar0, Abar0/(1+psc Cbar0), fbar, f)."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np
from scipy.linalg import solve_banded
from scipy.interpolate import splrep, splint, splev
from pmhd import pars, cons
X=np.linspace(-1000,1000,100001); DX=X[1]-X[0]
def op(z,tau,eta,pab,phi):
    psc=1-pab; pm=(phi[:-1]+phi[1:])/2; n=len(X); j=np.arange(1,n-1); c=tau*psc/(2*DX)
    ab=np.zeros((3,n))
    ab[0,j+1]= 1 + c*pm[j]*(1+eta*DX/2)
    ab[1,j]  = -1 + c*(pm[j]*(-1+eta*DX/2) - pm[j-1]*(1+eta*DX/2)) - tau*pab*DX*phi[j]
    ab[2,j-1]= -c*pm[j-1]*(-1+eta*DX/2)
    ab[1,0]=-1; ab[0,1]=1; ab[1,-1]=1
    return ab
def lsolve(ab,rhs_interior,bc_blue):
    b=np.zeros(len(X)); b[1:-1]=rhs_interior; b[-1]=bc_blue
    return solve_banded((1,1),ab,b)
def avg(g,phi): return splint(X[0],X[-1],splrep(X,g*phi))
def kernels0(z, tau, feq, fplus, eta=0.0, pab=None):
    pab=pars.pab(z) if pab is None else pab; psc=1-pab; phi=pars.voigt(X,z)
    ab=op(z,tau,eta,pab,phi)
    u=lsolve(ab,-tau*DX*phi[1:-1],0.0); ub=avg(u,phi)          # C basis (S=1, f+=0)
    v=lsolve(ab,np.zeros(len(X)-2),fplus); vb=avg(v,phi)
    fbar=(feq*ub+vb)/(1+psc*ub); S=feq-psc*fbar
    f=S*u+v
    # source f' * dx  (repo uses spline derivative of f at x_j times dx)
    fprime=splev(X,splrep(X,f),der=1)
    a=lsolve(ab,fprime[1:-1]*DX,0.0); Ab=avg(a,phi)
    return Ab, ub, Ab/(1+psc*ub), fbar, f
if __name__=='__main__':
    xe=pars.xe_full
    for z in [900.,1100.,1300.]:
        tau=pars.taus(z,xe); feq=pars.feq(z,xe); f0=pars.fbb(np.array([0.0]),np.array([z]),0)[0]
        Ab,C0,Aeff,fb,f=kernels0(z,tau,feq,f0)
        print(z,'A0 %.6e C0 %.3f Aeff*tau/(feq-f+) %.6f  (feq-fbar)*tau/(feq-f+) %.6f'%(Ab,C0,Aeff*tau/(feq-f0),(feq-fb)*tau/(feq-f0)))

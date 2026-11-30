"""Rank-two spectral remainder on scalar unit phases: measure the attainable gain."""
import argparse,numpy as np
from scipy.optimize import minimize
from phase_gaps import matrix
from nested24 import precise
from fixed24 import P
from types import SimpleNamespace
def sample(A):
    a,b=A.T
    u=(abs(a)**2+abs(b)**2)/2
    pair=a*b.conj();B=np.column_stack([pair.real,pair.imag,(abs(a)**2-abs(b)**2)/2])
    v=np.arange(1400);zz=1-2*(v+.5)/len(v);tt=v*2.399963229728653
    points=np.array([np.sqrt(1-zz**2)*np.cos(tt),np.sqrt(1-zz**2)*np.sin(tt),zz]).T
    def f(x):return np.sqrt(np.maximum(0,u+B@x)).sum()
    vs=np.sqrt(np.maximum(0,u[:,None]+B@points.T)).sum(0)
    ans=vs.max()
    for j in np.argsort(vs)[-5:]:
        sol=minimize(lambda x:-f(x),points[j],method='SLSQP',constraints={'type':'eq','fun':lambda v:v@v-1},options={'ftol':1e-10,'maxiter':120})
        ans=max(ans,f(sol.x/np.linalg.norm(sol.x)))
    return ans**2,u,B
def data(fam,scan,idx):
    if fam=='96':
        import level96 as f,replay96 as r
        m=f.Model(SimpleNamespace(output='correct96'));big,_,_=r.reconstruct(m,r.export(m,np.load(m.folder/scan)['x']));row=m.extract(0,np.array([idx]))[0]
    else:
        import fine48 as f
        m=f.Model(SimpleNamespace(output='fine48fast',q=2,depth=2));big=m.physical(m.doc(np.load(m.folder/scan)['x']));row=m.extract(np.array([idx]))[0]
    tab=(big/P,np.broadcast_to(0.,big.shape));dg=precise(tab,row,.001)[0];return matrix(tab,row),dg
def candidates(h,d):
    slack=np.diag(d)-h;out=[]
    for exponent in (0.,.25,.5,.75,1.,1.25,1.5):
        weight=np.maximum(d,d.max()/800)**exponent;inv=1/np.sqrt(weight)
        E,V=np.linalg.eigh(slack*inv[:,None]*inv)
        for ratio in (.995,.8,.5):
            c=E[2]*ratio;A=(np.sqrt(weight)[:,None]*V[:,:2])*np.sqrt(np.maximum(0,c-E[:2]))
            norm,u,B=sample(A);gain=(c*weight.sum()-norm)/2
            out.append((gain,exponent,ratio,c,weight,A))
    return sorted(out,key=lambda x:-x[0])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('family');p.add_argument('scan');p.add_argument('idx',type=int);o=p.parse_args()
    h,d=data(o.family,o.scan,o.idx);out=candidates(h,d);print('SDP',d.sum()/2,'predicted spectral improvements',[(round(k[0],5),k[1],k[2]) for k in out[:7]],flush=True)

"""Recursive exact sector certificates with several phase differences."""
import numpy as np,argparse,time,json
from fractions import Fraction
from math import ceil
from scipy.linalg import cholesky,cho_solve
from fixed24 import P,D
from range_gap import data
from sector_bound import cover,exact_diagonal
from VerifyTwentyFourPair6017 import tighten_diagonal
def solve(h,start):
    d=tighten_diagonal(h,start,sm=.004)
    z=cho_solve((cholesky(np.diag(d)-h,lower=True),True),np.eye(len(h)))
    r=1/np.sqrt(z.diagonal().real);return d,z*r[:,None]*r
def choose(h,d,z,used):
    i,j=np.triu_indices(len(d),1);weight=np.minimum(abs(d[i]),abs(d[j]));s=weight**.68*(1-abs(z[i,j]))**1.2
    for k in np.argsort(s)[::-1]:
        if (int(i[k]),int(j[k])) not in used:return int(i[k]),int(j[k])
def certify(real,imag,target,depth=4,maxnodes=350):
    h=(real+1j*imag)/P;dirs,c=cover(4);nodes=[0]
    def rec(R,I,d,z,credit,pairs):
        nodes[0]+=1;remaining=float(target+credit);current=d.sum()/2
        if current<remaining-.04:
            di=np.ceil(d*P).astype(np.int64);di+=(int(2*P*(target+credit))-int(di.sum()))//len(d)
            if exact_diagonal(R,I,di):return dict(diagonal=di.tolist())
        if len(pairs)>=depth or nodes[0]>maxnodes:return
        i,j=choose((R+1j*I)/P,d,z,pairs);rho=z[j,i];branches=[]
        order=sorted(range(4),key=lambda a:-(rho*complex(*dirs[a][:2])).real)
        for k in order:
            a,b,den=dirs[k];assert den==1
            gap=max(.1,current-remaining);base=max(.1,gap/max(.03,float(c)-(rho*complex(a,b)).real))
            opts=sorted(set([base*1.5,base*4,max(2.,min(abs(d[i]),abs(d[j]))*.12),max(5.,min(abs(d[i]),abs(d[j]))*.36)]))
            best=None
            for x in opts:
                mu=max(1,round(P*x));rr=R.copy();ii=I.copy();rr[i,j]+=mu*a;rr[j,i]+=mu*a;ii[i,j]+=mu*b;ii[j,i]-=mu*b
                nd,nz=solve((rr+1j*ii)/P,d);nc=credit+Fraction(mu,P)*c;score=nd.sum()/2-float(nc)
                if best is None or score<best[0]:best=(score,mu,rr,ii,nd,nz,nc)
                if score<float(target)-.12:break
            score,mu,rr,ii,nd,nz,nc=best
            if score>current-float(credit)+1e-3:
                mu=0;rr=R;ii=I;nd=d;nz=z;nc=credit
            child=rec(rr,ii,nd,nz,nc,pairs+[(i,j)])
            if child is None:return
            branches.append((k,{'mu':mu,'child':child}))
        return dict(pair=[i,j],children=[u for _,u in sorted(branches)])
    dg,z=solve(h,np.sum(abs(h),axis=1));ret=rec(real,imag,dg,z,Fraction(),[])
    return ret,nodes[0]
def replay(R,I,cap,node):
    if 'diagonal' in node:
        d=node['diagonal'];assert sum(d)<=2*P*cap and exact_diagonal(R,I,d);return
    dirs,c=cover(4);i,j=node['pair'];assert 0<=i<j<len(R) and len(node['children'])==4
    for (a,b,den),v in zip(dirs,node['children']):
        mu=v['mu'];assert isinstance(mu,int) and mu>=0
        r=R.copy();s=I.copy();r[i,j]+=mu*a;r[j,i]+=mu*a;s[i,j]+=mu*b;s[j,i]-=mu*b
        replay(r,s,cap+Fraction(mu,P)*c,v['child'])
if __name__=='__main__':
    op=argparse.ArgumentParser();op.add_argument('family');op.add_argument('scan');op.add_argument('idx',type=int);op.add_argument('target');op.add_argument('--depth',type=int,default=5);o=op.parse_args()
    h,d=data(o.family,o.scan,o.idx);R=np.rint(P*h.real).astype(np.int64);I=np.rint(P*h.imag).astype(np.int64);target=Fraction(o.target)
    t=time.time();cert,n=certify(R,I,target,o.depth);print('tree',bool(cert),'nodes',n,'seconds',round(time.time()-t,2),'upper SDP',d.sum()/2,'target',target,flush=True)
    if cert:
        replay(R,I,target,cert);(D/f'phase-tree-{o.family}-{o.idx}-{o.target}.json').write_text(json.dumps(dict(scan=o.scan,root=cert,target=str(target))))

"""Count complete signed-word families touched by individual coefficient orbits."""
from collections import Counter
import argparse
import numpy as np
from fixed24 import D,put
from dense_circle import cells
def orb(n,b,d,a,t):
    u,v=b-1-a,b-1-t
    return min((d,a,t),(d,t,a),(d,u,v),(d,v,u),(n-d,t,u),(n-d,u,t),(n-d,v,a),(n-d,a,v))
def choices(n,q,limit):
    b=n*q;tab=np.empty((n+1,b,b),np.int64);tab[0]=np.eye(b,dtype=np.int64)
    for k in range(1,n+1):
        prev=tab[k-1];p=np.pad(prev,((0,0),(q,q)));tab[k]=np.minimum(limit+1,sum(p[:,j:j+b] for j in range(2*q+1)))
    sums={};count={}
    for d in range(1,n):
        area=cells(b,q*d);valid=(area>0)&(tab[d]*tab[n-d,:,::-1].T<=limit)
        for a,t in zip(*np.nonzero(valid)):
            a=int(a);t=int(t);v=orb(n,b,d,a,t);ct=int(tab[d,a,t])*int(tab[n-d,t,b-1-a]);assert ct>0
            assert count.get(v,ct)==ct
            count[v]=ct;sums[v]=sums.get(v,0)+(n-d)*int(area[a,t])
    return [(key,count[key],sums[key]) for key in sorted(sums)]
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('n',type=int);p.add_argument('q',type=int);p.add_argument('--limit',type=int,default=300000);o=p.parse_args()
    e=choices(o.n,o.q,o.limit)
    for le in (100,1000,10000,50000,o.limit):
        s=[a for a in e if a[1]<=le];print(o.n,o.q,le,'orbits',len(s),'raw',sum(a[1] for a in s),'deepest physical label',max((min(a[0][1],a[0][2],o.n*o.q-1-a[0][1],o.n*o.q-1-a[0][2]) for a in s),default=0),flush=True)

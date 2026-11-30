"""Jointly optimize the interior interpolation between two fully certified 48-pair parents."""
import argparse,json,sys
from fractions import Fraction
import numpy as np
from fixed24 import D,P,action,put
import dualdepth96,extended96,level96,replay96,judge96
from fringe_fit import table_from
oldexport=replay96.export
oldreconstruct=replay96.reconstruct
class Model(dualdepth96.Model):
    def __init__(self,o):
        super().__init__(o);f=self.folder;dest=f/'parent-strong.json'
        if not dest.exists():put(dest,json.loads((D/'correct48d3'/'exhaustive'/'verified.json').read_text()))
        doc=json.loads(dest.read_text());w,B=table_from('correct48d3',doc)
        self.charge=Fraction(48*47,4*P);scale=(self.budget-self.charge)/B
        assert int(abs(w).max())*int(scale.numerator)<2**61
        wt=(w*scale.numerator+scale.denominator//2)//scale.denominator;self.diff=wt-self.parent
        self.budget+=self.charge;self.c=np.r_[self.c,float(action(self.diff))]
    def training_basis(self):
        fam=D/'dualdepth96';pp=sorted(fam.glob('scan-*.npz'),key=lambda p:float(np.load(p)['estimate']),reverse=True)
        pick=list(dict.fromkeys(pp[:11]+[fam/'scan-00056.npz',fam/'scan-00064.npz',fam/'scan-00016.npz']))
        sl=self.sl48;z=np.zeros(self.w48+1);wt=np.zeros_like(z)
        from dense_circle import cells
        for d in range(1,48):
            mass=(48-d)*cells(48,d);np.add.at(z,sl[d],self.diff[d]*mass);np.add.at(wt,sl[d],mass)
        cancel=np.array(z[1:]/(P*wt[1:]));V=[]
        for p in pick:
            x=np.load(p)['x'];V.append(np.r_[x,0.]);y=x.copy();y[:self.w48]-=cancel
            V.extend([np.r_[y,1.],np.r_[.5*(y+x),1.]])
        return np.stack(V)
    def tables(self,x):
        b,w,k=super().tables(x[:-1]);adj=x[-1]*self.diff/P;w+=adj;b[::2]+=adj.repeat(2,1).repeat(2,2);return b,w,k
    def cuts(self,t,r,im,re):
        ff,raw=super().cuts(t,r,im,re);i,j=self.ij[t]
        if t:z=(self.diff[j-i,r[:,i],r[:,j]]*im).sum(1)/P
        else:
            a=(j-i)%2==0;z=(self.diff[(j[a]-i[a])//2,r[:,i[a]]//2,r[:,j[a]]//2]*im[:,a]).sum(1)/(2*P)
        return np.c_[ff,z],raw
    def inherited_table(self,doc):
        a=doc['blend'];assert isinstance(a,int) and 0<=a<=65536
        return self.parent+(self.diff*a+32768)//65536
def export(m,x):
    doc=oldexport(m,x[:-1]);doc['blend']=int(np.rint(65536*np.clip(x[-1],0,1)));return doc
def exact(m,doc):
    b,w,k=oldreconstruct(m,doc);dw=m.inherited_table(doc)-m.parent;b[::2]+=dw.repeat(2,1).repeat(2,2);w+=dw
    assert max(abs(b).max(),abs(w).max())<2**25
    return b,w,k
if __name__=='__main__':
    if '--audit' in sys.argv or '--verify' in sys.argv:
        if '--audit' in sys.argv:sys.argv.remove('--audit')
        level96.Model=Model;replay96.export=export;replay96.reconstruct=exact;judge96.main()
    else:
        p=argparse.ArgumentParser();p.add_argument('--output',default='blenddepth96');o=p.parse_args();extended96.train(Model(o))

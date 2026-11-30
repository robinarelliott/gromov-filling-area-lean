from strong48 import *
from types import SimpleNamespace
PACK=Path('/private/tmp/gromov-20261130-48-layers')
class Packed4:
    def __init__(self):
        self.files={};self.start_by_key={};self.starts=[0];self.arr=[]
        for i in range(48):
            p=PACK/f'root4-first{i:02}.u64'
            if p.stat().st_size:
                r=np.memmap(p,mode='r',dtype=np.uint64)
                self.files[i]=r;self.start_by_key[i]=self.starts[-1];self.arr.append(r)
                self.starts.append(self.starts[-1]+len(r))
        self.starts=np.asarray(self.starts,np.int64)
        lib=ctypes.CDLL(str(D/'decode48.dylib'));self.decode_fn=lib.decode48
        self.decode_fn.argtypes=[ctypes.c_void_p,ctypes.c_int,ctypes.c_void_p]
    def __len__(self):return int(self.starts[-1])
    def decode(self,codes):
        codes=np.ascontiguousarray(codes,dtype=np.uint64).reshape(-1);rs=np.empty((len(codes),48),np.uint8)
        self.decode_fn(codes.ctypes.data,len(codes),rs.ctypes.data);return rs
    def __getitem__(self,key):
        if isinstance(key,slice):ids=np.arange(*key.indices(len(self)),dtype=np.int64)
        else:ids=np.atleast_1d(key).astype(np.int64)
        shard=np.searchsorted(self.starts[1:],ids,side='right')
        codes=np.empty(len(ids),np.uint64)
        for j in np.unique(shard):
            sel=shard==j;codes[sel]=self.arr[j][ids[sel]-self.starts[j]]
        res=self.decode(codes)
        return res[0] if np.isscalar(key) else res
    def lookup(self,row):
        d=1-np.diff(np.r_[row.astype(np.int16),43]);key=int(np.flatnonzero(d)[0])
        arr=self.files[key];lo,hi=0,len(arr);value=row.tobytes()
        while lo<hi:
            mid=(lo+hi)//2;s=self.decode(arr[mid:mid+1])[0].tobytes()
            if s<value:lo=mid+1
            else:hi=mid
        assert lo<len(arr) and self.decode(arr[lo:lo+1])[0].tobytes()==value
        return self.start_by_key[key]+lo
def possible(rs):
    # A 24-word on the unit grid can occur above fine-bin 4 iff a clipped
    # two-choice lift can return to the complement of its first fine label.
    lower=np.maximum(rs,5);upper=np.minimum(rs+1,42)
    good=np.zeros(len(rs),bool)
    for b in (0,1):
        start=rs[:,0]+b;lo=start.copy();hi=lo.copy();ok=(start>=5)&(start<=42)
        for j in range(1,24):
            lo=np.maximum(lower[:,j],lo-2);hi=np.minimum(upper[:,j],hi+2);ok&=lo<=hi
        good|=ok&(lo-2<=47-start)&(hi+2>=47-start)
    return good
class Deep(Strong):
    def __init__(self,opt):
        assert opt.depth==4
        dir=D/opt.output;dir.mkdir(exist_ok=True)
        parent=dir/'parent24.json'
        if not parent.exists():put(parent,json.loads((D/'strong48d3'/'parent24.json').read_text()))
        super().__init__(SimpleNamespace(output=opt.output,depth=3))
        self.deep_search=True;self.opt=opt
        self.old3slot=self.outer.slot
        self.outer.opt=opt;self.outer.slot,self.outer.coeff=design(48,4)
        self.outer.pool.append(Packed4());self.outer.starts=np.cumsum([0]+list(map(len,self.outer.pool)))
        self.gain=np.r_[self.inner.gain,self.outer.coeff/2]
        self.deep=self.deep[possible(self.deep.astype(np.int16))]
    def initial(self):
        path=self.folder/'warm.npz'
        if path.exists():return np.load(path)['x']
        other=D/'strong48d3'
        lines=(D/'stress48d3.log').read_text().splitlines()
        checked=[(float(l.split()[3]),other/l.split()[0]) for l in lines if 'stress estimate' in l and (other/l.split()[0]).exists()]
        select=max(checked)[1] if checked else max(other.glob('scan-*.npz'),key=lambda p:float(np.load(p)['estimate']))
        z=np.load(select);v=z['x']
        assert len(v)==self.oldn+self.old3slot.max()
        oldtab=np.r_[0,v[self.oldn:]][self.old3slot];new=np.zeros(len(self.outer.coeff)+1)
        new[self.outer.slot.ravel()]=oldtab.ravel()
        x=np.r_[v[:self.oldn],new[1:]]
        np.savez_compressed(path,x=x,source=select.name);return x
if __name__=='__main__':
    op=argparse.ArgumentParser();op.add_argument('--output',default='strong48d4');op.add_argument('--depth',type=int,default=4)
    o=op.parse_args();m=Deep(o);m.run()

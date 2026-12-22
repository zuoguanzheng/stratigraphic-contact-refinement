"""Optional P221 terminal guard. No reference labels, training or file access.

The constraints below are copied verbatim from the sealed P221 joint.py.
They apply to unique, ordered, forward contacts on a native measured-depth
axis and preserve original complete intervals under the H identity rule.
The guard does not infer missing layers or guarantee F1 improvement.
"""
import numpy as np


def require(x,message):
    if not x:raise ValueError(message)

def limits(md,sig,o):
    # Cut row k is the boundary between k-1 and k. A known run [a,b]
    # contains eligible cut rows [a+1,b]. Gaps split native runs.
    raw=np.asarray(md);z=raw.astype('f8')
    require(len(o)+1==len(sig) and np.isfinite(z).all() and (np.diff(z)>0).all() and
            (np.diff(o)>0).all() and (o>0).all() and (o<len(z)).all(),'axes')
    breaks=np.r_[0,1+np.flatnonzero(np.diff(raw)>.5+1e-9),len(z)]
    run=np.searchsorted(breaks,o,side='right')-1
    low=breaks[run]+1;high=breaks[run+1]-1
    gap=o<low
    low[gap]=o[gap];high[gap]=o[gap]
    pairs=list(zip(map(int,sig[:-1]),map(int,sig[1:])))
    prev=np.full(len(o),-1);nxt=np.full(len(o),len(o));last={}
    for k,p in enumerate(pairs):
        if gap[k]:continue
        key=run[k],p
        if key in last:prev[k]=last[key];nxt[last[key]]=k
        last[key]=k
    for k,((a,b),(d,c)) in enumerate(zip(pairs,pairs[1:])):
        u,v=o[k:k+2]
        if b!=a+1 or c!=b+1 or gap[k] or gap[k+1] or run[k]!=run[k+1] or z[v]-z[u]>3.000001:continue
        left=max(prev[k],prev[k+1]);right=min(nxt[k],nxt[k+1])
        first=breaks[run[k]]+1 if left<0 else o[left]+1
        final=breaks[run[k]+1]-1 if right==len(o) else o[right]-1
        def around(pos,t):
            # Recheck inclusive comparisons explicitly, including nonuniform axes.
            ix=np.arange(max(first,z.searchsorted(z[pos]-t-1e-6)),
                         min(final+1,z.searchsorted(z[pos]+t+1e-6,'right')))
            return ix[abs(z[ix]-z[pos])<=t]
        for t in (.25,.5):
            I=around(u,t);J=around(v,t)
            feasible=(I[:,None]<J)&(z[J]-z[I,None]<2.)
            if not feasible.any():continue
            ii=I[feasible.any(axis=1)];jj=J[feasible.any(axis=0)]
            # All runs in which this pair was unique start after left and
            # end before right. Order prevents any further repeat entering first.
            if left>=0:high[left]=min(high[left],o[left])
            if right<len(o):low[right]=max(low[right],o[right])
            for ix,possible in ((k,ii),(k+1,jj)):
                low[ix]=max(low[ix],min(u,ii[-1]),around(possible[-1],t)[0])
                high[ix]=min(high[ix],max(v,jj[0]),around(possible[0],t)[-1])
    require(np.all((low<=o)&(o<=high)),'ASRF feasibility')
    return low,high


def _signature(path):
    x = np.asarray(path)
    require(x.ndim == 1 and x.size > 0 and x.dtype.kind in "iu"
            and x.min() >= 0 and x.max() < 16, "expected a native path of 16-class integer labels")
    cuts = np.flatnonzero(x[1:] != x[:-1]) + 1
    return x[np.r_[0, cuts]], cuts


def protect_thin_intervals(depths, original, proposal):
    """Return (protected path, restored cut indices) with the input paths unchanged.

    Cuts are indexed in the original predicted order. Each proposed cut is
    kept or returned to its original row. An order collision after that
    operation forces the remaining moved neighbor to return as well.
    """
    md, base, proposed = map(np.asarray, (depths, original, proposal))
    require(md.shape == base.shape == proposed.shape and md.ndim == 1
            and md.dtype.kind in "fiu", "unaligned native inputs")
    labels, origins = _signature(base)
    other, moves = _signature(proposed)
    require(np.array_equal(labels, other), "incompatible label sequence")
    lo, hi = limits(md, labels, origins)
    cuts = np.where((moves >= lo) & (moves <= hi), moves, origins)
    while True:
        conflict = np.flatnonzero(np.diff(cuts) <= 0)
        if not len(conflict):
            break
        left, right = conflict, conflict + 1
        require(np.all((cuts[left] == origins[left]) | (cuts[right] == origins[right])),
                "unexpected proposal collision")
        cuts[left] = origins[left]
        cuts[right] = origins[right]
    path = np.repeat(labels, np.diff(np.r_[0, cuts, len(base)]))
    return path, np.flatnonzero(cuts != moves)

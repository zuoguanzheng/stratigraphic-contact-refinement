"""P203 prospective neutral allocation and four common-site readouts."""
from collections import defaultdict
import hashlib
import json
import math
import numpy as np

ARMS = ("MAP", "WIN", "BOX", "HIT")
SEEDS = (31, 32, 33)
PROTOCOL = "CAGEO-P203-PLAN-v1"

def check(test, msg):
    if not test:
        raise ValueError(msg)

def canonical(x):
    return json.dumps(x, sort_keys=True, ensure_ascii=False, separators=(",",":"),
                      allow_nan=False).encode("utf8")

def key(code, geo, seed, group):
    return canonical([PROTOCOL, code, seed, int(group["origin"]), geo,
                      [int(k) for k in group["pair"]]])

def allocate(cases):
    """One third, rounded half up within geography × seed × directed class pair."""
    buckets = defaultdict(list)
    seen, ids = set(), set()
    for c in cases:
        code, geo, seed = c["id"], c["stratum"], c["seed"]
        check(seed in SEEDS and (code,seed) not in ids, "duplicate or unknown well/seed")
        ids.add((code,seed))
        for g in c["groups"]:
            k = key(code, geo, seed, g)
            check(k not in seen, "duplicate original contact")
            seen.add(k)
            if len(g["actions"]) > 1:
                buckets[geo,seed,tuple(g["pair"])].append(k)
    selected = set()
    ledger = []
    for (geo,seed,pair),members in sorted(buckets.items()):
        order = sorted(members, key=lambda b:(hashlib.sha256(b).digest(), b))
        n = len(order)
        quota = (2*n+3)//6
        selected.update(order[:quota])
        ledger.append(dict(stratum=geo,seed=seed,pair=list(map(int,pair)),eligible=n,
                           quota=quota,ranked_origins=[json.loads(k) for k in order]))
    return selected, ledger

def readout(md, g):
    """Return all four optimal non-origin rows and the score vectors."""
    md = np.asarray(md, dtype=np.float64)
    o = int(g["origin"])
    support, actions = (np.asarray(g[k]) for k in ("support","actions"))
    for x in (support,actions):
        check(x.ndim==1 and x.dtype.kind in 'iu' and len(x)>0 and x[0]>=1 and
              x[-1]<len(md) and (x[1:]>x[:-1]).all() and o in x, "invalid native menu")
    check(np.isin(actions,support).all(), "action outside support")
    p, box, hit = (np.asarray(g[k],dtype=np.float64) for k in ("posterior","box","hit"))
    for v in (p,box,hit):
        check(v.shape==support.shape and ((v>=0)&(v<=1)).all(),"invalid response")
    check(0<=g["null"]<=1 and abs(math.fsum(p)+g["null"]-1)<2e-6, "posterior mass")
    mass=math.fsum(box)
    check(mass>0, "zero boundary response")
    rows = actions[actions!=o]
    check(len(rows)>0,"no eligible move")
    scores = {a:[] for a in ARMS}
    for row in rows:
        ix = int(np.searchsorted(support,row))
        ok = np.abs(md[support]-md[row])<=.5
        scores["MAP"].append(float(p[ix]))
        scores["WIN"].append(math.fsum(p[ok]))
        scores["BOX"].append(math.fsum(box[ok])/mass)
        scores["HIT"].append(float(hit[ix]))
    winners={}
    for arm,v in scores.items():
        best=min(range(len(rows)),key=lambda i:(-v[i],abs(int(rows[i])-o),int(rows[i])))
        winners[arm]=int(rows[best])
    return winners,dict(rows=rows.tolist(),scores=scores)

def cuts(path):
    return np.flatnonzero(path[1:]!=path[:-1])+1

def rebuild(path,replacements):
    """Keep gap transitions unchanged and preserve the original segment sequence."""
    path=np.asarray(path)
    check(path.ndim==1 and path.dtype.kind in 'iu' and len(path)>0 and path.max()<16 and path.min()>=0,"bad base")
    orig=cuts(path)
    check(set(replacements).issubset(orig.tolist()),"unknown original boundary")
    loc=np.asarray([replacements.get(int(i),int(i)) for i in orig],dtype=int)
    sizes=np.diff(np.r_[0,loc,len(path)])
    check((sizes>0).all(),"reversed or coincident cuts")
    result=np.repeat(path[np.r_[0,orig]],sizes)
    check(np.array_equal(cuts(result),loc),"cut identity drift")
    return result

def decide(case,selected):
    code,geo,seed = case["id"],case["stratum"],case["seed"]
    md,original = case["md"],case["base"]
    expected = [int(i) for i in cuts(original) if md[i]-md[i-1]<=.5+1e-9]
    check([g["origin"] for g in case["groups"]]==expected, "missing original contacts")
    replacements={a:{} for a in ARMS}
    audit=[]
    for g in case["groups"]:
        o=int(g["origin"])
        check(tuple(g["pair"])==(original[o-1],original[o]),"directed pair")
        chosen=key(code,geo,seed,g) in selected
        entry=dict(origin=o,pair=list(map(int,g["pair"])),actions=g["actions"].tolist(),
                   support=g["support"].tolist(),selected=chosen)
        if chosen:
            winners,details=readout(md,g)
            entry.update(targets=winners,posterior=g["posterior"].tolist(),null=g["null"],
                         box=g["box"].tolist(),hit=g["hit"].tolist(),**details)
            for arm,x in winners.items():
                check(x!=o and x in g["actions"],"non-origin required")
                replacements[arm][o]=x
        audit.append(entry)
    paths={"ASRF":original}
    for arm in ARMS:
        paths[arm]=rebuild(original,replacements[arm])
    return paths,audit

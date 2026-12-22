"""Original ranking with caller-supplied quotas. For invented fixture sites only."""
from collections import defaultdict
import hashlib


def group_key(s):
    return (s["seed"],s["fold"],*s["pair"])


def neutral_plans(sites,quota):
    bank=defaultdict(list)
    for i,s in enumerate(sites):
        if len(s["rows"])>=2:
            digest=hashlib.sha256(f'{s["well"]}|{s["seed"]}|{s["origin"]}|common-readout-v1'.encode()).digest()
            bank[group_key(s)].append((digest,i))
    assert all(len(bank[k])>=n for k,n in quota.items())
    return {i for k,n in quota.items() for _,i in sorted(bank[k])[:n]}

"""Only GPU planning, route permutation and an independent CPU decision oracle."""
import argparse
import csv
import hashlib
import json
import random
import statistics
from pathlib import Path

import torch
from vmini.dispatch import Prices, plan


def oracle(ids, kind, costs, cpu, capacity):
    # Independently enumerate prefixes and legal destinations with integer costs.
    c = costs
    tile = 16 if len(ids) < 512 else 32 if len(ids) < 2048 else 48
    count = [0]*128
    for row in ids:
        for e in row:
            count[e] += 1
    active = [e for e in range(128) if count[e]]
    cold = sorted((e for e in active if kind[e] == 1), key=lambda i:(count[i], i))
    staging = set(cold[-capacity:]) if capacity else set()
    blocks = [(n+tile-1)//tile for n in count]

    def compute(es):
        return sum(c.expert + c.route * count[i] + c.tile * blocks[i] for i in es)

    hot = compute(i for i in active if kind[i] == 0)
    best = None
    for k in range(len(cold)+1):
        assigned = set(cold[:k])
        jobs = sum(count[i] for i in assigned)
        if jobs and (len(ids)>32 or jobs >= len(cpu) or cpu[jobs]<0):
            continue
        cpu_time = cpu[jobs]+k*c.cpu_per_expert if jobs else 0
        gpu = [i for i in active if i not in assigned]
        gpu_time = compute(gpu)
        if gpu_time:gpu_time += c.launch
        paths = [-1]*128
        for e in assigned:paths[e]=1
        plain = 0
        dma = []
        for e in gpu:
            if kind[e]==0:
                paths[e]=0
                continue
            if kind[e]==1:
                paths[e], penalty=2, blocks[e]*c.read_per_tile
            elif blocks[e]==1:
                paths[e], penalty=3,c.read_per_tile+c.fused_extra
            else:
                paths[e], penalty=4,c.fill
            plain += penalty
            if blocks[e]>1 and (kind[e]==2 or e in staging) and penalty>c.dma_per_expert:
                dma.append((e,penalty))
        transfer = len(dma)*c.dma_per_expert
        extra = plain - sum(x[1] for x in dma) + c.dma_launch + max(0,transfer-hot)
        use = bool(transfer and extra<plain)
        if use:
            for e,_ in dma:paths[e]=5
        quote = max(cpu_time,gpu_time + (extra if use else plain)) + (c.join if jobs else 0)
        if best is None or quote<best[0]:
            best = quote,paths+[k,int(use),min(quote,2**31-1)]
    return best[1]


def sample(rng, m):
    return [rng.sample(range(128),8) for _ in range(m)]


def real_cases(root):
    import numpy as np
    for item in json.loads((root/'manifest.json').read_text())['samples']:
        path=root/item['file']
        assert hashlib.sha256(path.read_bytes()).hexdigest()==item['sha256']
        with np.load(path,allow_pickle=False) as data:
            ids=data['ids'].reshape(-1,8).tolist()
            owners=set(int(x) for x in data['owners'].flatten() if x>=0)
            active=set(sum(ids,[]))
            # Only current owners and IDs, no use of owners_after. Reserve at
            # most the available inactive slots. The claim order is a fixture.
            room=int(item['slots'])-len(active&owners)
            refill=set(sorted(active-owners)[:room])
            kind=[0 if e in owners else 2 if e in refill else 1 for e in range(128)]
            yield path.stem,ids,kind


def measure(op):
    for _ in range(3):op()
    events=[]
    for _ in range(9):
        a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(12):op()
        b.record()
        events.append((a,b))
    torch.cuda.synchronize()
    return statistics.median(a.elapsed_time(b)*1000/12 for a,b in events)


@torch.inference_mode()
def run(args):
    torch.ops.load_library(str(Path(__file__).parent.resolve()/'vmini/ops.so'))
    rng=random.Random(46)
    torch.manual_seed(460)
    device='cuda'
    tensor=lambda rows:torch.tensor(rows,dtype=torch.int32,device=device)
    # Deliberately varied fixtures test decision flips. Not serving defaults.
    default=Prices(25000,3600,250,550,92000,5300,110000,11000,101000,0,12000)
    normal=[0]+[33500+16000*i for i in range(1,129)]
    tests=[]
    for m in (1,4,8,12,16,32,33,64,128,511,512,2047,2048):
        ids=sample(rng,m)
        for mode in (0,1,2,3):
            kind=[mode if mode<3 else rng.randrange(3) for _ in range(128)]
            tests.append((f'fixture{mode}-{m}',ids,kind,default,normal,mode))
    # Simultaneous CPU, direct host reads, persistent and temporary DMA.
    ids=[list(range(7))+[7+i] for i in range(32)]
    kind=[0,0,0,0,0,1,2]+[1]*32+[0]*89
    for cap in [0,1]:
        for total in [0,1,4,128]:
            tests.append((f'limit{total}-scratch{cap}',ids,kind,default,normal[:total+1],cap))
    expensive=default._replace(dma_per_expert=2*default.fill)
    tests.append(('limit-explicit',ids,kind,expensive,[0],0))
    tests.append(('limit-unavailable',ids,[1]*128,default,[0],0))
    for j in range(120):
        ids=sample(rng,rng.randrange(1,49))
        kind=[rng.randrange(3) for _ in range(128)]
        prices=Prices(*(rng.randrange(0,2*u+1) for u in default))
        tests.append((f'random{j}',ids,kind,prices,[0]+[rng.choice([-1,12000*i]) for i in range(1,50)],rng.randrange(0,17)))
    if args.capture:
        tests.extend((name,ids,kind,default,normal,2) for name,ids,kind in real_cases(args.capture))
    records=[]; restored=0; paths=set()
    for name,ids,kind,c,curve,cap in tests:
        expected=oracle(ids,kind,c,curve,cap)
        a,b,cost,cpu=tensor(ids),tensor(kind),c.tensor(device),tensor(curve)
        def op():return plan(a,b,cost,cpu,cap)
        got=op().tolist()
        assert got==expected,(name,got,expected)
        p=got[:128]
        assert sum(k==1 and path==5 for k,path in zip(kind,p))<=cap
        paths.update(p)
        if name.startswith('limit4-scratch1'):
            assert set([0,1,2,5]).issubset(p)
        if len(ids)>32:assert 1 not in p
        timed=name.startswith(('fixture','s','limit'))
        us=measure(op) if timed else None
        # A planner changes indices only. Emulate separate queues with random
        # 16-bit route payloads; no branch code or CPU arithmetic is invoked.
        if timed and len(ids)<=288:
            values=torch.randint(-32768,32768,(a.numel(),2048),dtype=torch.int16,device=device)
            route=op()[:128][a.flatten().long()]
            assert route.min()>=0
            pos=route.argsort(stable=True)
            y=torch.empty_like(values)
            y.index_copy_(0,pos,values.index_select(0,pos))
            assert torch.equal(y,values)
            restored+=values.numel()
        records.append(dict(case=name,m=len(ids),active=128-p.count(-1),hot=p.count(0),cpu=p.count(1),
                            read=p.count(2),fused=p.count(3),fill=p.count(4),dma=p.count(5),
                            scratch=cap,quote_ns=got[130],elapsed_us=us))
    assert paths==set(range(-1,6)),paths
    with open(args.out,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    timed=[x['elapsed_us'] for x in records if x['elapsed_us'] is not None]
    print('PASS plans',len(records),'timed',len(timed),'median_us',statistics.median(timed),
          'bit_exact_permuted_words',restored, 'device',torch.cuda.get_device_properties(0))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--capture',type=Path)
    parser.add_argument('--out',default='plans.csv')
    run(parser.parse_args())

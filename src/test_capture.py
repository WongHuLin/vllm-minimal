"""Replay saved per-layer MATH64 MoE tensors. No generation or scheduler."""
import argparse
import hashlib
import json
import os
from collections import Counter
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np
import torch

from test_cpu import CPUExperts, layer_weights, p90


@torch.inference_mode()
def main(args):
    torch.ops.load_library(str(args.lib.resolve()))
    manifest=json.loads((args.capture/'manifest.json').read_text())
    assert manifest['complete']
    cases=[s for s in manifest['samples'] if s['m']<=32 and s['miss_routes']>0]
    assert cases
    if args.reference:
        refs={}
    else:
        refs=torch.load(args.output/'captured.pt',map_location='cpu',weights_only=True)
    records=[]
    for index in sorted(set(s['layer'] for s in cases)):
        direct,layer,packed=layer_weights(Path(os.environ['MODEL']),index,not args.reference)
        allow=torch.ones(128,dtype=torch.int32,device='cuda')
        for item in cases:
            if item['layer']!=index:continue
            file=args.capture/item['file']
            assert hashlib.sha256(file.read_bytes()).hexdigest()==item['sha256']
            with np.load(file) as raw:
                x,gate,owners,target=[torch.from_numpy(raw[k]).cuda() for k in ('x','logits','owners','y')]
                counts=Counter(int(i) for i in raw['ids'].ravel() if i not in raw['owners'])
            jobs=sum(counts.values())
            assert 0<jobs<=128 and jobs==item['miss_routes']
            def gpu(bank):
                return torch.ops.vmini.moe(x,gate,*layer.w13,*layer.w2,*bank)
            if args.reference:
                refs[file.name]=gpu(direct).cpu()
                continue
            def diff(a,b):
                return int((a.view(torch.int16)!=b.view(torch.int16)).sum())
            gold=refs[file.name].cuda()
            native=gpu(direct)
            assert not diff(native,gold)
            # The capture stores slot -> logical expert, not a physical arena.
            # Materialize its exact ownership with three private units per slot.
            slots=len(owners)
            units=torch.arange(slots*3,device='cuda',dtype=torch.int32).view(-1,3)
            bank_state=direct[1].clone()
            bank_state[0,:slots]=owners
            bank_state[0,slots:]=-2
            init=direct[2].index_select(0,direct[0][owners.long().clamp_min(0)].flatten().long())
            bank=(units,bank_state.clone(),torch.empty_like(init),False)
            def restore():
                bank[1].copy_(bank_state)
                bank[2].copy_(init)
                torch.cuda.synchronize()

            modes=[0,12,128]
            times={k:[] for k in modes}
            cpu={k:[] for k in modes}
            actual={}
            with CPUExperts(args.first_cpu,args.smt_offset) as team:
                y,entries,_=team.forward(x,gate,layer,direct,packed,allow,0)
                assert not diff(y,gold)
                for j in range(args.rounds+3):
                    rotate=j%3
                    for limit in modes[rotate:]+modes[:rotate]:
                        restore()
                        start=perf_counter_ns()
                        if limit:
                            y,routes,stats=team.forward(x,gate,layer,bank,packed,allow,limit)
                        else:
                            y=gpu(bank)
                        torch.cuda.synchronize()
                        dt=(perf_counter_ns()-start)/1000
                        assert not diff(y,gold),(file.name,limit,diff(y,gold))
                        if limit:
                            assert not diff(routes,entries),(file.name,limit,'weighted',diff(routes,entries))
                            expected=0
                            for e,n in sorted(counts.items()):
                                if expected+n<=limit:expected+=n
                            assert int(stats[0])==expected,(file.name,limit,int(stats[0]),expected)
                            actual[limit]=int(stats[0])
                        if j>=3:
                            times[limit].append(dt)
                            if limit:cpu[limit].append(stats[1].item())
            report=dict(file=file.name,layer=index,rows=len(x),slots=slots,missing_experts=len(counts),
                        miss_routes=jobs,vs_capture=diff(target,gold),vs_reference=0,vs_weighted=0)
            for limit in modes:
                report[f'limit_{limit}']=dict(cpu_actual=actual.get(limit,0),total_p50_us=median(times[limit]),
                          total_p90_us=p90(times[limit]),cpu_p50_us=median(cpu[limit]) if limit else None)
            records.append(report)
            print(file.name,jobs,actual,*(round(median(times[k]),1) for k in modes),'vs_capture',diff(target,gold),flush=True)
            (args.output/'capture.json').write_text(json.dumps(records,indent=2))
        del direct,layer,packed
    if args.reference:torch.save(refs,args.output/'captured.pt')
    print('PASS',len(cases))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--lib',type=Path,default=Path('vmini/ops.so'))
    p.add_argument('--reference',action='store_true')
    p.add_argument('--capture',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--rounds',type=int,default=12)
    p.add_argument('--first-cpu',type=int,default=48)
    p.add_argument('--smt-offset',type=int,default=96)
    main(p.parse_args())

"""Layer-only SM86 correctness and timing; never starts the scheduler or model."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from types import SimpleNamespace

from safetensors import safe_open
import torch
from vmini.weights import pack, check_config
from vmini.cpu_experts import CPUExperts, pack_experts

CASES = [(1,1,False), (4,1,False), (16,8,False)]
CASES += [(32,k,False) for k in [0,1,2,4,8,12,16,24,32]]
CASES += [(32,k,True) for k in [2,4,8,12,32]]
CASES += [(16,128,True), (32,128,False)]


def data(rows, jobs, repeat):
    x = torch.randn((rows,2048), device='cuda', dtype=torch.float16)
    ids = torch.arange(rows*8).view(rows,8).mul(17).remainder(96)
    for i in range(jobs):
        ids[i%rows,i//rows] = 96 + (i//rows if repeat else (i%rows+i//rows)%32)
    assert all(len(set(line)) == 8 for line in ids.tolist())
    gate = torch.full((rows,128), -8., dtype=torch.half)
    gate.scatter_(1, ids, torch.arange(8,dtype=torch.half).expand(rows,-1)*.25+1.)
    return x,gate.cuda()


def layer_weights(path, index, hybrid):
    check_config(json.loads((path/'config.json').read_text()))
    # Exactly one layer, no sequence or KV allocator.
    arena = torch.empty((384,196608),device='cuda',dtype=torch.int32)
    units = torch.arange(256,device='cuda',dtype=torch.int32).view(-1,2)
    ids = torch.arange(128,device='cuda',dtype=torch.int32)
    direct = (torch.cat([units,ids[:,None]+256],dim=1),
              torch.stack([ids,torch.zeros_like(ids)]),arena,True)
    with safe_open(path/'model.safetensors', framework='pt',device='cpu') as f:
        def bank(*parts):
            rows = [pack(f.get_tensor, *(f'model.layers.{index}.mlp.experts.{i}.{p}_proj' for p in parts))
                    for i in range(128)]
            w,s=(torch.stack(a) for a in zip(*rows))
            start=256 if parts==('down',) else 0
            packed=w.view(-1,196608)
            arena[start:start+len(packed)].copy_(packed)
            return w.cpu().pin_memory(),s
        layer=SimpleNamespace(w13=bank('gate','up'),w2=bank('down'))
        cpu=pack_experts(f.get_tensor,index) if hybrid else None
    return direct,layer,cpu


def p90(values):
    return sorted(values)[(9*len(values)-1)//10]


@torch.inference_mode()
def test(args):
    torch.manual_seed(260212)
    torch.ops.load_library(str(args.lib.resolve()))
    direct,layer,packed = layer_weights(Path(os.environ['MODEL']),args.layer,not args.reference)
    def run(x,gate,bank):
        return torch.ops.vmini.moe(x, gate, *layer.w13, *layer.w2, *bank)
    if args.reference:
        refs=[run(x,gate,direct).cpu() for x,gate in [data(*c) for c in CASES]]
        torch.save(refs,args.output/'reference.pt')
        print('Full-resident GPU:',len(refs),sum(x.numel() for x in refs))
        return
    refs=torch.load(args.output/'reference.pt',map_location='cpu',weights_only=True)
    allow=torch.ones(128,dtype=torch.int32,device='cuda')
    # Separate address space so an intentional GPU fallback may refill a slot.
    units=direct[0][:96].clone()
    arena=direct[2].clone()
    def partial():
        return units,direct[1].clone(),arena,False
    result=[]
    rotation=[]
    with CPUExperts(args.first_cpu,args.smt_offset) as worker:
        for case,reference in zip(CASES,refs,strict=True):
            rows,jobs,repeat=case
            x,gate=data(*case)
            gate_untouched=gate.clone()
            bank=partial()
            def op(profile=False):
                return worker.forward(x,gate,layer,bank,packed,allow,jobs,profile=profile)
            ref,entries,stats=worker.forward(x,gate,layer,direct,packed,allow,0)
            assert torch.equal(ref.cpu().view(torch.int16),reference.view(torch.int16))
            y,actual,stats=op()
            assert int(stats[0])==jobs,(case,stats)
            route_delta=int((actual.view(torch.int16)!=entries.view(torch.int16)).sum())
            out_delta=int((y.view(torch.int16)!=ref.view(torch.int16)).sum())
            assert route_delta==out_delta==0,(case,route_delta,out_delta)
            assert torch.equal(bank[1][0,:96],torch.arange(96,device='cuda',dtype=torch.int32))
            assert torch.equal(gate,gate_untouched)
            t=[]; samples=[]
            for _ in range(6):op()
            torch.cuda.synchronize()
            for _ in range(args.rounds):
                start=perf_counter_ns()
                _,_,stats=op()
                torch.cuda.synchronize()
                t.append((perf_counter_ns()-start)/1000)
                assert stats[0]==jobs
                samples.append(stats[1].item())
            profile=[op(True)[2].tolist() for _ in range(args.rounds)]
            record=dict(rows=rows,jobs=jobs,repeated=repeat,cpu_actual=int(stats[0]),
                        entry_elements=actual.numel(),output_elements=y.numel(),
                        route_delta=route_delta,out_delta=out_delta,
                        total_p50_us=median(t),total_p90_us=p90(t),
                        compute_p50_us=median(samples),compute_p90_us=p90(samples),
                        select_gather_p50_us=median(row[2] for row in profile),
                        return_scatter_p50_us=median(row[3] for row in profile))
            print(case,round(record['compute_p50_us'],2),round(record['total_p50_us'],2),'us',flush=True)
            if rows==32 and not repeat:
                base=partial()
                # Reset owners outside the timed operator. Only GPU-only
                # mode writes into the idle slots; restore their payloads.
                gpu=[]
                for j in range(args.rounds+6):
                    arena.copy_(direct[2])
                    base[1].copy_(direct[1])
                    torch.cuda.synchronize()
                    start=perf_counter_ns()
                    z=run(x,gate,base)
                    torch.cuda.synchronize()
                    if j>=6:gpu.append((perf_counter_ns()-start)/1000)
                assert torch.equal(z.view(torch.int16),ref.view(torch.int16))
                record['gpu_refill_p50_us']=median(gpu)
                record['gpu_refill_p90_us']=p90(gpu)
                arena.copy_(direct[2])
            result.append(record)
        # Cycle over disjoint CPU copies of the 12 cold experts. One
        # active ID alone spans 153 MiB over 64 calls. This controls reuse
        # of the warm test's single weight set without loading more layers.
        if args.cold:
            copies=64
            other=packed.new_empty((copies,*packed.shape))
            other[:,96:108].copy_(packed[None,96:108])
            for case,reference in zip(CASES,refs,strict=True):
                rows,jobs,repeat=case
                if rows != 32 or jobs not in (1,2,4,8,12):continue
                x,gate=data(*case)
                bank=partial()
                samples=[]
                wall=[]
                golden=run(x,gate,direct)
                for j in range(copies+args.rounds):
                    start=perf_counter_ns()
                    y,_,stats=worker.forward(x,gate,layer,bank,other[j%copies],allow,jobs)
                    torch.cuda.synchronize()
                    dt=(perf_counter_ns()-start)/1000
                    assert int(stats[0])==jobs and torch.equal(y.view(torch.int16),golden.view(torch.int16))
                    if j>=copies:
                        wall.append(dt)
                        samples.append(stats[1].item())
                rotation.append(dict(rows=rows,jobs=jobs,repeated=repeat,cpu_actual=int(stats[0]),
                                     compute_p50_us=median(samples),compute_p90_us=p90(samples),
                                     total_p50_us=median(wall),total_p90_us=p90(wall)))
                print('rotation',case,round(median(samples),2),round(median(wall),2),flush=True)
            del other
        # A repeated expert doesn't fit the limit. No partial split, and its
        # replacement is visible on the GPU after the second call.
        x,gate=data(8,8,True)
        bank=partial()
        for limit in [7,8]:
            y,_,stats=worker.forward(x,gate,layer,bank,packed,allow,limit)
            assert stats[0]==0 and (bank[1][0,:96]==96).any()
            assert torch.equal(y.view(torch.int16),run(x,gate,direct).view(torch.int16))
        # One eligible expert goes to CPU while another follows the usual
        # GPU miss path. The CPU must not publish or evict a slot.
        x,gate=data(4,2,False)
        arena.copy_(direct[2])
        bank=partial()
        allow.zero_()
        allow[96]=1
        y,_,stats=worker.forward(x,gate,layer,bank,packed,allow,8)
        assert stats[0]==1 and not (bank[1][0,:96]==96).any() and (bank[1][0,:96]==97).any()
        assert torch.equal(y.view(torch.int16),run(x,gate,direct).view(torch.int16))
        print("PASS bounded group fallback and CPU + GPU miss",flush=True)
    test_data=dict(layer=args.layer,rounds=args.rounds,cores=args.first_cpu,smt=args.smt_offset,
                   ops_sha256=hashlib.sha256(args.lib.read_bytes()).hexdigest(),
                   rotation=rotation,cpu_sha256=hashlib.sha256((args.lib.parent/'cpu.so').read_bytes()).hexdigest(),cases=result)
    (args.output/f'bench-{args.smt_offset}.json').write_text(json.dumps(test_data,indent=2))
    print('PASS',len(result))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--lib',type=Path,default=Path('vmini/ops.so'))
    p.add_argument('--reference',action='store_true')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--rounds',type=int,default=50)
    p.add_argument('--cold',action='store_true')
    p.add_argument('--layer',type=int,default=23)
    p.add_argument('--first-cpu',type=int,default=48)
    p.add_argument('--smt-offset',type=int,default=96)
    test(p.parse_args())

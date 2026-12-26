"""Kernel-only V3 parity tests, no weights file, model creation or scheduler."""
import argparse
import ctypes as C
import json
from pathlib import Path
from statistics import median
import time
import torch

from vmini.pool import Pool
from vmini.selection import Selection

gpu = 'cuda'
ops = torch.ops.vmini
cases = [(1, 1), (4, 1), (16, 1), (32, 1), (33, 1), (5, 13), (32, 17), (32, 32)]


def bank(slots, h13, h2):
    units = torch.arange(384, dtype=torch.int32, device=gpu).reshape(3, 128).T.contiguous()
    state = units.new_zeros((2, 128))
    state[0] = torch.arange(128, device=gpu)
    state[0, slots:] = -2
    arena = units.new_empty((384, 196608))
    arena[units[:, :2].long()] = h13.cuda().view(128, 2, -1)
    arena[units[:, 2].long()] = h2.cuda().view(128, -1)
    return units[:slots], state, arena, False


def compare_moe():
    kw = dict(device=gpu, dtype=torch.half)
    host = lambda shape: torch.randint(-2**31, 2**31-1, shape, dtype=torch.int32, pin_memory=True)
    w13, w2 = host((128, 128, 3072)), host((128, 48, 4096))
    weights = (w13, torch.rand(128, 16, 1536, **kw)/32, w2, torch.rand(128, 6, 2048, **kw)/32)
    full = bank(128, w13, w2)
    saved = [] if args.save else torch.load(args.reference, weights_only=True)
    sel = Selection(gpu)
    checked = 0
    for step, (batch, tokens) in enumerate(cases):
        m = batch*tokens
        x = torch.randn(m, 2048, **kw)
        gate = torch.randn(m, 128, **kw)
        # Well-separated top 8. Repeat some IDs across tokens.
        ids = torch.arange(m*8, device=gpu).view(m,8) * 7 % 128
        gate.scatter_(1, ids, 10)
        ref = ops.moe(x, gate, *weights, *full)
        assert ref.isfinite().all()
        if args.save:
            saved.append(ref.cpu())
            continue
        assert torch.equal(ref.view(torch.int16).cpu(), saved[step].view(torch.int16))
        sel.begin(batch)
        starts = torch.arange(batch+1, device=gpu, dtype=torch.int32)*tokens
        partial = bank(96, w13, w2)
        # Poison non-resident storage; stale units must never be read.
        partial[2][torch.arange(384, device=gpu)%128 >= 96] = 0
        counters = torch.zeros(13, dtype=torch.int32, device=gpu)
        def run(t):
            return ops.hybrid_moe(x, gate, *weights, *partial, starts, sel.heat, sel.last, t, 0, None, counters)
        expected = torch.zeros((batch,128), dtype=torch.float32)
        active = torch.zeros((m,128), dtype=torch.float32)
        active.scatter_(1, ids.cpu(), 1.)
        for t in range(2):
            actual = run(t)
            assert torch.equal(ref.view(torch.int16), actual.view(torch.int16)), (step,t)
            checked += ref.numel()
            for item in active.reshape(batch,tokens,128).unbind(1):
                expected = expected*0.9170040432 + item
            assert torch.equal(sel.heat[0].cpu(), expected)
            assert torch.equal(sel.last[0].cpu(), torch.where(active.sum(0)>0,t,-1))
        keep = list(range(batch-1,-1,-2))
        shrunk = sel.resize(keep, 1).cpu()
        assert torch.equal(shrunk[0,:-1],expected[keep]) and not shrunk[:,-1].count_nonzero()
        times=[]
        for _ in range(9):
            a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            a.record()
            for _ in range(4): run(3)
            b.record()
            b.synchronize()
            times.append(a.elapsed_time(b)*250)
        print(json.dumps(dict(batch=batch, tokens=tokens, routes=m*8, active=min(128,m*8),
                               median_us=median(times), differing=0)), flush=True)
    if args.save:
        torch.save(saved, args.reference)
    if not args.save:
        # Low-scoring repeats still bypass the cache, even at 16 rows.
        starts = torch.arange(17, dtype=torch.int32, device=gpu)
        gate = torch.zeros(16, 128, **kw)
        gate[:, 120:] = 10
        x = x[:16]
        ref = ops.moe(x, gate, *weights, *full)
        partial = bank(8, w13, w2)
        ids = partial[1][0, :8]
        sel.begin(16)
        sel.heat[0, :, :8].fill_(4.)
        counters.zero_()
        def step(t):
            y = ops.hybrid_moe(x, gate, *weights, *partial, starts, sel.heat, sel.last, t, 0, None, counters)
            assert torch.equal(y.view(torch.int16), ref.view(torch.int16))
        step(0)
        assert ids.tolist() == list(range(8))
        assert counters[4:8].tolist() == [8, 8, 8, 8]
        sel.heat.zero_()
        step(1)
        assert ids.tolist() == list(range(120,128))
        step(2)
        assert counters[4:8].tolist() == [8, 16, 24, 8]
        print("PASS EMA repeated read-through, DMA replacement and reuse")
    return checked


def compare_donors():
    I,P=C.c_int,C.c_void_p
    choose=C.CDLL(str(args.original_quote.resolve())).choose
    choose.argtypes=[P,P,P,P,I,I,P,P,P,I,I,I,P]
    choose.restype=I
    sel=Selection(gpu)
    elapsed=[]
    for j in range(120):
        n=(1,4,8,16,24,32)[j%6]
        sel.begin(n)
        sel.heat.random_(0,4)
        sel.last.random_(-1,30)
        sizes=torch.randint(80,129,(48,)).tolist()
        count=(1,3,12,48,135)[j%5]
        state=torch.zeros(48,2,128,device=gpu,dtype=torch.int32)
        state[:,0,:j%5]=-1
        width=min(n*8,128)
        avg=(sum(sizes)-count)//48
        waves=(width+avg-1)//avg
        floor=(width+waves-1)//waves
        dst=(I*count)()
        assert choose(torch.cuda.current_stream().cuda_stream,sel.heat.data_ptr(),sel.last.data_ptr(),
                      state.data_ptr(),128,n,sel.device.data_ptr(),sel.host.data_ptr(),(I*48)(*sizes),
                      floor,count,0,dst)==0
        start=time.perf_counter()
        actual=sel.choose(count,sizes,state,False)
        elapsed.append(1e6*(time.perf_counter()-start))
        assert actual==list(dst), j
    print('original quote matched',len(elapsed),'cases; median host us',median(elapsed))


def check_pool():
    p=Pool(8,1,min_avg_slots=4)
    assert p.capacity == 1+4*72
    p.begin(4)
    p.reserve([16]*4)
    p.selection.heat[0].fill_(1)
    p.selection.heat[1,1].fill_(1)
    p.reserve([17,17,17,17])
    keep=[3,0]
    p.release(keep)
    assert p.selection.heat.shape==(48,2,128) and p.selection.heat[1].count_nonzero()==0
    assert torch.all(p.selection.heat[0]==1)
    p.admit(2)
    assert p.selection.heat.shape == (48,4,128)
    assert p.selection.heat[:,2:].count_nonzero() == 0
    p.reserve([18,18,1,1])
    p.release([])
    assert p.borrowed==0 and not p.history and p.slots==[8]*48 and p.selection.heat.numel()==0


if __name__ == "__main__":
    torch.manual_seed(304)
    parser = argparse.ArgumentParser()
    parser.add_argument('--ops', type=Path, default=Path(__file__).parent/'vmini/ops.so')
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--save', action='store_true', help='write reference using the original V3 op')
    parser.add_argument('--original-quote', type=Path)
    args = parser.parse_args()
    torch.ops.load_library(str(args.ops.resolve()))
    with torch.inference_mode():
        count=compare_moe()
        if not args.save:
            if args.original_quote: compare_donors()
            check_pool()
            print('PASS FP16 elements',count)

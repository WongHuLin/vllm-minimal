"""One resident/reference MoE layer, and that same layer with async DMA.
No generation, scheduler or model forward. See README for commands.
"""
import hashlib
import json
import os
import statistics
import sys
import time
from pathlib import Path

import torch
from safetensors import safe_open
from vmini.weights import pack

REF = sys.argv[1] == 'ref'
OUT = Path(sys.argv[2])
OUT.mkdir(exist_ok=True, parents=True)
LIB = Path(sys.argv[3] if REF else 'vmini/ops.so').resolve()
print('library', LIB, hashlib.sha256(LIB.read_bytes()).hexdigest())
torch.ops.load_library(str(LIB))
torch.manual_seed(194)
torch.set_grad_enabled(False)
kw = dict(device='cuda', dtype=torch.half)
layer = 0 if len(sys.argv) > 4 else 23
model = Path(os.environ['MODEL']) / 'model.safetensors'
with safe_open(model, framework='pt', device='cpu') as f:
    def bank(*parts):
        wx = [pack(f.get_tensor, *(f'model.layers.{layer}.mlp.experts.{e}.{part}_proj'
                                   for part in parts)) for e in range(128)]
        weights, scales = (torch.stack(v) for v in zip(*wx))
        pinned = torch.empty_like(weights, device='cpu', pin_memory=True).copy_(weights)
        return pinned, scales, weights.view(128, -1, 196608)
    cpu13, s13, gpu13 = bank('gate', 'up')
    cpu2, s2, gpu2 = bank('down')
packed = torch.cat((gpu13, gpu2), 1)
weights = cpu13, s13, cpu2, s2
ops = torch.ops.vmini
stats = torch.zeros(4, dtype=torch.int32, device='cuda')
original_scales = [x.clone() for x in (s13, s2)]

def cache(slots, contiguous=False):
    u = torch.arange(3 * slots, device='cuda', dtype=torch.int32)
    u = u.view(slots, 3) if contiguous else u.view(3, slots).T.contiguous()
    # An unowned extra unit guards the adjacent KV space.
    arena = torch.full((3 * slots + 1, 196608), 39, dtype=torch.int32, device='cuda')
    arena[u.long()] = packed[:slots]
    pitch = (slots + 3) // 4 * 4
    state = torch.full((2, pitch), -2, device='cuda', dtype=torch.int32)
    state[0, :slots] = torch.arange(slots, device='cuda', dtype=torch.int32)
    state[1, :slots] = 0
    return u, state, arena

def captured(directory):
    import numpy as np
    samples = json.loads((directory/'manifest.json').read_text())['samples']
    results = []
    for row in samples:
        if row['layer'] != 0: continue
        file = directory/row['file']
        assert hashlib.sha256(file.read_bytes()).hexdigest() == row['sha256']
        with np.load(file, allow_pickle=False) as tensors:
            x,g,y = [torch.from_numpy(tensors[k]).cuda() for k in ('x','logits','y')]
            old = tensors['owners'].tolist()
            active = set(tensors['ids'].flatten().tolist())
        slots, cold = len(old), len(active - set(old))
        hits = len(active) - cold
        u,st,a=cache(slots)
        st[0,:slots]=torch.tensor(old,device='cuda',dtype=torch.int32)
        st[1,:slots]=(torch.arange(slots,device='cuda',dtype=torch.int32)*13)%23
        live = st[0,:slots] >= 0
        a[u[live].long()] = packed[st[0,:slots][live].long()]
        initial, orig = st.clone(), a.clone()
        def reset():
            st.copy_(initial)
            a.copy_(orig)
        def issue(mode):
            if mode == 'base':return ops.moe(x,g,*weights,u,st,a,False)
            return ops.moe_dma(x,g,*weights,u,st,a,False,stats,2000000,0,mode=='serial')
        modes=['base'] if REF else ['base','serial','overlap']
        stats.zero_()
        def bits(tensor):
            return hashlib.sha256(tensor.cpu().numpy().tobytes()).hexdigest()
        signatures = []
        for mode in modes:
            reset()
            for turn in range(2):
                actual = issue(mode)
                assert torch.equal(actual.view(torch.int16),y.view(torch.int16)), (mode,turn,file)
                live = st[0,:slots]>=0
                assert torch.equal(a[u[live].long()],packed[st[0,:slots][live].long()])
                assert torch.equal(a[-1],orig[-1])
                sig=[bits(actual),bits(st),bits(a)]
                if mode=='base':signatures.append(sig)
                else:assert sig==signatures[turn],(mode,turn,file)
        counts=stats.tolist()
        if not REF:
            assert signatures==json.loads((OUT/'capture-ref.json').read_text())[len(results)]['signatures']
        events={mode:[] for mode in modes}
        for turn in range(19):
            for mode in (modes[::-1] if turn%2 else modes):
                reset()
                begin,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                begin.record()
                actual=issue(mode)
                end.record()
                if turn>=4:events[mode].append((begin,end))
        torch.cuda.synchronize()
        record=dict(name=file.stem, m=len(x), hits=hits, misses=cold, slots=slots,
                    dma=bool(cold and hits < slots and cold <= slots), wrapped=len(active)>slots,
                    signatures=signatures, counts=counts)
        for mode,ev in events.items():
            ts=[a.elapsed_time(z)*1000 for a,z in ev]
            record[mode+'_samples']=ts
            record[mode]=round(statistics.median(ts),3)
        print(file.stem,slots,hits,cold,record['dma'],[record[k] for k in modes])
        results.append(record)
        (OUT/('capture-ref.json' if REF else 'capture.json')).write_text(json.dumps(results,indent=2))
    assert len(results)==25
    assert torch.equal(s13,original_scales[0]) and torch.equal(s2,original_scales[1])
    print('CAPTURE PASS',len(results),sum(x['dma'] for x in results))
if layer==0:
    captured(Path(sys.argv[4]))
    sys.exit(0)


# Number of tokens, number of hot experts, number of cold experts, slots.
cases = [(1,8,0,96),(1,0,8,96),(4,28,4,96),(16,88,1,96),(32,92,4,96),
         (32,95,1,96),(32,94,2,96),(64,67,3,74),(144,74,6,96),
         (512,88,8,96),(2048,88,8,96),(32,7,20,7),(32,96,32,96),(32,60,32,64),(32,62,64,64),(32,52,68,56)]
def inputs(m,h,c,s):
    assert h <= s and s+c <= 128 and 8 <= h+c <= m*8
    x = torch.randn((m,2048),**kw) * .05
    gate = torch.full((m,128), -20., **kw)
    expert = torch.tensor([*range(h), *range(s,s+c)], device='cuda')
    idx = expert[torch.arange(m * 8, device='cuda').view(m,8) % (h+c)]
    gate.scatter_(1, idx, torch.linspace(0,1,8,**kw).expand(m,-1))
    return x, gate

samples = [inputs(*c) for c in cases]
gold = OUT / 'resident.pt'
if REF:
    u,state,arena = cache(128,True)
    outputs = [ops.moe(x,g,*weights,u,state,arena,True).cpu() for x,g in samples]
    torch.save(outputs, gold)
    print('gold',len(outputs))
    # Measure the unmodified binary in its own process (same torch op namespace).
    frozen = {}
    for i,(m,h,c,s) in enumerate(cases):
        if not (h > 0 and c > 0 and h<s and c<=s):continue
        x,g=samples[i]
        u,st,a=cache(s)
        init=st.clone()
        times=[]
        for j in range(28):
            st.copy_(init)
            a[u.long()] = packed[:s]
            torch.cuda.synchronize()
            t=time.perf_counter_ns()
            y=ops.moe(x,g,*weights,u,st,a,False)
            torch.cuda.synchronize()
            us=(time.perf_counter_ns()-t)/1000
            if j>=4:times.append(us)
            if j in (0,27):assert torch.equal(y.cpu().view(torch.int16),outputs[i].view(torch.int16))
        frozen[str(i)] = times
    (OUT/'frozen.json').write_text(json.dumps(frozen))
    sys.exit(0)
outputs = torch.load(gold, map_location='cuda', weights_only=True)
checked = 0
results = []
def verify(y, ref, tag):
    global checked
    diff = int((y.view(torch.int16) != ref.view(torch.int16)).sum())
    assert torch.isfinite(ref).all() and diff == 0, (tag, diff)
    checked += y.numel()

for i,(m,h,c,s) in enumerate(cases):
    x,g = samples[i]
    ref = outputs[i]
    u,st,a = cache(s)
    initial = st.clone()
    expected = st.clone()
    ref_bank = a.clone()
    verify(ops.moe(x,g,*weights,u,expected,ref_bank,False),ref,('original',i))
    mixed = h > 0 and c > 0 and h < s and c <= s
    profile = mixed and m == 32 and c in (1,2,4)
    def invoke(mode):
        if mode == 'original':
            return ops.moe(x,g,*weights,u,st,a,False)
        delay = 20000000 if mode=='timeout' else 0
        timeout = 1000 if delay else 2000000
        return ops.moe_dma(x,g,*weights,u,st,a,False,stats,timeout,delay,mode=='serial')

    modes = ['overlap','serial'] + (['timeout'] if mixed else [])
    metrics = dict(shape=[m,h,c,s], selected='dma' if c and h<s and c<=s else 'base')
    if mixed:
        ts=json.loads((OUT/'frozen.json').read_text())[str(i)]
        metrics['frozen_median_us']=round(statistics.median(ts),3)
        metrics['frozen_p90_us']=round(sorted(ts)[21],3)
    for mode in modes:
        st.copy_(initial)
        a[u.long()] = packed[:s]
        stats.zero_()
        y = invoke(mode)
        verify(y,ref,(mode,i))
        assert torch.equal(st,expected) and torch.equal(a,ref_bank),('cache',mode,i)
        counts = stats.tolist()
        if mode=='timeout':assert counts[1] and counts[3],(mode,i,counts)
        metrics[mode+'_wait_counts']=counts
        # Immediate reuse also proves completion in timeout cases.
        if h+c<=s:
            y=invoke('overlap')
            verify(y,ref,('reuse',mode,i))
            assert stats.tolist()==counts
    if mixed:
        # A wrapped DMA may overwrite hits. Restore all bytes as well as metadata.
        times = {k:[] for k in ('original','serial','overlap')}
        for j in range(28):
            order=list(times)
            if j%2:order.reverse()
            for mode in order:
                st.copy_(initial)
                a[u.long()] = packed[:s]
                torch.cuda.synchronize()
                start=time.perf_counter_ns()
                y=invoke(mode)
                torch.cuda.synchronize()
                elapsed=(time.perf_counter_ns()-start)/1000
                if j>=4:times[mode].append(elapsed)
                if j in (0,27):verify(y,ref,('timed',mode,i))
        metrics['us']=times
        for mode,ts in times.items():
            metrics[mode+'_median_us']=round(statistics.median(ts),3)
            metrics[mode+'_p90_us']=round(sorted(ts)[21],3)
        if profile:
            from torch.profiler import profile as profiler, ProfilerActivity
            st.copy_(initial)
            torch.cuda.synchronize()
            with profiler(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA]) as pro:
                y=invoke('overlap')
                torch.cuda.synchronize()
            verify(y,ref,('profiler',i))
            file=OUT/f'trace-{i}.json'
            pro.export_chrome_trace(str(file))
            events=[v for v in json.loads(file.read_text())['traceEvents'] if v.get('cat') in ('kernel','gpu_memcpy')]
            seq=sorted(events,key=lambda v:v['ts'])
            gpu=[v for v in seq if 'Marlin' in v['name'] or 'act_and_mul' in v['name']]
            dma=[v for v in seq if 'HtoD' in v['name'] and v['args']['bytes'] >= 768*1024]
            assert len(gpu)==6 and len(dma)==3*c,(len(gpu),len(dma),[v['name'][:60] for v in seq])
            inter=sum(max(0,min(v['ts']+v['dur'],w['ts']+w['dur'])-max(v['ts'],w['ts'])) for v in gpu[:3] for w in dma)
            metrics['cupti']=dict(intersection_us=inter,dma_busy_us=sum(v['dur'] for v in dma),hot_busy_us=sum(v['dur'] for v in gpu[:3]),
                                  bytes=sum(v['args']['bytes'] for v in dma),first_hot=gpu[0]['ts'],first_cold=gpu[3]['ts'])
    results.append(metrics)
    (OUT/'results.json').write_text(json.dumps(results,indent=2))
    print(i,{k:v for k,v in metrics.items() if k!='us'})
# Different experts back-to-back on the same arena. Include adjacent W13 units.
for contiguous in (True,False):
    u,st,a=cache(96,contiguous)
    for turn in range(3):
        base=turn * 8
        x=samples[4][0]
        g=torch.full((32,128), -20., **kw)
        idx=torch.arange(base,base+96,device='cuda')[torch.arange(256,device='cuda').view(32,8)%96]
        g.scatter_(1, idx, torch.linspace(0,1,8,**kw).expand(32,-1))
        ref_u,ref_s,ref_a=cache(128,True)
        ref=ops.moe(x,g,*weights,ref_u,ref_s,ref_a,True)
        y=ops.moe_dma(x,g,*weights,u,st,a,False,stats)
        z=ops.moe_dma(x,g,*weights,u,st,a,False,stats)
        verify(y,ref,('turn',turn))
        verify(z,ref,('immediate',turn))
        assert torch.equal(a[u.long()],packed[st[0,:96].long()])
# An invalid ID table must fail before DMA or owner publication.
u,st,a=cache(96)
u[95,2]=u[0,0]
orig_state,orig_bank=st.clone(),a.clone()
try:
    ops.moe_dma(*samples[4],*weights,u,st,a,False,stats)
except RuntimeError as e:
    assert 'Duplicate DMA unit' in str(e)
else:raise AssertionError('alias not rejected')
assert torch.equal(st,orig_state) and torch.equal(a,orig_bank)
assert torch.equal(s13,original_scales[0]) and torch.equal(s2,original_scales[1])
print('PASS',len(cases),'cases,',checked,'FP16 elements checked')

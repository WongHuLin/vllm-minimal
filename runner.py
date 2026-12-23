"""Original MATH64 scheduler, actual vmini model forwards; reference read only after draining."""
from schedule import *
import gzip,os,sys,math,time,statistics
from time import perf_counter as now
import numpy as np,torch,vmini
version,ss,folder=sys.argv[1:4];slots=int(ss)
out=Path(folder);out.mkdir(exist_ok=False,parents=True)
def save(name,obj):
    q=out/(name+'.tmp');q.write_text(json.dumps(obj,ensure_ascii=False,separators=(',',':')));q.replace(out/name)
def digest(file):
    h=hashlib.sha256()
    with open(file,'rb') as f:
        for data in iter(lambda:f.read(2**22),b''):h.update(data)
    return h.hexdigest()
root=Path(vmini.__file__).resolve().parent
assert root==Path(os.environ['PYTHONPATH']).resolve()/'vmini'
gpu=int(os.environ['CUDA_VISIBLE_DEVICES'])
torch.cuda.set_per_process_memory_fraction(ALLOC/torch.cuda.get_device_properties(0).total_memory)
print('START',gpu,version,slots,root,torch.cuda.get_device_properties(0),flush=True)
dyn=version in ('V2','V3')
num=physical(slots)
upper=128 if dyn else slots
base=physical(upper)
cfg=dict(arm=version,slots=slots,upper=upper,physical=num,initial=base,pool_bytes=POOL,scale_bytes=SCALE,allocator=ALLOC,device=gpu,lib=str(root),hashes={str(p):digest(p) for p in [*root.glob('*.py'),root/'ops.so',Path('runner.py'),Path('schedule.py'),*Path('old').glob('**/*.py')]},context=31584,limit=32,budget=1024)
save('config.json',cfg)
kwargs={} if version=='V0' else {'gpu_expert_slots':upper}
if dyn:kwargs['kv_base_pages']=base-1
model=vmini.LLM(os.environ['MODEL'],**kwargs)
assert model.stop=={151643,151645} and (version!='V0' or slots==128)
def nbytes(t):return t.numel()*t.element_size()
sc=sum(nbytes(q[1]) for l in model.layers for q in [l.w13,l.w2])
assert sc==SCALE and all(q[1].is_cuda for l in model.layers for q in [l.w13,l.w2])
if not dyn:
    cache=model.embedding.new_empty((48,2,num,16,4,128))
    weights=sum(nbytes(q[0]) for l in model.layers for q in [l.w13,l.w2])
    assert weights+nbytes(cache)+sc==POOL
    model.misses=torch.zeros((70000,48),dtype=torch.int32,device='cuda')
else:
    from dynrun import attach
    null=model.embedding.new_empty((48,2,16,4,128))
    assert nbytes(model.pool.storage)+nbytes(null)+sc==POOL
    handler=attach(model,version,slots)
    model.misses=model.ctrl.miss
def mode(batch):
    return ('mixed' if any(not t.is_prompt for t in batch.items) else 'prefill') if batch.prompt_run else 'decode'
@torch.inference_mode()
def run(qs,cap=None):
    global_s=make(num)
    manager=global_s.block_manager
    live=global_s
    n=0
    first={};ends={};last_key=None;peak=0;outputs=0;records=[]
    if dyn:handler.begin()
    model.misses.zero_()
    if not cap:
        from capture import Capture
        capture=Capture(out/'logits.csv',model.head.shape[0])
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
    start=time.time()
    t0=now()
    seqs=add(live,qs,cap)
    prev=t0;stamp=t0
    while live.has_unfinished_seqs():
        batch=live.schedule()
        items=batch.items
        assert items and n<len(model.misses)
        ids=[x.request_id for x in items]
        offsets=[x.position_start for x in items]
        chunks=[x.token_ids for x in items]
        logical=manager.capacity-manager.get_num_free_blocks()
        peak=max(peak,logical)
        if dyn:
            logits=handler.forward(n,live,items,ids,offsets,chunks)
            lo,hi,occupancy,used=handler.stats()
        else:
            model.cursor=n
            key=tuple((x.request_id,id(x.block_table)) for x in items)
            if last_key!=key:
                # Logical block ids index a fixed cache. Padding is never addressed.
                tables=[x.block_table for x in items]
                width=max(map(len,tables))
                model.tables=tables
                pages=torch.tensor([v+(0,)*(width-len(v)) for v in tables],device='cuda',dtype=torch.int32)
                last_key=key
            logits=model._step(chunks,offsets,pages,cache)
            lo=hi=slots;occupancy=slots*48;used=logical
        if not cap:
            assert len(logits)==len(ids)
            capture.stage(n,logits)
        tokens=logits.argmax(-1).tolist()
        if not cap:capture.ready(n,ids,offsets)
        sampled={x.request_id:t for x,t in zip(items,tokens) if not x.is_prompt or x.is_last_prompt_chunk}
        changed=live.process_outputs(batch,sampled)
        if dyn:handler.post(live,changed)
        emit=now()
        outputs+=len(sampled)
        for x in changed:
            if len(x.output_token_ids)==1:first[x.request_id]=emit-t0
            if x.finished:ends[x.request_id]=emit-t0
        records.append((n,mode(batch),len(ids),sum(map(len,chunks)),len(sampled),emit-prev,emit-t0,logical,used,lo,hi,occupancy,live.preemptions,live.recomputed_tokens))
        prev=emit;n+=1
        if not cap and (n==1 or n%1000==0 or emit-stamp>=60):
            stamp=emit
            print('progress',version,slots,n,outputs,round(emit-t0,2),len(ends),live.preemptions,live.recomputed_tokens,logical,lo,hi,flush=True)
    if dyn:handler.finish()
    torch.cuda.synchronize();elapsed=now()-t0
    assert manager.capacity==manager.get_num_free_blocks()
    manager.assert_consistent()
    if cap:return
    capture.close()
    memory=dict(allocated=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved())
    answers=[dict(id=x.request_id,tokens=x.output_token_ids,finish=x.finish_reason,stop=x.stop_reason,ttft=first[x.request_id],completion=ends[x.request_id]) for x in seqs]
    save('answers.json',answers)
    counters=model.misses[:n].sum(dim=1).cpu().tolist()
    import csv
    with open(out/'steps.csv','w') as f:
        w=csv.writer(f)
        w.writerow('step phase batch rows emitted seconds elapsed logical used low high resident preemptions recomputed misses'.split())
        w.writerows([*r,a] for r,a in zip(records,counters))
    gold={x['id']:x for x in json.load(open('audit/answers.json'))}
    mismatches=[x['id'] for x in answers if not all(x[k]==gold[x['id']][k] for k in ('tokens','finish','stop'))]
    result=dict(**cfg,seconds=elapsed,start=start,output=outputs,tps=outputs/elapsed,steps=n,completed=len(ends),preemptions=live.preemptions,recomputed=live.recomputed_tokens,
        peak_pages=peak,actual_peak_pages=max(r[8] for r in records),peak_alloc=memory['allocated'],peak_reserved=memory['reserved'],misses=sum(counters),
        min_slots=min(r[9] for r in records),min_mean_slots=min(r[11] for r in records)/48,max_slots=max(r[10] for r in records),
        mismatch=mismatches,**{'p%d_%s'%(p,key):float(np.percentile(list(d.values()),p)) for key,d in [('ttft',first),('completion',ends)] for p in (90,95)})
    if dyn:result.update(handler.extra())
    save('result.json',result)
    print('DONE',version,slots,outputs,round(elapsed,3),round(outputs/elapsed,3),'mismatches',mismatches,flush=True)
    assert memory['reserved']<=ALLOC
warmfile='/data/wong/online_mix_1024_cpu/result/calibration.jsonl.gz'
with gzip.open(warmfile,'rt') as fp:warm=[dict(id='warm'+str(i),prompt=x['prompt']) for i,x in enumerate(map(json.loads,fp)) if len(x['prompt'])<256][:32]
assert len(warm)==32
run(warm[:1],2);run(warm,2)
print('WARMUP OK',torch.cuda.memory_allocated(),torch.cuda.memory_reserved(),flush=True)
run(cases)

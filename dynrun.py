"""Bridge the original scheduler to the V2 pool or B-selected experimental pool."""
import ctypes as C
from time import perf_counter as now
from pathlib import Path
import torch
import os, importlib.util
spec=importlib.util.spec_from_file_location('extras',Path(__file__).parent/os.environ['ARM']/'extras.py')
extras=importlib.util.module_from_spec(spec)
spec.loader.exec_module(extras)
from schedule import physical
from dynamic import DPool,DBPool

P,I=C.c_void_p,C.c_int
lib=C.CDLL(str(Path(__file__).with_name('quote.so').resolve()))
lib.choose.argtypes=[P,P,P,P,I,I,P,P,P,I,I,I,P]
lib.choose.restype=I

class Handler:
    def __init__(self,m,v,minimum):
        self.model=m
        self.track=v=='V3'
        self.minimum=1
        assert minimum == 96
        p=self.pool=m.pool
        p.capacity=p.base_pages+72*(p.max_slots-minimum)
        assert p.capacity==physical(minimum)-1
        assert p.max_slots==128 and not p.borrowed and not p.used
        if self.track:
            p.__class__=DBPool
            p.chooser=self.choose
            p.history=[]
            p.direct=[True]*48
            self.cpu=torch.empty(6144*3,dtype=torch.int32,pin_memory=True)
            self.device=torch.empty_like(self.cpu,device='cuda')
        else:p.__class__=DPool
        self.miss=torch.zeros((70000,48),dtype=torch.int32,device='cuda')
        self.heat=torch.zeros((48,0,128),dtype=torch.float32,device='cuda')
        self.last=torch.full((48 if self.track else 0,128),-1,dtype=torch.int32,device='cuda')
    def begin(self):
        extras.begin(self)
        self.pool.begin()
        self.queries=0
        self.quote_s=0.
        self.lent=self.given=0
        self.step=0
        self.last.fill_(-1)
        self.all_heat=self.heat[:,:0]
        self.peak_borrowed=0
        self.peak_slots=None
        self.preempts=0
    def before(self,p):
        pass
    def choose(self,count,slots,state,prefill):
        if prefill:return [j%48 for j in range(count)]
        t=now()
        # Bound new donors by the wave count of uniform rotation at the same pressure.
        width=min(self.all_heat.size(1)*8,128)
        avg=(sum(slots)-count)//48
        waves=(width+avg-1)//avg
        low=max(self.minimum,(width+waves-1)//waves)
        assert sum(max(0,n-low) for n in slots)>=count
        donors=(I*count)()
        err=lib.choose(torch.cuda.current_stream().cuda_stream,self.all_heat.data_ptr(),self.last.data_ptr(),
            state.data_ptr(),state.shape[-1],self.all_heat.size(1),self.device.data_ptr(),self.cpu.data_ptr(),
            (I*48)(*slots),low,count,0,donors)
        if err:raise RuntimeError(err)
        self.queries+=1
        self.quote_s+=now()-t
        return list(donors)
    def discard(self,dead):
        p=self.pool
        if not dead:return
        keep=[j for j,rid in enumerate(p.ids) if rid not in dead]
        if len(keep)==len(p.ids):return
        prev=p.borrowed
        p.release(keep)
        self.given+=prev-p.borrowed
        if self.track:
            self.all_heat=self.all_heat.index_select(1,torch.tensor(keep,dtype=torch.long,device='cuda'))
            self.heat=self.all_heat
    def forward(self,n,sched,items,ids,offsets,chunks):
        p=self.pool
        if sched.preemptions!=self.preempts:
            self.discard(set(p.ids)-{q.request_id for q in sched.running if q.num_computed_tokens})
            self.preempts=sched.preemptions
        p.select(ids,offsets)
        before=p.borrowed
        subset=None
        if self.track:
            if ids!=p.ids:
                active=dict(zip(p.ids,range(len(p.ids))))
                indices=[active.setdefault(r,len(active)) for r in ids]
                new=len(active)-len(p.ids)
                if new:
                    tail=self.all_heat.new_zeros((48,new,128))
                    self.all_heat=torch.cat((self.all_heat,tail),dim=1)
                if indices!=list(range(len(active))):
                    subset=torch.tensor(indices,dtype=torch.long,device='cuda')
            self.heat=self.all_heat if subset is None else self.all_heat.index_select(1,subset)
        logits=self.model._step(chunks,offsets,[q.seqlen_k for q in items])
        if subset is not None:self.all_heat.index_copy_(1,subset,self.heat)
        self.lent+=p.borrowed-before
        if p.borrowed>self.peak_borrowed:
            self.peak_borrowed=p.borrowed;self.peak_slots=list(p.slots)
        return logits
    def stats(self):
        p=self.pool
        assert sum(p.slots)>=4608 and p.borrowed<=1536 and p.used<=p.capacity
        return min(p.slots),max(p.slots),sum(p.slots),p.used
    def post(self,sched,changed):
        self.discard({q.request_id for q in changed if q.finished})
    def finish(self):
        p=self.pool
        assert not p.ids and not p.used and not p.borrowed and p.slots==[128]*48
        assert self.given==self.lent
        extras.finish(self)
    def extra(self):
        return dict(quote_calls=self.queries,quote_s=self.quote_s,loans=self.lent,returns=self.given,peak_borrowed=self.peak_borrowed,peak_slots=self.peak_slots,**extras.extra(self))

def attach(model,version,minimum):
    model.ctrl=Handler(model,version,minimum)
    extras.setup(model,model.ctrl)
    return model.ctrl

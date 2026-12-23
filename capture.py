"""Check all FP16 logit bits. Pinned copy on producer stream before argmax sync."""
import hashlib, json, torch
from concurrent.futures import ThreadPoolExecutor

class Capture:
    def __init__(self, path, vocab):
        self.buffers = torch.empty((4, 32, vocab), dtype=torch.float16, pin_memory=True)
        self.work = ThreadPoolExecutor(max_workers=1)
        self.jobs = [None]*len(self.buffers)
        self.rows = open(path.with_name('rows.bin'), 'xb', buffering=262144)
        self.fp = open(path,'x',buffering=32768)
        self.fp.write("step,rows,cols,dtype,order_sha256,logits_sha256\n")

    def stage(self, step, logits):
        i=step%len(self.jobs)
        if self.jobs[i] is not None:
            self.jobs[i].result()
        assert logits.dtype==torch.float16 and logits.is_contiguous() and logits.ndim==2
        assert logits.shape[1]==self.buffers.shape[2]
        self.buffers[i,:len(logits)].copy_(logits,non_blocking=True)

    def ready(self, step, ids, offsets):
        # Called after same-stream argmax().tolist(), which waits for stage().
        i=step%len(self.jobs)
        self.jobs[i]=self.work.submit(self.store,step,ids,offsets,self.buffers[i,:len(ids)].numpy())

    def store(self,step,ids,offsets,a):
        order=hashlib.sha256(json.dumps([ids,offsets],separators=(',',':')).encode()).hexdigest()
        assert a.flags['C_CONTIGUOUS'] and a.nbytes==a.size*2
        bits=hashlib.sha256(memoryview(a).cast('B')).hexdigest()
        self.rows.write(b''.join(hashlib.sha256(memoryview(row).cast('B')).digest() for row in a))
        self.fp.write(f'{step},{len(ids)},{a.shape[1]},float16,{order},{bits}\n')
        if step%100==0:self.fp.flush()

    def close(self):
        self.work.shutdown()
        for j in self.jobs:
            if j is not None:j.result()
        self.fp.close()
        self.rows.close()

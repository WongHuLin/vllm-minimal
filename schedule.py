import json,hashlib
from pathlib import Path
from old.engine.scheduler import Scheduler
from old.engine.block_manager import BlockManager
from old.config import EngineConfig,SchedulerConfig,CacheConfig,ModelConfig
from old.sequence import Sequence
from old.sampling_params import SamplingParams

PAGE=1572864
EXTRA_PAGES=1840
POOL=18054905856 + EXTRA_PAGES*PAGE
ALLOC=22160*1048576
SCALE=48*128*73728
def physical(s):return 1975+EXTRA_PAGES+72*(128-s)
cases=json.load(open('audit/math64-eos.json'))['requests']
assert len(cases)==64 and all(x['max_tokens'] is None and not x['ignore_eos'] for x in cases)
assert hashlib.sha256(Path('audit/math64-eos.json').read_bytes()).hexdigest()=='bb3da2ca10e328c6bb8f37174ed5c32a7ed45709e9af6df027ff7dbd64b547b0'
def make(num):
    cfg=EngineConfig(model_config=ModelConfig('Qwen3',dtype='float16',max_model_len=31584),
        cache_config=CacheConfig(block_size=16,kv_cache_memory_bytes=PAGE*num,admission_headroom_tokens=0,prefix_reclaim_blocks=0),
        scheduler_config=SchedulerConfig(max_num_seqs=32,max_num_batched_tokens=1024,incremental_kv=True,mixed_chunked_prefill=True),
        deterministic_ops=True,deterministic_profile='invariant_marlin')
    return Scheduler(cfg,BlockManager(num),16,[151645,151643])
def add(s,items=cases,cap=None):
    seqs=[]
    for r in items:
        q=Sequence(r['id'],tuple(r['prompt']),SamplingParams(temperature=0,max_tokens=cap,ignore_eos=cap is not None),0.)
        s.add_sequence(q);seqs.append(q)
    return seqs
if __name__=='__main__':
    import sys
    ref={r['id']:r['tokens'] for r in json.load(open('audit/answers.json'))}
    for v in sys.argv[1:]:
        s=make(physical(int(v)))
        qs=add(s);steps=peak=cnt=0
        while s.has_unfinished_seqs():
            batch=s.schedule();steps+=1
            peak=max(peak,s.block_manager.capacity-s.block_manager.get_num_free_blocks())
            data={it.request_id:ref[it.request_id][len(q.output_token_ids)] for it,q in zip(batch.items,batch.scheduled_seqs) if not it.is_prompt or it.is_last_prompt_chunk}
            cnt+=len(data)
            s.process_outputs(batch,data)
        print(v,steps,peak,s.preemptions,s.recomputed_tokens,cnt,flush=True)

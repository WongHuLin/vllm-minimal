"""Full MATH64 dynamic floor 96 vs 80 audit. Use Python 3.12 -B check.py --write.
--history-only checks the old runs and CPU schedules, --prefix validates available
rows, --partial allows unfinished arms. Never runs a model or opens a GPU.
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter
from datetime import datetime
import hashlib
import importlib.util
import math
from pathlib import Path
import re
import sys

if not __debug__:
    raise RuntimeError("The auditor needs assertions")
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
RUN = HERE.parent
HIST = RUN.parent
ROOT = HIST.parent
spec = importlib.util.spec_from_file_location("v4_check", HIST / "audit/check.py")
v4 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v4)
old, g = v4.old, v4.g
read, readcsv, sha = v4.read, v4.readcsv, v4.sha
PAGE, UNIT, POOL, CAP = old.PAGE, old.UNIT, old.POOL, old.CAP
assert 48*128*3*UNIT + 3815*PAGE + g.SCALE == POOL == 20948975616
assert CAP == 22160*2**20
ARMS = {"base": (HIST, 2, "48-63,144-159", "2a9a30e"),
        "fast": (HIST / "profile4", 3, "64-95,160-191", "9662fe3")}
EXPECTED = {96:(23597,348081,387088,20,32874),80:(22779,348031,354214,0,0)}
METRICS = list(dict.fromkeys(v4.METRICS + [
    "steps","logit_rows","forward_tokens","quote_calls","quote_s","floor_steps",
    "below96_steps","peak_mean_floor","max_extra_pages","peak_resident",
    "min_resident","mean_batch","decode_steps","decode_seconds","decode_misses",
    "mixed_steps","mixed_seconds","mixed_misses","miss_steps","mean_miss_per_step",
    "cpu_eligible_calls","cpu_split_calls","cpu_routes","cpu_experts","refills",
    "explicit","bypass","fused","refills_per_output","misses_per_output"]))


def write(name, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with (HERE/name).open("w", newline="") as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        w.writerows(rows)


def replay(floor):
    """Replay FIFO decisions with the frozen scheduler and fixed previous tokens."""
    physical = 3815 + (128-floor)*72
    s = g.schedule.make(physical)
    bm = s.block_manager
    assert bm.capacity == physical-1
    qs = g.schedule.add(s, g.REQUESTS)
    rows = {q.request_id: [] for q in qs}
    steps, first, end = [], {}, {}
    nrows = previous = lent = back = quotes = 0
    borrowed = lambda pages: (max(pages-3814,0)*2+2)//3
    while s.has_unfinished_seqs():
        i = len(steps)
        batch = s.schedule()
        logical = bm.capacity-bm.get_num_free_blocks()
        current = {q.request_id:q.num_computed_tokens for q in s.running}
        held = sum((n+15)//16 for n in current.values())
        ids, offsets, chosen, ntok = [], [], {}, 0
        for j,(it,q) in enumerate(zip(batch.items, batch.scheduled_seqs, strict=True)):
            rid = q.request_id
            assert rid == it.request_id and current[rid] == it.position_start
            ids.append(rid)
            offsets.append(it.position_start)
            current[rid] = it.seqlen_k
            ntok += it.seqlen_q
            if not it.is_prompt or it.is_last_prompt_chunk:
                k = len(rows[rid])
                assert k == len(q.output_token_ids) and it.seqlen_k == len(q.prompt_token_ids)+k
                rows[rid].append(nrows+j)
                first.setdefault(rid,i)
                chosen[rid] = g.GOLD[rid]["tokens"][k]
        used = sum((n+15)//16 for n in current.values())
        assert 0 <= held <= used <= logical < physical and used
        debt0,debt1 = borrowed(held),borrowed(used)
        assert debt0<=previous and debt1<=48*(128-floor)
        back += previous-debt0
        lent += debt1-debt0
        quotes += int(held>0 and debt1>debt0)
        previous = debt1
        phase = ("mixed" if any(not it.is_prompt for it in batch.items) else "prefill") if batch.prompt_run else "decode"
        for q in s.process_outputs(batch, chosen):
            if q.finished: end[q.request_id]=i
        steps.append((phase,len(ids),ntok,len(chosen),logical,s.preemptions,
                      s.recomputed_tokens,used,g.digest([ids,offsets]),nrows))
        nrows += len(ids)
    assert lent == back+previous and bm.capacity==bm.get_num_free_blocks()
    assert len(first)==len(end)==len(qs)==64
    assert len({j for js in rows.values() for j in js})==sum(map(len,rows.values()))==g.OUTPUT
    for q in qs:
        assert q.finished and q.output_token_ids==g.GOLD[q.request_id]["tokens"]
    peak = max(t[7] for t in steps)
    min_slots = 6144-borrowed(peak)
    shape = g.digest([t[:9] for t in steps])
    stats = dict(floor_mean=floor, floor_total=48*floor, method="CPU replay only",
        usable_pages=bm.capacity, peak_logical=max(t[4] for t in steps), peak_used=peak,
        unused_at_peak=bm.capacity-peak, peak_borrowed=6144-min_slots,
        min_resident=min_slots, min_mean_slots=min_slots/48,
        steps=len(steps), logit_rows=nrows, forward_tokens=sum(t[2] for t in steps),
        output=g.OUTPUT, preemptions=s.preemptions, recomputed=s.recomputed_tokens,
        loans=lent, returns=back+previous, quote_calls=quotes,
        floor_steps=sum(6144-borrowed(t[7])==48*floor for t in steps),
        below96_steps=sum(t[7]>6118 for t in steps), first_loan_step=next(i for i,t in enumerate(steps) if t[7]>3814),
        peak_step=next(i for i,t in enumerate(steps) if t[7]==peak), schedule_sha256=shape)
    if floor in EXPECTED:
        assert tuple(stats[k] for k in ("steps","logit_rows","forward_tokens","preemptions","recomputed"))==EXPECTED[floor]
    return dict(rows=rows,steps=steps,nrows=nrows,first=first,end=end,stats=stats)


def source_check():
    for f in ("runner.py","schedule.py","capture.py","bpool.py","dynamic.py"):
        assert (HIST/f).read_bytes()==(RUN/f).read_bytes() and sha((RUN/f).read_bytes())==v4.REF_FREEZE[f],f
    expected=(HIST/"dynrun.py").read_text().replace('minimum == 96','minimum == 80').replace('>=4608','>=3840').replace('<=1536','<=2304')
    assert expected==(RUN/"dynrun.py").read_text()


def provenance(folder,d):
    arm=folder.name
    baseline,gpu,cores,commit=ARMS[arm]
    root=folder.parent.parent
    level=d["slots"]
    assert root==(RUN if level==80 else baseline)
    log=(root/f"{arm}.log").read_text()
    cfg=read(folder/"config.json")
    prior=read(baseline/'runs'/arm/'config.json')
    assert cfg["device"]==gpu and cfg["lib"].endswith(f"/v4offline/{arm}/src/vmini")
    assert cfg["hashes"]==prior["hashes"] and cfg["lib"]==prior["lib"]
    start=next(x for x in log.splitlines() if x.startswith(f'START {gpu} V3 {level} '))
    uuid=re.search(r'uuid=([a-f0-9-]{36})',start).group(1)
    expected=next(x for x in readcsv(v4.FULL/'manifest.csv') if int(x['gpu'])==gpu)
    assert 'GPU-'+uuid==expected['uuid'] and f'{gpu}, GPU-{uuid},' in log
    assert 'NVIDIA A10' in start and cfg['lib'] in start
    assert f'GPU {gpu} CPU {cores} NUMA 1 ' in log
    assert 'WARMUP OK' in log and f'DONE V3 {level} {g.OUTPUT}' in log
    for line in (ROOT/'model.sha256').read_text().splitlines():
        _,path=line.split()
        assert path+': OK' in log
    hashes=old.frozen(root/f"{arm}.sha256")
    prior_hashes=old.frozen(baseline/f"{arm}.sha256")
    assert hashes==old.frozen(root/f"{arm}.log")
    for path,h in prior_hashes.items():
        if path.startswith('profile4/'):continue
        if path=='dynrun.py':
            h=sha(((RUN if level==80 else HIST)/path).read_bytes())
        assert hashes[path]==h,(arm,path,h,hashes.get(path))
    for k,v in cfg["hashes"].items():
        if Path(k).is_absolute():assert hashes[f"{arm}/src/vmini/{Path(k).name}"]==v
    for k,v in hashes.items():
        if (HIST/k).is_file() and k!='dynrun.py':
            assert sha((HIST/k).read_bytes())==v,(arm,k)
    assert hashes[f"{arm}/src/csrc/attention.cu"]==v4.REF_FREEZE['src3/csrc/attention.cu']
    assert hashes[f"{arm}/src/vmini/pool.py"]==v4.REF_FREEZE['src3/vmini/pool.py']
    assert hashes['quote.so']==v4.REF_FREEZE['quote.so']
    if arm=='base':assert hashes['base/src/vmini/ops.so']==v4.REF_FREEZE['src3/vmini/ops.so']
    else:
        assert 'CPU READY 64 96 ' in log
        assert hashes['fast/src/vmini/cpu.so'] and 'SHA helper affinity 63' in log
    d.update(uuid=uuid,cores=cores,commit=commit,ops_sha=hashes[f"{arm}/src/vmini/ops.so"],
             cpu_so_sha=hashes.get(f"{arm}/src/vmini/cpu.so",""),attention_sha=hashes[f"{arm}/src/csrc/attention.cu"],
             freeze_sha=sha((root/f"{arm}.sha256").read_bytes()),quote_sha=hashes['quote.so'])
    ts=next(x for x in log.splitlines() if re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d[+-]\d\d:\d\d",x))
    tz=datetime.fromisoformat(ts).tzinfo
    manifest=next(r for r in readcsv(RUN/'manifest.csv') if r['arm']==arm)
    assert manifest['source']==commit and manifest['uuid']=='GPU-'+uuid
    assert manifest['cores']==cores and int(manifest['pool_bytes'])==POOL
    assert int(manifest['min_total'])==3840 and int(manifest['usable_pages'])==7270
    orig=v4.RUN
    try:
        v4.RUN=root
        host=v4.monitor(folder,d,tz)
        if (root/'load.csv').exists():
            with (root/'load.csv').open() as fd:
                loads=[float(col.split()[0]) for stamp,col in csv.reader(fd)
                       if d['start']<=int(stamp)<=d['end']]
            if loads:
                host.update(n_load=len(loads),mean_load1=sum(loads)/len(loads),peak_load1=max(loads))
        return host
    finally:
        v4.RUN=orig


def check(folder,ref):
    arm=folder.name
    stats=ref['stats']
    level=stats['floor_mean']
    cfg,r=read(folder/'config.json'),read(folder/'result.json')
    assert all(r[k]==v for k,v in cfg.items())
    for k,v in dict(arm='V3',slots=level,upper=128,physical=stats['usable_pages']+1,
                    initial=3815,limit=32,budget=1024,context=31584,pool_bytes=POOL,scale_bytes=g.SCALE,allocator=CAP).items():
        assert r[k]==v,(folder,k,r[k],v)
    assert math.isclose(g.OUTPUT/r['seconds'],r['tps']) and 0<r['peak_alloc']<=r['peak_reserved']<=CAP
    assert r['completed']==64 and r['output']==g.OUTPUT and not r['mismatch']
    for k in ('steps','loans','returns','peak_borrowed','quote_calls','preemptions','recomputed','min_mean_slots'):
        assert r[k]==stats[k],(arm,k,stats[k],r[k])
    assert r['peak_pages']==stats['peak_logical'] and r['actual_peak_pages']==stats['peak_used']
    elapsed=[];clock=0;lo=128;hi=misses=resident_sum=0;peak=6144;tsum=0.
    counter=Counter(); signatures=hashlib.sha256()
    for i,(row,step) in enumerate(zip(readcsv(folder/'steps.csv'),ref['steps'],strict=True)):
        info=(row['phase'],*[int(row[k]) for k in ('batch','rows','emitted','logical','preemptions','recomputed')])
        assert int(row['step'])==i and info==step[:7],(arm,i,info,step[:7])
        used,res,low,high,miss=[int(row[k]) for k in ('used','resident','low','high','misses')]
        debt=(max(0,used-3814)*2+2)//3
        assert used==step[7] and res==6144-debt and 128*48>=res>=48*level
        spare=2*(3814-used)+debt*3
        assert spare>=0 and (not debt or spare<3) and (res*3+used*2+spare+2)*UNIT+g.SCALE==POOL
        assert 1<=low<=high<=128 and 47*low+high<=res<=low+47*high
        assert 0<=miss<=min(6144,step[2]*8*48)
        if res<peak:
            peak=res;bounds=low,high
        lo=min(lo,low);hi=max(hi,high)
        misses+=miss;resident_sum+=res
        dt=float(row['seconds']);clock+=dt;elapsed.append(float(row['elapsed']))
        assert dt>0 and math.isclose(clock,elapsed[-1],abs_tol=1e-5)
        tsum+=res*dt
        for key in ('single' if step[1]==step[2] else 'multi',step[0], 'below96' if res<4608 else 'at_or_above96'):
            counter[key+'_steps']+=1
            counter[key+'_seconds']+=dt
            counter[key+'_misses']+=miss
            counter[key+'_emitted']+=step[3]
        counter['floor_steps']+=int(res==level*48)
        counter['miss_steps']+=int(miss>0)
        signatures.update(f'{used},{res},{low},{high},{miss}\n'.encode())
    for k in ('below96','at_or_above96','mixed','decode','prefill','single','multi'):
        for suffix in ('steps','misses','seconds','emitted'):
            counter.setdefault(k+'_'+suffix,0)
    assert clock<=r['seconds']+1e-5
    assert (r['min_slots'],r['max_slots'],r['misses'])==(lo,hi,misses)
    assert peak==stats['min_resident'] and len(r['peak_slots'])==48 and sum(r['peak_slots'])==peak
    assert (min(r['peak_slots']),max(r['peak_slots']))==bounds
    assert counter['floor_steps']==stats['floor_steps'] and counter['below96_steps']==stats['below96_steps']
    reqs=g.tokens(folder,read(folder/'answers.json'),elapsed,r['seconds'],ref)
    for q in (90,95):
        for key in ('ttft','completion'):
            assert math.isclose(g.pct([x[key] for x in reqs],q),r[f'p{q}_{key}'],abs_tol=1e-6)
    d={k:v for k,v in r.items() if k not in ('mismatch','hashes')}
    d.update(name=arm,run=str(folder.relative_to(ROOT)),end=r['start']+r['seconds'],mean_slots=resident_sum/(48*r['steps']),
             min_resident=peak,peak_mean_floor=peak/48,time_mean_slots=tsum/clock/48,
             peak_resident=6144,max_extra_pages=stats['peak_used']-6118,mean_batch=ref['nrows']/r['steps'],
             mean_miss_per_step=misses/r['steps'],misses_per_output=misses/g.OUTPUT,
             reserved_GiB=r['peak_reserved']/2**30,forward_tokens=stats['forward_tokens'],
             schedule_match=True,matches_gold=True,**counter)
    # Misses are counted once per activated expert per layer per step.
    # The production driver saves no count of distinct active experts or heat vectors.
    # Neither TOP_K * rows nor slots is the appropriate hit-rate denominator.
    d.update(hit_rate='',hit_rate_denominator='not recorded',heat_vectors='not recorded')
    v4.verify_extras(d)
    if arm=='fast':
        assert d['fused']+d['explicit']==d['refills']
        assert d['cpu_first']==64 and d['cpu_smt_offset']==96 and d['cpu_route_limit']==12
        assert d['cpu_routes']==d['cpu_experts'] and 0<=d['cpu_split_calls']<=d['cpu_eligible_calls']<=48*d['steps']
        assert d['cpu_split_calls']<=d['cpu_routes']<=12*d['cpu_split_calls']
    d['refills_per_output']=d['refills']/g.OUTPUT
    h=provenance(folder,d)
    hashes,raw,rows=old.check_order_and_rows(folder,ref)
    bits=dict(rows_bin_sha=sha(raw),logits_csv_sha=sha((folder/'logits.csv').read_bytes()),
              logit_rows=ref['nrows'],all_rows_fp16=ref['nrows']*g.VOCAB)
    v4.enrich(d,reqs,bits,rows,h)
    d['order_sha256']=g.digest([x[8] for x in ref['steps']])
    return d,reqs,rows,h,hashes


def pair(a,b,reason):
    matched=a['slots']==b['slots']
    same_gpu=a['uuid']==b['uuid']
    if matched:
        assert a['rows_bin_sha']==b['rows_bin_sha'] and a['logits_csv_sha']==b['logits_csv_sha']
    else:
        assert same_gpu and a['cores']==b['cores'] and a['ops_sha']==b['ops_sha'] and a['cpu_so_sha']==b['cpu_so_sha']
        assert a['end']<=b['start']
    assert a['emitted_logits_digest']==b['emitted_logits_digest']
    out=dict(reason=reason,before=a['run'],after=b['run'],same_gpu=same_gpu,same_affinity=a['cores']==b['cores'],
             same_schedule=matched,emitted_rows_equal=True)
    for k in METRICS:
        if k not in a or k not in b: continue
        out.update({k+'_before':a[k], k+'_after':b[k], k+'_delta':b[k]-a[k],
                    k+'_pct':100*(b[k]/a[k]-1) if a[k] else ''})
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--write',action='store_true')
    p.add_argument('--history-only',action='store_true')
    p.add_argument('--partial',action='store_true')
    p.add_argument('--prefix',action='store_true')
    a=p.parse_args()
    source_check()
    refs={floor:replay(floor) for floor in (96,80)}
    stats=[v['stats'] for v in refs.values()]
    for floor in (83,84):
        stats.append(replay(floor)['stats'])
    assert stats[2]['schedule_sha256']==stats[1]['schedule_sha256']
    for st in stats:print('CPU-only',st,flush=True)
    results={};users=[];hosts=[];rows=[];changes=[]
    for level,root in [(96,None),(80,RUN)]:
        for name,(oldroot,*_) in ARMS.items():
            folder=(root if level==80 else oldroot)/'runs'/name
            if a.history_only and level==80:continue
            if level==80 and a.prefix:
                if not (folder/'rows.bin').exists():continue
                h,raw,covered=old.check_order_and_rows(folder,refs[80],True)
                row=old.compare('96/'+name,'80/'+name,results[96,name][2],covered,True)
                print('PREFIX',name,'ordered steps',len(h),'aligned emitted rows',row['aligned'])
                continue
            if level==80 and a.partial and not (folder/'result.json').exists():continue
            d,reqs,aligned,host,hashes=check(folder,refs[level])
            results[level,name]=(d,reqs,aligned,hashes)
            users.extend(dict(x,floor=level) for x in reqs);hosts.append(host)
            print(level,name,d['seconds'],d['tps'],d['p90_ttft'],d['p90_completion'],d['misses'],d['refills'])
            if level==80:
                oldr=results[96,name]
                rows.append(old.compare('96/'+name,'80/'+name,oldr[2],aligned))
                changes.append(pair(oldr[0],d,'same card, 96 to 80'))
                print('delta',name,changes[-1]['tps_pct'],changes[-1]['p90_ttft_pct'],changes[-1]['p90_completion_pct'])
        if (level,'base') in results and (level,'fast') in results:
            x,y=results[level,'base'],results[level,'fast']
            rows.append(old.compare(str(level)+'/base',str(level)+'/fast',x[2],y[2]))
            for j,(lhs,rhs) in enumerate(zip(x[3],y[3],strict=True)):
                assert lhs==rhs,(level,'first step digest mismatch',j)
            changes.append(pair(x[0],y[0],'same floor, different cards'))
    if not(a.history_only or a.partial or a.prefix):assert len(results)==4
    if a.write and not a.prefix:
        tag='history_' if a.history_only else 'partial_' if a.partial else ''
        for fn,records in [('cpu',stats),('verified',[x[0] for x in results.values()]),('requests',users),
                           ('host',hosts),('rows',rows),('pairs',changes)]:
            write(tag+fn+'.csv',records)
        write('boundary_cpu.csv',[st for st in stats if st['floor_mean'] in (80,83,84)])
    print('PASS',len(results),'runs,',len(rows),'output-row comparisons')

if __name__=='__main__': main()

"""Offline MATH64 full96 audit. Python >=3.10. No CUDA, SSH or model required.

From full96, run python3 -B audit/check.py --history-only for a CPU reference,
--prefix to validate the files still being produced, --partial --write to
verify completed arms only, or --write for all four matched comparisons.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
from array import array
from collections import Counter
from datetime import datetime
from pathlib import Path
import re
from statistics import mean, median
import sys

if not __debug__:
    raise SystemExit("This audit requires assertions; do not use -O")
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
FULL = HERE.parent
ROOT = FULL.parent
BASE = ROOT / 'gqa96'
spec = importlib.util.spec_from_file_location('gqa96_measurement', BASE/'audit/check.py')
gqa = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gqa)
# Use the original frozen scheduler, inputs, calibration and displayed clock boundaries.
load, sha, digest, readcsv = gqa.load, gqa.sha, gqa.digest, gqa.readcsv
GPU, GOLD, N, COLS = gqa.GPU, gqa.GOLD, gqa.OUTPUT, gqa.VOCAB
EXTRA = 1840
PAGE = 16*4*128*2*2*48
UNIT = PAGE//2
POOL = gqa.POOL + PAGE*EXTRA
CAP = 22160*2**20
assert POOL == 20948975616 and UNIT == 768*1024
# steps, rows of logits, forward tokens, preemptions, recomputation
EXPECT = {3815:(35281,348425,568676,202,214462),
          6119:(23597,348081,387088,20,32874)}
METRICS = gqa.METRICS + ['steps','single_steps','multi_steps','single_seconds','multi_seconds',
                         'min_slots','max_slots','forward_tokens','floor_steps','reserved_GiB',
                         'sampled_peak_MiB','median_sm_MHz']


def save(file,records):
    if not records:
        return
    with (HERE/file).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=dict.fromkeys(k for d in records for k in d))
        w.writeheader()
        w.writerows(records)


def replay(physical):
    """Use gold tokens to reconstruct arrivals, ordered step identity, output rows and KV debt."""
    sched=gqa.schedule.make(physical)
    bm=sched.block_manager
    seqs=gqa.schedule.add(sched,gqa.REQUESTS)
    assert bm.capacity==physical-1
    rows={q.request_id:array('I') for q in seqs}
    steps=[]; first={}; end={}; nrows=0
    nloans=returns=debt=quotes=0
    def borrowed(pages):
        return (2*max(0,pages-3814)+2)//3
    while sched.has_unfinished_seqs():
        i=len(steps)
        batch=sched.schedule()
        logical=bm.capacity-bm.get_num_free_blocks()
        current={q.request_id:q.num_computed_tokens for q in sched.running}
        previous=sum((v+15)//16 for v in current.values())
        ids=[];offsets=[];ntok=0;chosen={}
        for j,(item,q) in enumerate(zip(batch.items,batch.scheduled_seqs,strict=True)):
            rid=q.request_id
            assert item.request_id==rid and current[rid]==item.position_start
            ids.append(rid)
            offsets.append(item.position_start)
            current[rid]=item.seqlen_k
            ntok+=item.seqlen_q
            if not item.is_prompt or item.is_last_prompt_chunk:
                k=len(q.output_token_ids)
                assert len(rows[rid])==k and item.seqlen_k==len(q.prompt_token_ids)+k
                rows[rid].append(nrows+j)
                chosen[rid]=GOLD[rid]['tokens'][k]
                first.setdefault(rid,i)
        used=sum((v+15)//16 for v in current.values())
        assert 0<=previous<=used<=logical<physical and used
        old=borrowed(previous)
        assert old<=debt
        returns+=debt-old
        debt=borrowed(used)
        nloans+=debt-old
        quotes+=int(debt>old and previous>0)
        phase=('mixed' if any(not it.is_prompt for it in batch.items) else 'prefill') if batch.prompt_run else 'decode'
        for q in sched.process_outputs(batch,chosen):
            if q.finished:end[q.request_id]=i
        steps.append((phase,len(ids),ntok,len(chosen),logical,sched.preemptions,sched.recomputed_tokens,
                      used,digest([ids,offsets]),nrows))
        nrows+=len(ids)
    assert nloans==returns+debt
    assert bm.capacity==bm.get_num_free_blocks()
    assert sum(len(r) for r in rows.values())==N==len({i for r in rows.values() for i in r})
    assert (len(steps),nrows,sum(x[2] for x in steps),sched.preemptions,sched.recomputed_tokens)==EXPECT[physical]
    assert len(first)==len(end)==len(seqs)==64
    for q in seqs:
        assert q.finished and q.output_token_ids==GOLD[q.request_id]['tokens']
    return dict(rows=rows,steps=steps,nrows=nrows,first=first,end=end,loans=nloans,quotes=quotes)


def frozen(p):
    return {name:digest for digest,name in re.findall(r'^([0-9a-f]{64})  (\S+)$',p.read_text(),re.M)}


def source_check():
    # Only the size and the two capacity assertions may differ in the timed code.
    assert (FULL/'runner.py').read_bytes()==(BASE/'runner.py').read_bytes()
    assert (FULL/'capture.py').read_bytes()==(BASE/'capture.py').read_bytes()
    expected=(BASE/'schedule.py').read_text().replace('POOL=18054905856\nALLOC=20608712704\nPAGE=1572864',
        f'PAGE=1572864\nEXTRA_PAGES={EXTRA}\nPOOL=18054905856 + EXTRA_PAGES*PAGE\nALLOC={CAP//2**20}*1048576').replace('1975+72','1975+EXTRA_PAGES+72')
    assert (FULL/'schedule.py').read_text()==expected
    expected=(BASE/'dynrun.py').read_text().replace('from dynamic import','from schedule import physical\nfrom dynamic import').replace('p.capacity==4278','p.capacity==physical(minimum)-1').replace('p.used<=4278','p.used<=p.capacity')
    assert (FULL/'dynrun.py').read_text()==expected


def verify_source(folder,arm,baseline):
    cfg=load(folder/'config.json')
    log=FULL/(folder.name+'.log')
    text=log.read_text()
    gpu=GPU[arm]; uuid=baseline['uuid']; core=baseline['cores']
    assert f'GPU {gpu} CPU {core} NUMA {gpu//2} ' in text
    line=next(l for l in text.splitlines() if l.startswith(f'START {gpu} {arm} '))
    assert f'uuid={uuid}' in line and 'NVIDIA A10' in line and 'WARMUP OK' in text
    assert f'{gpu}, GPU-{uuid},' in text and cfg['lib'] in line
    assert cfg['lib'].endswith(f'/full96/src{arm[-1]}/vmini')
    stamp=next(x for x in text.splitlines() if re.fullmatch(r'\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d[+-]\d\d:\d\d',x))
    manifest=next(x for x in readcsv(FULL/'manifest.csv') if x['arm']==folder.name)
    assert int(manifest['gpu'])==gpu and manifest['uuid']=='GPU-'+uuid
    assert manifest['source'].startswith(gqa.COMMITS[arm]) and int(manifest['budget_bytes'])==POOL
    assert int(manifest['slots_floor_total'])==(6144 if arm=='V0' else 4608)
    for h,path in (x.split() for x in (ROOT/'model.sha256').read_text().splitlines()):
        assert path+': OK' in (FULL/'prepare.log').read_text()
    old=frozen(BASE/'freeze.sha256');new=frozen(FULL/'freeze.sha256')
    assert new==frozen(log) and old.keys()==new.keys()
    assert {key for key in old if new[key]!=old[key]}=={'schedule.py','dynrun.py'}
    for rel in ['runner.py','schedule.py','capture.py','bpool.py','dynamic.py','dynrun.py']:
        assert new[rel]==sha((FULL/rel).read_bytes()),(arm,rel)
    prior=load(BASE/'runs'/folder.name/'config.json')
    assert len(cfg['hashes'])==len(prior['hashes'])
    for path,h in cfg['hashes'].items():
        if path.startswith('/'):
            assert Path(path).parent==Path(cfg['lib'])
            assert new[f'src{arm[-1]}/vmini/{Path(path).name}']==h
            assert prior['hashes'][str(Path(prior['lib'])/Path(path).name)]==h
        else:
            assert h==new.get(path,prior['hashes'][path])
    return datetime.fromisoformat(stamp).tzinfo


def monitor(folder,info,tz):
    report=gqa.host(folder,info,tz)
    assert report and report['samples']>0
    if folder.parent.parent==FULL:
        free=[];total=[];reserved=[];available=[];residual=[]
        with (FULL/'monitor.csv').open() as f:
            for sample in csv.reader(f,skipinitialspace=True):
                if len(sample)<11 or sample[1]!=str(info['device']):continue
                t=datetime.strptime(sample[0],'%Y/%m/%d %H:%M:%S.%f').replace(tzinfo=tz).timestamp()
                if not info['start']<=t<=info['end']: continue
                fr,tot,rs=map(int,sample[8:11])
                used=int(sample[3])
                assert fr>=0 and rs>=0 and tot>0 and abs(tot-fr-rs-used)<=3
                free.append(fr);total.append(tot);reserved.append(rs)
                available.append(100*used/(tot-rs));residual.append(100*used/tot)
        assert len(free)==report['samples'] and len(set(total))==1
        report.update(min_sampled_free_MiB=min(free),total_MiB=total[0],max_device_reserved_MiB=max(reserved),
                      sampled_peak_of_allocatable_pct=max(available),sampled_peak_of_total_pct=max(residual))
    return report


def check_order_and_rows(folder,ref,partial=False):
    hashes=[]
    with (folder/'logits.csv').open() as f:
        for i,x in enumerate(csv.DictReader(f)):
            if partial and len(x.get('logits_sha256') or '')!=64:break
            step=ref['steps'][i]
            assert (int(x['step']),int(x['rows']),int(x['cols']),x['dtype'],x['order_sha256'])==(i,step[1],COLS,'float16',step[8]),(folder,i,'order')
            assert re.fullmatch('[0-9a-f]{64}',x['logits_sha256'])
            hashes.append(x['logits_sha256'])
    raw=(folder/'rows.bin').read_bytes()
    if not partial:
        assert len(raw)==ref['nrows']*32 and len(hashes)==len(ref['steps'])
    limit=min(len(raw)//32,sum(x[1] for x in ref['steps'][:len(hashes)]))
    for i,step in enumerate(ref['steps'][:len(hashes)]):
        j=step[9]
        if step[1]==1 and j<limit:
            assert raw[j*32:j*32+32].hex()==hashes[i],(folder,i,'one-row logits')
    rows={rid:b''.join(raw[j*32:j*32+32] for j in ix if j<limit) for rid,ix in ref['rows'].items()}
    return hashes,raw,rows


def compare(anchor,arm,left,right,partial=False):
    aligned=wrong=0;first=''
    for rid in GOLD:
        prior=left[rid];new=right[rid]
        if not partial: assert len(prior)==len(new)==32*len(GOLD[rid]['tokens'])
        assert len(new)%32==0 and len(new)<=len(prior)
        aligned+=len(new)//32
        if prior[:len(new)]==new: continue
        bad=[i for i in range(0,len(new),32) if new[i:i+32]!=prior[i:i+32]]
        if not first:
            i=bad[0];first=f'{rid} generated index {i//32} (0-based): {prior[i:i+32].hex()} vs {new[i:i+32].hex()}'
        wrong+=len(bad)
    assert not first,(anchor,arm,first)
    assert partial or aligned==N
    return dict(anchor=anchor,arm=arm,aligned=aligned,fp16_elements=aligned*COLS,
                emitted_rows_different=wrong,first_difference=first)


def check_new(folder,arm,ref,baseline):
    dynamic=arm in ('V2','V3')
    physical=3815 if arm=='V0' else 6119
    upper=96 if arm=='V1' else 128
    base=6118 if arm=='V1' else 3814
    assert 48*upper*3*UNIT+(base+1)*PAGE+gqa.SCALE==POOL
    cfg=load(folder/'config.json'); r=load(folder/'result.json')
    assert all(r[k]==v for k,v in cfg.items())
    for k,v in dict(device=GPU[arm],arm=arm,slots=(128 if arm=='V0' else 96),upper=upper,physical=physical,
                    initial=base+1,budget=1024,context=31584,limit=32,allocator=CAP,pool_bytes=POOL,scale_bytes=gqa.SCALE).items():
        assert cfg[k]==v,(folder,k,cfg[k],v)
    assert 0<r['peak_alloc']<=r['peak_reserved']<=CAP
    assert len(ref['steps'])==r['steps'] and r['completed']==64 and r['output']==N and not r['mismatch']
    assert math.isclose(N/r['seconds'],r['tps'])
    tz=verify_source(folder,arm,baseline)
    elapsed=[]; peak=peak_debt=misses=residents=0
    clock=0;low=129;high=0;single=Counter();sig=hashlib.sha256()
    with (folder/'steps.csv').open() as f:
        for i,(x,step) in enumerate(zip(csv.DictReader(f),ref['steps'],strict=True)):
            actual=(x['phase'],*[int(x[k]) for k in ('batch','rows','emitted','logical','preemptions','recomputed')])
            assert int(x['step'])==i and actual==step[:7],(folder,i,'shape')
            used,res,lo,hi,miss=[int(x[k]) for k in ('used','resident','low','high','misses')]
            assert used==(step[7] if dynamic else step[4]),(folder,i,'KV usage')
            loans=(2*max(0,used-base)+2)//3
            assert 0<=loans<=1536 and res==upper*48-loans and res>=4608
            assert 1<=lo<=hi<=upper and lo*47+hi<=res<=hi*47+lo
            if arm!='V3':assert (lo,hi)==(res//48,(res+47)//48)
            spare=(base-used)*2+3*loans
            assert spare>=0 and (not loans or spare<3)
            assert (res*3+used*2+spare+2)*UNIT+gqa.SCALE==POOL
            assert 0<=miss<=6144 and (arm!='V0' or miss==0)
            if loans>peak_debt:
                peak_debt=loans; bounds=(lo,hi)
            misses+=miss;residents+=res;low=min(low,lo);high=max(high,hi);peak=max(peak,used)
            sig.update(f'{used},{res},{lo},{hi},{miss}\n'.encode())
            dt=float(x['seconds']);clock+=dt;elapsed.append(float(x['elapsed']))
            assert dt>0 and math.isclose(clock,elapsed[-1],abs_tol=1e-5)
            mode='single' if step[1]==step[2] else 'multi'
            single[mode+'_seconds']+=dt;single[mode+'_steps']+=1
            single['floor_steps']+=int(res==4608)
    assert clock<=r['seconds']+1e-5
    assert peak==r['actual_peak_pages']==r['peak_pages']==physical-1
    assert (low,high,misses)==(r['min_slots'],r['max_slots'],r['misses'])
    assert r['min_mean_slots']==upper-peak_debt/48
    assert (r['preemptions'],r['recomputed'])==ref['steps'][-1][5:7]
    if dynamic:
        assert peak_debt==r['peak_borrowed']==1536 and r['loans']==r['returns']==ref['loans']
        assert r['quote_calls']==(ref['quotes'] if arm=='V3' else 0)
        slots=r['peak_slots']
        assert len(slots)==48 and sum(slots)==4608 and (min(slots),max(slots))==bounds
    req=gqa.tokens(folder,load(folder/'answers.json'),elapsed,r['seconds'],ref)
    for metric in ['ttft','completion']:
        for q in (90,95):
            assert math.isclose(gqa.pct([x[metric] for x in req],q),r[f'p{q}_{metric}'],abs_tol=1e-6)
    hashes,raw,rows=check_order_and_rows(folder,ref)
    for x in req:
        x['emitted_logits_sha256']=sha(rows[x['id']])
    info={k:r.get(k,0) for k in gqa.METRICS}
    info.update(name=folder.name,arm=arm,device=GPU[arm],seconds=r['seconds'],start=r['start'],end=r['start']+r['seconds'],
                steps=r['steps'],output=N,requests=64,mean_slots=residents/48/r['steps'],min_slots=low,max_slots=high,
                peak_borrowed=peak_debt,pool_bytes=POOL,scale_bytes=gqa.SCALE,allocator=CAP,reserved_GiB=r['peak_reserved']/2**30,
                matches_gold=True,schedule_match=True,order_sha_verified=True,logits_digest=digest(hashes),
                logit_rows=ref['nrows'],fp16_values=ref['nrows']*COLS,
                emitted_logits_digest=sha(b''.join(rows.values())),emitted_rows=N,
                rows_bin_sha=sha(raw),ownership_misses_digest=sig.hexdigest(),
                uuid=baseline['uuid'],cores=baseline['cores'],commit=gqa.COMMITS[arm],
                ops_sha=baseline['ops_sha'],runner_sha=baseline['runner_sha'],
                forward_tokens=sum(t[2] for t in ref['steps']),**single)
    return info,req,rows,monitor(folder,info,tz)


def pair(before,after,reason):
    same=before['uuid']==after['uuid']
    if reason=='capacity':
        assert same and before['cores']==after['cores']
        assert before['ops_sha']==after['ops_sha'] and before['runner_sha']==after['runner_sha']
    out=dict(reason=reason,before=('gqa96/' if reason=='capacity' else 'full96/')+before['name'],
             after='full96/'+after['name'],same_gpu=same,rows_equal=before['emitted_logits_digest']==after['emitted_logits_digest'])
    assert out['rows_equal']
    for key in METRICS:
        out[key+'_before']=before[key];out[key+'_after']=after[key]
        out[key+'_delta']=after[key]-before[key]
        out[key+'_pct']=100*(after[key]/before[key]-1) if before[key] else ''
    return out


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--history-only',action='store_true')
    ap.add_argument('--partial',action='store_true')
    ap.add_argument('--prefix',action='store_true')
    ap.add_argument('--write',action='store_true')
    args=ap.parse_args()
    source_check()
    oldrefs={n:gqa.replay(n) for n in (1975,4279)}
    refs={n:replay(n) for n in EXPECT}
    cpu=[]
    for n,ref in [*oldrefs.items(),*refs.items()]:
        steps=ref['steps']
        stats=dict(physical=n,usable=n-1,steps=len(steps),logit_rows=ref['nrows'],
                   forward_tokens=sum(x[2] for x in steps),preemptions=steps[-1][5],recomputed=steps[-1][6],
                   peak_logical=max(x[4] for x in steps),peak_dynamic_used=max(x[7] for x in steps),
                   predicted_loans=ref.get('loans',''),predicted_v3_quotes=ref.get('quotes',''))
        print('CPU',stats,flush=True)
        cpu.append(stats)
    done={};history=[];requests=[];pairs=[];hosts=[];checks=[];rows_by_arm={};anchor=None
    for arm,gpu in GPU.items():
        name=f'g{gpu}-{arm}'
        o=oldrefs[1975 if arm=='V0' else 4279]
        n=refs[3815 if arm=='V0' else 6119]
        old,_,_,prior,profile=gqa.stage(BASE/'runs'/name,arm,o,True)
        old['max_slots']=load(BASE/'runs'/name/'result.json')['max_slots']
        old['forward_tokens']=sum(x[2] for x in o['steps'])
        old['floor_steps']=sum(int(x['resident'])==4608 for x in readcsv(BASE/'runs'/name/'steps.csv'))
        old['sampled_peak_MiB']=profile['sampled_peak_MiB']
        old['median_sm_MHz']=profile['median_sm_MHz']
        if anchor is None:anchor=prior
        else:compare('gqa96/V0','gqa96/'+arm,anchor,prior)
        history.append(old);hosts.append(profile)
        print('baseline',arm,old['seconds'],old['tps'],old['emitted_logits_digest'],flush=True)
        if args.history_only: continue
        folder=FULL/'runs'/name
        if args.prefix:
            if not (folder/'rows.bin').is_file():continue
            hashes,raw,rows=check_order_and_rows(folder,n,True)
            c=compare('gqa96/'+name,'full96/'+name,prior,rows,True)
            print('prefix',arm,'order-checked steps',len(hashes),'aligned logits rows',c['aligned'])
            continue
        if not (folder/'result.json').is_file() and args.partial:continue
        data,req,rows,profile=check_new(folder,arm,n,old)
        data['sampled_peak_MiB']=profile['sampled_peak_MiB']
        data['median_sm_MHz']=profile['median_sm_MHz']
        data['min_sampled_free_MiB']=profile['min_sampled_free_MiB']
        checks.append(compare('gqa96/'+name,'full96/'+name,prior,rows))
        done[arm]=data;requests.extend(req);hosts.append(profile)
        change=pair(old,data,'capacity');pairs.append(change)
        rows_by_arm[arm]=rows
        print('new',arm,*(f"{k}={data[k]:.3f} ({change[k+'_pct']:+.3f}%)" for k in gqa.METRICS[:6]),
              'min free MiB',data['min_sampled_free_MiB'],flush=True)
    if args.history_only or args.prefix:
        if args.write:save('cpu.csv',cpu)
        print('PASS old four arms, aligned baseline and available requested prefixes')
        return
    assert done,'No new arms available'
    if not args.partial:assert set(done)==set(GPU)
    if 'V1' in done:
        for arm in done:
            if arm!='V1':
                checks.append(compare('full96/V1','full96/'+arm,rows_by_arm['V1'],rows_by_arm[arm]))
                pairs.append(pair(done['V1'],done[arm],'vs fixed 96 (different cards)'))
    if 'V2' in done and 'V3' in done:
        pairs.append(pair(done['V2'],done['V3'],'vs rotation (different cards)'))
    for key in ('rows_bin_sha','logits_digest'):
        assert len({d[key] for arm,d in done.items() if arm!='V0'})<=1
    if args.write:
        pre='partial_' if args.partial else ''
        for name,records in [('baseline',history),('verified',list(done.values())),('pairs',pairs),
                             ('rows',checks),('requests',requests),('host',hosts),('cpu',cpu)]:
            save(pre+name+'.csv',records)
    print('PASS',len(done),'new arms,',len(checks),'complete output row checks,',len(hosts),'host summaries')
if __name__=='__main__':main()

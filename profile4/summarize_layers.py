"""Layer-level measurements. The no-copy estimate only subtracts empty fill_slots launches."""
from pathlib import Path
import csv,sys,json,numpy as np
p=Path('runs')/sys.argv[1]
a=np.fromfile(p/'layers.bin',dtype=np.uint32).reshape(-1,48,14)
miss=np.fromfile(p/'layer_miss.i32',dtype=np.int32).reshape(-1,48)
steps=list(csv.DictReader((p/'steps.csv').open()))
names='topk heat choose gather count prefix scatter fill w13 silu w2 restore sum moe_gap'.split()
assert len(steps)==a.shape[0]==miss.shape[0]==len(steps)
totals=list(csv.DictReader((p/'times.csv').open()))
for i,key in enumerate(names):
    x=np.array([int(r[key]) for r in totals])
    assert (x==a[:,:,i].sum(1)).all(),(key,x.sum(),a[:,:,i].sum())
assert all(int(row['misses'])==m for row,m in zip(steps,miss.sum(1)))
with (p/'layer_groups.csv').open('w') as f:
    writer=csv.writer(f)
    writer.writerow(['segment','layers','experts']+[k+'_s' for k in names])
    for tag,mask in [('all',miss>=0),('all_hit',miss==0),('miss',miss>0),('one',miss==1),('two_four',(miss>=2)&(miss<=4)),('five_plus',miss>=5),('zero_with_cpu_check',(miss==0)&(a[:,:,3]>0)),('cpu_active',a[:,:,11]>0)]:
        writer.writerow([tag,int(mask.sum()),int(miss[mask].sum()),*(a[mask].sum(0)/1e9)])
# All V3 explicit refill launches use the same block shape on this trace.
# Condition on # waves by collecting exact launch counts from the GPU events.
if 'base' in p.name:
    counts=np.fromfile(p/'fillcalls.bin',dtype=np.uint8).reshape(-1,48)
    assert counts.shape==miss.shape
    assert np.all(counts.sum(1)==[int(x['fill_calls']) for x in totals])
    raw=a[:,:,7]
    assert np.all(counts[miss>0]>0)
    records=[]
    for wave in np.unique(counts[miss>0]):
        empty=(counts==wave)&(miss==0)
        cold=(counts==wave)&(miss>0)
        assert empty.any()
        seconds=raw[cold].sum()/1e9
        tax=np.median(raw[empty])/1e3
        paid=seconds-tax*int(cold.sum())/1e6
        records.append(dict(launches=int(wave),zero_layers=int(empty.sum()),cold_layers=int(cold.sum()),cold_experts=int(miss[cold].sum()),gross_cold_s=seconds,empty_median_us=tax,net_cold_s=paid,net_per_expert_us=paid*1e6/miss[cold].sum()))
    print('V3 fill counts and net cost',records)
    with (p/'fillcost.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=records[0].keys());w.writeheader();w.writerows(records)
print('PASS',p)

import csv, json, hashlib
from pathlib import Path
def read(p):
    return list(csv.DictReader(open(p)))
d={(v['name'],int(v['slots'])):v for v in read('audit/verified.csv')}
assert len(d)==4
def n(v,k):return float(v[k])
def delta(a,b,k):return (n(b,k)/n(a,k)-1)*100
def arr(a,b,key):return f"{n(a,key):,.2f} → {n(b,key):,.2f}"
with open('results.md','w') as f:
 def emit(msg):print(msg,file=f)
 def table(*fields):emit('| '+' | '.join(map(str,fields))+' |')
 emit("""# 2026-12-23 · MATH64 动态专家槽全局下限 96 → 80

48 层从 6,144 槽起步。全局至少保留 3,840 槽，每层独立选槽。MoE 与 KV 共用 20,948,975,616 字节（19.510 GiB），显存预算不变。基础可用 KV 3,814 页，专家槽每个 2.25 MiB，KV 页每个 1.5 MiB。下限改动允许额外借入 768 槽，最大可用页从 6,118 增至 7,270。

## 正式整批结果

箭头左边为历史同卡 96 槽，右边为本轮 80 槽。原 V3 使用 GPU 2 上次复跑的基线，优化 V4 使用 GPU 3 不带 CUPTI 的基线。每版各跑一次，时间单位为秒。

| 版本 | 耗时 | 输出 tok/s | 同卡吞吐变化 | P90 TTFT | P95 TTFT | P90 完成 |
|---|---:|---:|---:|---:|---:|---:|""")
 for name,label in [('base','V3'),('fast','优化 V4')]:
    a,b=d[name,96],d[name,80]
    table(label,arr(a,b,'seconds'),arr(a,b,'tps'),f"{delta(a,b,'tps'):+.2f}%",arr(a,b,'p90_ttft'),arr(a,b,'p95_ttft'),arr(a,b,'p90_completion'))
 emit("""
## 驻留和工作量

| 版本 / 下限 | 平均每层槽数 | 最低层均 | 单层最低 | KV 峰值页 | 借出峰值 | 抢占 | 重算 token | Miss | 回填 | CPU 路由 | 只读穿 | 整卡峰值 MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|""")
 for name,label in [('base','V3'),('fast','V4')]:
    for floor in (96,80):
        x=d[name,floor]
        table(f'{label} / {floor}',f"{n(x,'mean_slots'):.2f}",f"{n(x,'peak_mean_floor'):.2f}",*[f"{int(x[k] or 0):,}" for k in ('min_slots','actual_peak_pages','peak_borrowed','preemptions','recomputed','misses','refills','cpu_routes','bypass','sampled_peak_MiB')])
 emit("""
平均每层槽数按调度步等权。Miss 对同一步、同一层、同一专家只计一次。没有记录所有去重激活专家总数，无法精确计算命中率。设备峰值为每 5 秒的 NVML 采样。无 CUPTI 计时含每步输出层拷回和异步哈希，不含加载、预热和 CPU 预打包。

两版都用到 7,028 页，超过原最大能力 910 页（14,560 个 token 位置），比本轮容量少 242 页。峰值借出 2,143 槽，保留 4,001 槽，层均 83.35。只有 1,415 步低于原层均 96 下限，未真正降到 80。相较 96 槽，前向 token 总量从 387,088 降到 354,214，调度步数从 23,597 降到 22,779。对相同历史输出只做 CPU 调度重放，层均 83 时容量 7,054 页且零抢占，84 时 6,982 页且 1 次抢占、1,436 个重算 token。仅适用于这条轨迹。

### 两版差异集中在哪里

80 下限下，实际层均低于 96 的 1,415 步占全程步数 6.21%。V3 在这些步上发生 133,198 次 miss，V4 为 120,923 次，各占总 miss 的约 56%。两版累计用时 84.352 和 81.426 秒，V4 少用约 2.93 秒。其余 21,364 步累计 924.035 和 924.025 秒。分段跨卡比值只用于定位差异，未锁频且每版只跑一次。

## V3 显式回填增量估计

同发射次数下，用缺失层的填槽核时间减去空发射中位数乘调用次数。统计口径与前轮 profile4 相同。含额外剖析开销的运行单独报告。不同卡、不同并发和 miss 分布，不能用两次的耗时差直接归因于策略。

| 下限 | GPU | Miss | 有缺失层的填槽核 s | 净增量估计 s | 每个 Miss µs | 占剖析整批 |
|---|---:|---:|---:|---:|---:|---:|""")
 for floor,gpu,p in [(96,2,'../profile4/runs/trace2base'),(96,3,'../profile4/runs/trace3base'),(80,1,'runs/trace1base')]:
    rows=read(p+'/fillcost.csv')
    r=json.load(open(p+'/result.json'))
    count=sum(int(x['cold_experts']) for x in rows)
    gross=sum(n(x,'gross_cold_s') for x in rows)
    net=sum(n(x,'net_cold_s') for x in rows)
    assert count==r['misses']==int(d['base',floor]['misses'])
    table(floor,gpu,f'{count:,}',f'{gross:.3f}',f'{net:.3f}',f'{net*1e6/count:.2f}',f"{100*net/r['seconds']:.2f}%")
 emit("""
V3 的 miss 增加 44.64%，回填净增量估算多约 7.27 秒，实际墙钟仍少 27.90 秒。V4 的 miss 增加 45.39%，但整批少 32.26 秒。其中单查询步合计少 20.19 秒，其他步合计少 12.07 秒。调度与批次改变，以上为分组总时长变化。

CUPTI 在 GPU 1 记录 25,222,461 个活动，无丢失。初次归层在第 13416、15861、19934、21664 步发现部分 MoE 事件的时间戳早于同流 top-k，原脚本未将这些事件分入层统计。重新按同流下一个归约确定所属层，保持原时间戳不变，并核对所有分项及回填发射数加总。独立剖析与 GPU 2 正式 V3 的 logits.csv 和 rows.bin 完全相同。[原日志](trace1base.log) · [重新归层和校验](reduce.log)

## 复核

保持相同模型、离线零时提交、64 个请求、自然 EOS、32 并发、1,024 token 混合预填、原 FIFO、GQA、交错 KV 和分流规则。V3 仍由 full96 驱动提供非均匀选层。V4 对应独立候选 9662fe3，使用 NUMA 1 的 32 个物理核和 SMT。两版分属不同 A10，主机负载及运行频率会波动，不以一次跨卡对比判断稳定排名。

CPU 调度重放按请求 ID 与生成序号匹配每个真实输出位置。四臂均核对 64 条完整 token、finish、stop 与 348,029 行输出层 FP16 原始字节摘要。不同下限会改变组批，不能逐步直接比较。80 下限两臂还核对每一步完整 logits 摘要。

[审核结果](audit/verified.csv) · [逐请求](audit/requests.csv) · [位摘要](audit/rows.csv) · [配对变化](audit/pairs.csv) · [调度重放](audit/boundary_cpu.csv) · [主机负载](audit/host.csv) · [GPU 1 回填](runs/trace1base/fillcost.csv) · [原始记录](runs/)

在本目录执行 `python3 -B audit/check.py --write` 和 `python3 report.py` 可复算。A10 原始目录为 /data/wong/vmini-bench/versions/mathlive3/v4offline/floor80。执行入口为 `bash start.sh base fast` 及 `bash profile.sh`，复跑须另建输出位置并更新路径。仅实验脚本调整下限，推理分支和默认配置未改动。
""")

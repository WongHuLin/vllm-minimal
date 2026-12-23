"""Render after running python3 -B audit/check.py --write."""
import csv
from pathlib import Path
def read(name):
    with open(f'audit/{name}.csv') as f:
        return {x['arm']:x for x in csv.DictReader(f)}
new=read('verified')
old=read('baseline')
assert len(new)==4
v=sorted(new)
def val(a,k):return float(a[k])
def pct(a,b,k):return 100*(val(b,k)/val(a,k)-1)
def show(a,b,k):return f"{val(a,k):,.2f} → {val(b,k):,.2f}"
with open('results.md','w') as f:
    def emit(s):print(s,file=f)
    emit("""# 2026-12-23 · MATH64 扩大 MoE–KV 共享池

四张 A10 分别复跑上一轮相同版本、相同卡号的完整轨迹。共享池从 16.815 GiB 增至 19.510 GiB（20,948,975,616 字节），新增 1,840 个 1.5 MiB 页，合计 2,760 MiB 或 29,440 个 token 位置。保留原版的 1 页占位。V0 全驻留 128，V1 固定 96，V2 轮转和 V3 非均匀选层从 128 起步，全局至少 4,608 槽。V0 和动态池起始可用 3,814 页，V1–V3 最多可用 6,118 页。

## 同卡比较

箭头左边是 [上轮 GQA](../gqa96/results.md)，右边是本轮。每卡各一次，64 条请求同时到达，自然 EOS 排空。时延单位为秒，均从共同到达时刻计算。

| 版本 / GPU | 整批耗时 | tok/s | 吞吐变化 | P90 TTFT | P95 TTFT | P90 完成 |
|---|---:|---:|---:|---:|---:|---:|""")
    for i in v:
        a,b=old[i],new[i]
        emit(f"| {i} / {b['device']} | {show(a,b,'seconds')} | {show(a,b,'tps')} | {pct(a,b,'tps'):+.2f}% | {show(a,b,'p90_ttft')} | {show(a,b,'p95_ttft')} | {show(a,b,'p90_completion')} |")
    emit("""
## 显存和工作量

每卡总显存 23,028 MiB，驱动保留约 526 MiB，任务启动前可用 22,494 MiB。上轮最大采样占用 19,646 MiB，按约 100 MiB 额外余量选本轮公共预算。Torch 分配器上限 22,160 MiB，额外的 CUDA 上下文等计入设备采样。以下设备读数每 5 秒采集，不代表瞬时峰值。

| 版本 | NVML 峰值 MiB | 最小空闲 MiB | Torch 峰值 reserved GiB | KV 峰值页 | 抢占 | 重算 token | 调度步数 | 专家回填 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|""")
    for i in v:
        a,b=old[i],new[i]
        emit(f"| {i} | {b['sampled_peak_MiB']} | {b['min_sampled_free_MiB']} | {float(b['reserved_GiB']):.3f} | "+' | '.join(f"{int(a[k]):,} → {int(b[k]):,}" for k in ('actual_peak_pages','preemptions','recomputed','steps','misses'))+' |')
    emit("""
V2、V3 平均每层驻留槽数从 112.02 升至 115.35（按调度步等权），借出量与归还量分别从 20,938 降到 12,450 槽。达到全局下限的步数从 398 减至 23。两版都曾借满 1,536 槽。V3 的单层最低为 76 槽。V1–V3 的前向 token 总量从 556,646 降至 387,088。整批生成量相同，少做重算并减少调度步数是重要变化。

## 可比性和核验

V0 1fa7739、V1 d10932b、V2/V3 2a9a30e。实验驱动分支 exp/full96/kv1840，基线 e305085，扩容提交 e01d06b。相同的 GQA、KV 交错、GPU 常驻 scale、模型、混合分块预填、32 并发、FIFO、CPU 亲和及逐行摘要采集。原量测驱动提供 V3 的非均匀选层。冻结清单只改变容量参数及相关断言。没有修改推理仓库或默认配置。

四组均按 ID 核对 64 个请求完整 token、finish、stop。使用 CPU 调度重放对齐每个请求的生成序号和 EOS。每臂 348,029 行、每行 151,936 个 FP16 输出层元素的原始字节 SHA-256 与上轮一致。组批变化时不按同一步号比较，未比较所有中间激活。同一容量的 V1–V3 还按步核对组批与 logits。

四卡同时启动、各自独占计时，未锁频。V0 后段另外三臂先结束，GPU 0 随后出现其他负载。V1–V3 测量时 SM 中位频率分别为 1,425、1,410、1,410 MHz，上轮为 1,522.5、1,492.5、1,500 MHz。版本间比较使用不同 GPU，小幅差异不代表稳定排名。整卡预留量根据本机和本轨迹测得，换模型、驱动或预填上限时要重新测量。

[逐项差值](audit/pairs.csv) · [逐请求](audit/requests.csv) · [输出行复核](audit/rows.csv) · [主机负载](audit/host.csv) · [GPU 清单](manifest.csv) · [源文件散列](freeze.sha256) · [原始运行](runs/)

在本目录执行 `python3 -B audit/check.py --write` 与 `python3 report.py` 可重建数据和本表。A10 服务器目录为 `/data/wong/vmini-bench/versions/mathlive3/full96`，复跑请在新目录保留原库与模型散列、复制相同脚本并同步修改其中的输出路径。先运行 `bash prepare.sh` 检查冻结文件，再运行 `bash launch.sh`，各臂以 gpuN.status 标记状态。
""")

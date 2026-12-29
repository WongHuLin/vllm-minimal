# vLLM Minimal · V7 页内 EAGLE-3 与多查询 GQA

单卡 A10，Qwen3-30B-A3B GPTQ v1（对称 INT4、group 128、FP16）。支持固定批次贪心生成和按给定时间到达的在线 FIFO 请求。默认按 KV 缺口借最少的槽，保留可选的计算感知策略。有可用空槽时，CPU 正在计算的专家可以异步回填到 GPU，供下次访问使用。V7 在本次已分配的 KV 页内验证最多 4 个草稿，同一请求的查询共享 KV 读取，宽验证批也可使用 CPU 专家。

## 版本

| 分支 | 这一版解决的问题 |
| --- | --- |
| [V0](https://github.com/WongHuLin/vllm-minimal/tree/codex/V0-minimal) | 全驻留的确定性推理基线 |
| [V1](https://github.com/WongHuLin/vllm-minimal/tree/codex/V1-fixed-offload) | 各层固定相同数量的专家槽，只卸载权重，scale 留在 GPU |
| [V2](https://github.com/WongHuLin/vllm-minimal/tree/codex/V2-dynamic-memory-pool) | 动态互转专家槽与 KV 页，层间轮转、层内 LRU |
| [V3](https://github.com/WongHuLin/vllm-minimal/tree/codex/V3-kv-expert-eviction) | 按存活请求的专家热度跨层选槽，各层驻留量可以不同 |
| [V4](https://github.com/WongHuLin/vllm-minimal/tree/codex/V4-hybrid-expert-cache) | CPU/GPU 异构执行，按专家组分流、校准耗时，支持 GPU 读穿和按需 DMA |
| [V5](https://github.com/WongHuLin/vllm-minimal/tree/codex/V5-compute-aware-offload) | 根据异构计算代价和 KV 需求决定借槽量，增加在线 FIFO 和计算感知准入 |
| [V6](https://github.com/WongHuLin/vllm-minimal/tree/codex/V6-access-triggered-refill) | KV 归还后，利用 CPU 计算窗口将访问到的专家异步填入 GPU 空槽 |
| V7（本分支） | EAGLE-3 页内投机解码与多查询 GQA，复用 V4 的宽批分流 |

## 构建

实测环境为 Linux、Python 3.12、CUDA 12.6、PyTorch 2.13.0+cu126、Triton 3.7.1、safetensors 0.8.0。需要 NumPy、nvcc、CUDA 驱动开发库、宿主 C++ 编译器、Intel oneAPI icpx 2025.1、Git 和 patch。CPU 算子按 Sapphire Rapids 编译，即使运行时关闭 CPU 分流，构建也需要 icpx。准备三份外部源码，放在仓库外。

- [vLLM](https://github.com/vllm-project/vllm/tree/77154ca6116ae34cbfe314beef1016bde9b63989) 的干净 Git 工作树。
- [vLLM FlashAttention](https://github.com/vllm-project/flash-attention/tree/b273a02621d3c94bc747df67204f591b67f38fae) 的 `csrc/flash_attn/src` 头文件目录。
- [CUTLASS](https://github.com/NVIDIA/cutlass) 的 `include` 目录，实测版本 4.5.0。

在仓库根目录运行。构建从固定版本的上游源码中选取需要的模板，只编译本模型使用的算子。切换版本或升级后须重新编译 `vmini/ops.so`、`vmini/cpu.so` 和 `vmini/libcost.so`。运行时无需外部调度器或 vLLM Python 包。

```bash
export CXX=/opt/intel/oneapi/compiler/2025.1/bin/icpx
python build.py "$VLLM_SRC" "$FA2_SRC" "$CUTLASS_INCLUDE"
export MODEL=/path/to/Qwen3-30B-A3B-GPTQ-Int4
CUDA_VISIBLE_DEVICES=0 python test.py
CUDA_VISIBLE_DEVICES=0 python test_hybrid.py
```

## 推理

权重目录需要 `config.json` 和单文件 `model.safetensors`。输入和输出均为按请求排列的 token ID 列表。输出只含新生成的 token，包括触发停止的 EOS。固定批次的预填总计最多 16,384 个 token，同一实例在创建它的 CUDA 流上串行使用。

```python
import os
from vmini import LLM

model = LLM(os.environ["MODEL"])
tokens = model.generate([[785, 6722, 315, 9625, 374]], max_tokens=12)
print(tokens, model.pool.peak_pages, model.moe_stats)
```

本分支默认使用动态池和 V4 缺失处理。`LLM(path)` 等同于 `LLM(path, gpu_expert_slots=128, kv_base_pages=0)`。每层上限为 1–128 个槽。初始 KV 页数可以为 0，若每层仅一个槽则至少需要一页。CPU 锁页内存保存 13.5 GiB 的打包权重，所有 scale 常驻 GPU。

## 在线请求

```python
prompts = [[785, 6722, 315, 9625, 374], [750, 75698, 1445, 982, 257]]
outputs = model.generate_online(prompts, arrivals=[0.0, 0.1], max_tokens=32,
                                policy="compute")
print(outputs, model.online_stats)
```

`arrivals` 为相对在线循环开始的秒数，按非递减顺序排列。省略时全部同时到达。`max_length` 限制每条请求的总长度，默认采用模型上限。`max_tokens=None` 允许生成到 EOS 或总长度上限。单条请求的 KV 超出整池容量时会报错并释放本批资源。

两种策略共用[同一套 FIFO](vmini/scheduler.py)，最多并发 32 条，每步合计最多处理 1,024 行，长提示词分块执行。两者都只在写 KV 时按实际缺口借槽。策略仅给出当步可用的页数，不修改队列顺序、页表或 Attention。

- `policy="physical"` 是默认策略，开放物理可用容量，对应 V5-A。固定批次的 `generate()` 也沿用该借槽规则。
- `policy="compute"` 对应 V5-D，需启用 CPU 专家。它根据当前队列、KV 占用、热度和已完成的测量，分别预测保持容量与满足本次缺口的有效输出速率。已承诺的写入、恢复和必要进展优先。其他情况下，借槽收益低于维持现状时暂缓放行。

[决策逻辑](vmini/policy.py)先模拟 2–10 步，再按已观察的完成率估计距下一次释放的时间。分子只计新增输出，分母计入预填、解码、未完成的重算及预测区间内的计算代价。纯解码时，设两边每步输出为 B₀、B₁，耗时为 T₀、T₁。借槽条件 B₁/T₁ ≥ B₀/T₀ 在 B₀ > 0 时等价于 ΔT/T₀ ≤ ΔB/B₀。该判据是短期预测，无法保证全局吞吐最优或缩短排队时间。

[估价器](csrc/cost.cpp)与实际分流共用[耗时公式](csrc/timing.h)。CPU 和 GPU 可重叠的部分取较晚的完成时间，GPU 一侧只追加未被计算掩盖的 DMA 等待、主存读穿和提交成本。必借时异步校准，其他需要比较的情形并行估价。没有可用的 SMT 同胞时，预测线程会与专家线程共享物理核。

`online_stats` 统计抢占次数及重算 token。计算感知模式另记录必借、双分支比较和暂缓次数。不同的实测耗时可能改变准入决策。

## 页内投机解码

传入 [EAGLE-3 检查点](https://huggingface.co/RedHatAI/Qwen3-30B-A3B-speculator.eagle3/tree/6afc5aa2477b923467fb9a8d906782b984a9a6ba)的目录或文件，仅在 `generate_online` 启用。离线整批省略 `arrivals`。不传 `eagle3` 仍走 V6，固定批次接口 `generate` 保持原样。

```python
import os
from vmini import LLM

model = LLM(os.environ["MODEL"], kv_base_pages=1974, eagle3=os.environ["EAGLE"])
outputs = model.generate_online([[785, 6722, 315, 9625, 374]], max_tokens=128)
stats = model.online_stats
if stats["proposed"]:
    print(stats["accepted"] / stats["proposed"])
```

[草稿模型](vmini/eagle.py)校验权重和共享词嵌入，采集目标模型第 2、24、45 层的输入残差（从 0 起）。每条请求最多保留 512 个位置的草稿 KV。草稿权重、环形缓冲和工作区额外占用整卡显存，均在 MoE–KV 共享池之外。

[验证](vmini/speculative.py)只在纯解码步进行。FIFO 先为真实输入分配 KV。若写入后上下文长度为 C，可验证的草稿数为 4、`(-C) % 16`、剩余生成额度减一和剩余批行数中的最小值。C 为 14 时最多验证 2 个，C 为 16 时只做普通解码。草稿不申请新页，不触发额外借槽。预填、重算和混合步只记录已提交的特征。

逐请求提交与目标贪心结果相符的最长前缀，遇到不符时改用目标 token，全部相符时再发一个目标 token，遇到 EOS 立即停止。被拒绝的位置留在有效长度之外，下次写入覆盖。结束或抢占时释放该请求的草稿状态，恢复时重建。实际计算过的路由都参与缓存与热度更新。

`online_stats` 中 `proposed` 只计实际验证的草稿，`accepted` 计超过每请求每步一个常规输出的新增 token，匹配 EOS 不额外记一次。`verify_steps` 计含草稿的批步，`decode_requests` 计所有纯解码步处理的请求总数，包含页满时的单步解码。

### 目标模型验证

最多 32 个请求、每请求 1–5 行，整批最多 160 行和 1,280 条路由。目标前向以 `wide=True` 调用 V4 的分流器，并在 V6 的回填作用域内合流。草稿模型和普通预填沿用原路径。

[分组 Attention](csrc/attention.cu)把同一 KV 头的 8 个 Q 头与最多 8 个真实查询放入 64 行。第 r 行的真实位置为 `r // 8`。通过 [FA2 编译期补丁](csrc/gqa.patch)直接读写原布局，保留因果边界、K 分块与归约顺序。单查询仍用原 GQA。最大查询长度大于 8 或请求数大于 32 时回退到普通因果路径。

## KV 归还后的专家回填

KV 归还先恢复空槽。已离场请求的热度会从后续排序中移除。V6 让真实访问触发搬运，保持现有借还顺序、GPU 按需回填和 CPU 分流结果。

1. 单查询和多行解码的 [Top-8 路由](csrc/decode.cuh)按完整专家组分流，先保留驻留命中并分配 GPU 本步必需的回填。仅使用仍为空的同层物理槽。CPU 处理的专家按 EMA 降序分配剩余空槽，同分优先多 tile，再按 ID 排序。重复激活只搬一份权重。
2. [独立 CUDA 流](csrc/stage.cuh)在 CPU 算子启动前异步提交 W13 和 W2，从锁页内存复制到已归还的三个 768 KiB 单元。W13 的两个单元可以不相邻。两个投影写完才发布专家 ID。当步沿用 CPU 结果，不重算或重复归约。
3. 同一步内各层拥有独立单元。层循环结束或异常退出时，计算流等待所有已提交的回填，再读状态、归还或重借这些槽。独立调用单层算子时，在层末建立流依赖。无空槽或无 CPU 分流时不追加传输。后台和按需传输共享 PCIe 带宽，异步提交不保证全部时间被掩盖。

`moe_stats["cpu_refills"]` 单列 CPU 触发的回填次数，属于 `cpu_experts` 的子集。当步仍记一次 miss。权重搬运总数为 `dma_refills + cpu_refills`，一次搬运 2.25 MiB，scale 常驻 GPU。仅在后续真实访问命中时才把该次访问计为 hit。

## 专家分流与传输

[Top-8 路由](csrc/moe.cu)按本批中不同的专家 ID 计数。驻留命中留在 GPU，同一专家的重复激活作为一组选择执行设备。CPU 使用预打包 INT4 权重执行 W13、激活和 W2，结果写回原路由位置。最终在 GPU 上按原顺序乘权和归约。

- 单查询解码最多 32 个请求，按位图记录每个专家对应的输入行。普通预填保持原路径，16–32 行混合输入只尝试分流冷的单次激活。
- [多行解码](csrc/decode.cuh)通过 `hybrid_moe(..., wide=True)` 启用。每 256 条路由形成直方图，跨块前缀和给出同一专家内的稳定顺序。最多 32 个请求、288 个输入行、2,304 条路由。超过行数容量或关闭 CPU 时回到 GPU。普通预填不会因为请求多而自动进入宽批路径。
- 两种解码共用[同一套决策](csrc/split.cuh)。候选包含全 GPU 路径。按激活次数、实际分块、EMA、搬运和合流开销，比较 CPU 与 GPU 较晚的完成时间，再考虑放弃回填的预期代价。[耗时反馈](csrc/feedback.cuh)按实测更新 CPU、GPU 计算和主存读穿的系数。可分流量由当前任务和工作区决定，没有每层 24 路的固定限制。
- 对留给 GPU 的缺失专家，按存活请求的 EMA 之和降序匹配空槽和低分未命中槽。每 token 更新一次，半衰期 8 个 token。先使用空槽，再用严格更高分替换低分，同分保留原驻留。留给 GPU 且未换入的专家直接读取锁页主存，不在计算后重复搬运。借槽给 KV 时按 V3 规则选层、层内按 LRU 释放空间。
- W13、W2 每层各发射一次计算 kernel。传输流优先搬运 W13，逐专家和投影发布带代次的就绪标志。计算先消费命中任务，未就绪时等待，单次等待超过 20 ms 改为只读主存。流间事件保护在途的槽，归还 KV 前完成传输。

`cpu_first="auto"` 会在进程允许且与 GPU 同 NUMA 的核中寻找 32 个连续物理核，若有可用的固定偏移 SMT 同胞线程则一并使用。找不到合适核组或不支持所需 AVX-512 指令时，使用 GPU 的 DMA 和只读穿路径。也可指定 `cpu_first=None` 关闭 CPU 分流，或指定首个逻辑 CPU 编号，例如 `cpu_first=16`，要求绑定范围可用。工作线程仅在生成期间存在，结束或异常时恢复调用者的 CPU 亲和性。CPU 分流需要额外约 14.34 GiB 主存保存预打包副本，包含 CPU 计算所需的 scale 副本。GPU 上的 scale 始终保留。成本参数在 A10 与 Xeon Platinum 8488C 上标定，迁移机器后应重新验证。

`model.cpu_team` 返回所选首核和 SMT 偏移，纯 GPU 模式返回 `None`。`model.moe_stats` 读取最近一次生成的累计计数，读取时才同步到主机。每步每层按专家 ID 去重，`misses = cpu_experts + dma_refills + read_only`。一个 CPU 专家可对应多条 `cpu_routes`。

## 计算分块

A10 上按输入行数选择 Marlin 的 M 维分块。少于 512 行使用 16 行分块，512 至 2,047 行使用 32 行分块，从 2,048 行开始使用 48 行分块。稠密投影和专家计算均保持 K 维归约顺序不变。

## 驻留下限的推导

每层至少保留一个**可寻址的槽**。[MoE 内核](csrc/moe.cu)要求 `slots > 0`，计划索引使用 `first / slots`。归还后的槽可以为空，不保证其中已有可命中的权重。

设初始全局槽数为 S₀，初始可用 KV 页数为 P₀。专家槽占三个 768 KiB 单元，一页 KV 占两个单元。U = 3S₀ + 2P₀ 只计可互转的空间，常驻 scale、外部工作区和服务端保留页另计。P 是当前实际需要持有的 KV 页数，单请求每 16 个 token 向上取整。

```text
最大可用 KV 页数    Pmax = floor((U - 3 × 48) / 2)
必须借出的最少槽数  L    = ceil(2 × max(P - P₀, 0) / 3)
可保留的最多槽数    S    = S₀ - L
```

当 0 ≤ P ≤ Pmax 时，借出少于 L 个槽会使可用单元不足。[动态池](vmini/pool.py)允许跨层捐槽和非连续寻址，按上述缺口借出，归还时凑够三个空闲单元就还原一槽。只要仍有未还槽，操作完成后就剩不到三个空闲单元，故 S 达到上界。当 P = Pmax 时只能留 48 槽，其中任何一层再硬保留一个槽都会排除这个可行状态。因此，对当前内核，既要可执行又要保留全部 KV 容量，逐层硬下限只能是 1。

这个边界保证给定 P 时借得最少。它没有保证吞吐最佳、零抢占或首发延迟。若某层激活 a 个不同专家，且在指定时间内 CPU、DMA 和 GPU 读穿合计最多可处理 K 个未命中的完整专家组，那么至少需要 max(1, a − K) 个槽。这个必要条件依赖路由、硬件和时间预算，不能直接把历史平均处理量当作 K。

## 借还规则

- 共享池大小为 `108 MiB × 每层槽数上限 + 1.5 MiB × 初始页数`，不含其他参数和工作区。每个单元为 768 KiB。W13 初次装载时占相邻的两个单元，归还后的两个地址可以不连续。W2 使用一个单元。KV 每 16 个 token 计两个单元，分别供前后 24 层使用。同一请求同一步新增的页按层紧邻排布，单元内先存 K 再存 V。扩容只追加新地址，原页不重排。
- 默认按 KV 实际缺口借出，每层只保留内核寻址必需的一个槽。以每层 128 槽起步，最多借出 6,096 槽，增加 9,144 个 KV 页。显式设置 `min_avg_slots=80` 可恢复全局 3,840 槽下限，允许各层非均匀分配。首次预填轮转借出。后续借槽按存活请求逐专家热度之和、最近激活步和专家 ID 选层，限制每层的执行波次。层内先借空槽，再按 LRU 淘汰。选层的波次约束不高于本次借出后的平均槽数向下取整，因而不会阻止物理可行的借出。超出容量时，reserve 在写入前抛出 ValueError 并保留原池状态。
- 请求结束时直接释放单元，凑齐三个就逆序归还一槽。保留专家与存活 KV 的地址不变。批次结束时容量全部恢复，缺失权重按需回填。
- 初始 128 槽且从未借出过槽的层，直接按专家 ID 寻址，更新使用年龄并跳过回填。借出过槽的层即使恢复到 128 槽，仍通过缓存状态判断命中，避免误读空槽。

`model.pool.slots` 为各层可用槽数，`model.pool.peak_pages` 为最近一批的 KV 峰值页数。逐位一致性只在上述 A10 工具链上验证。

## 单 token GQA

批内每条请求只有一个查询位置时，FA2 将共享同一个 KV 头的 8 个查询头放在同一个线程块内。输入和输出按原步长寻址，无需转置拷贝。每组使用该请求实际的 KV 长度，包含刚写入的位置。普通多 token 及混合长度批次使用原有因果掩码。投机验证采用上面的分组掩码。

## 验证

`test.py` 覆盖生成、GQA、KV 借还和 Marlin 分块。`test_hybrid.py` 对照全驻留、部分驻留和自动分流，逐步核验全词表 FP16 logits、生成 token、异常释放和重复使用。请在具备 32 个可用物理核的机器上确认最后一组输出中 `cpu_experts` 大于零。

设置 `MODEL` 并保留 32 个物理核后运行 `python test_wide.py`，核对重复专家、非连续权重、低驻留、超过 256 路的分流及 289 行回退。

运行 `python test_selection.py`，用本分支的全驻留算子逐位核对部分驻留输出，检查活跃请求的热度、选层、单 tile 读穿、DMA 替换和下一步命中。此项无需模型权重。

`python -m unittest discover -s tests` 用 Python、NumPy 和 C++17 编译器检查调度、重算、并发估价以及决策翻转，无需 CUDA。`python test_online.py` 需要上面的模型和 CPU 环境，比较两种在线策略与固定批次全驻留基线，逐请求核对生成 token 和全词表 FP16 logits 摘要。

`python test_refill.py` 只加载模型的第一层专家，构造指定路由检查 CPU 回填、GPU 需求优先、重复专家、非连续地址、同流复用、失败恢复及下一步命中。需要与 GPU 同 NUMA 的 32 个可用物理核和 AVX-512 FP16。

设置 `EAGLE` 后运行 `python test_eagle.py`，用同一模型关闭和开启投机，按请求逐位置核对全词表 FP16 摘要，覆盖不同验证长度、抢占、分块预填、窗口复用和 EOS。

运行 `python test_gqa.py` 检查验证批的非连续页、因果边界与回退。

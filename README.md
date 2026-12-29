# vLLM Minimal · V4 · CPU/GPU 异构执行

单卡 A10，Qwen3-30B-A3B GPTQ v1（对称 INT4、group 128、FP16）。只提供固定批次的贪心生成。运行时使用 PyTorch、Triton、safetensors 和本地编译的 `vmini/ops.so`、`vmini/cpu.so`，不导入 vLLM Python 包。

## 版本

| 分支 | 这一版解决的问题 |
| --- | --- |
| [V0](https://github.com/WongHuLin/vllm-minimal/tree/codex/V0-minimal) | 全驻留的确定性推理基线 |
| [V1](https://github.com/WongHuLin/vllm-minimal/tree/codex/V1-fixed-offload) | 各层固定相同数量的专家槽，只卸载权重，scale 留在 GPU |
| [V2](https://github.com/WongHuLin/vllm-minimal/tree/codex/V2-dynamic-memory-pool) | 动态互转专家槽与 KV 页，层间轮转、层内 LRU |
| [V3](https://github.com/WongHuLin/vllm-minimal/tree/codex/V3-kv-expert-eviction) | 按存活请求的专家热度跨层选槽，各层驻留量可以不同 |
| V4（本分支） | CPU/GPU 异构执行，按专家组分流、校准耗时，支持 GPU 读穿和按需 DMA |

## 构建

实测环境为 Linux、Python 3.12、CUDA 12.6、PyTorch 2.13.0+cu126、Triton 3.7.1、safetensors 0.8.0。需要 nvcc、CUDA 驱动开发库、宿主 C++ 编译器、Intel oneAPI icpx 2025.1、Git 和 patch。CPU 算子按 Sapphire Rapids 编译，即使运行时关闭 CPU 分流，构建也需要 icpx。准备三份外部源码，放在仓库外。

- [vLLM](https://github.com/vllm-project/vllm/tree/77154ca6116ae34cbfe314beef1016bde9b63989) 的干净 Git 工作树。
- [vLLM FlashAttention](https://github.com/vllm-project/flash-attention/tree/b273a02621d3c94bc747df67204f591b67f38fae) 的 `csrc/flash_attn/src` 头文件目录。
- [CUTLASS](https://github.com/NVIDIA/cutlass) 的 `include` 目录，实测版本 4.5.0。

在仓库根目录运行。构建从固定版本的上游源码中选取需要的模板，只编译本模型使用的算子。切换版本或升级后须重新编译两份动态库，保存在同一目录。

```bash
export CXX=/opt/intel/oneapi/compiler/2025.1/bin/icpx
python build.py "$VLLM_SRC" "$FA2_SRC" "$CUTLASS_INCLUDE"
export MODEL=/path/to/Qwen3-30B-A3B-GPTQ-Int4
CUDA_VISIBLE_DEVICES=0 python test.py
CUDA_VISIBLE_DEVICES=0 python test_hybrid.py
```

## 推理

权重目录需要 `config.json` 和单文件 `model.safetensors`。输入和输出均为按请求排列的 token ID 列表。输出只含新生成的 token，包括触发停止的 EOS。一次预填最多 16,384 个 token，同一实例在创建它的 CUDA 流上串行使用。

```python
import os
from vmini import LLM

model = LLM(os.environ["MODEL"])
tokens = model.generate([[785, 6722, 315, 9625, 374]], max_tokens=12)
print(tokens, model.pool.peak_pages, model.moe_stats)
```

本分支默认使用动态池和 V4 缺失处理。`LLM(path)` 等同于 `LLM(path, gpu_expert_slots=128, kv_base_pages=0)`。每层上限为 1–128 个槽。初始 KV 页数可以为 0，若每层仅一个槽则至少需要一页。CPU 锁页内存保存 13.5 GiB 的打包权重，所有 scale 常驻 GPU。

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

## 借还规则

- 共享池大小为 `108 MiB × 每层槽数上限 + 1.5 MiB × 初始页数`，不含其他参数和工作区。每个单元为 768 KiB。W13 初次装载时占相邻的两个单元，归还后的两个地址可以不连续。W2 使用一个单元。KV 每 16 个 token 计两个单元，分别供前后 24 层使用。同一请求同一步新增的页按层紧邻排布，单元内先存 K 再存 V。扩容只追加新地址，原页不重排。
- 从 128 槽起步时默认全局保留至少 4,608 槽。可用 `min_avg_slots=80` 复现 V4 实验的全局 3,840 槽下限，允许各层非均匀分配。首次预填轮转借出。后续借槽按存活请求逐专家热度之和、最近激活步和专家 ID 选层，限制每层的执行波次。层内先借空槽，再按 LRU 淘汰。其他起始容量默认保留每层一槽的测试边界。需求超出容量时，在写入前抛出 ValueError 并归还借槽。
- 请求结束时直接释放单元，凑齐三个就逆序归还一槽。保留专家与存活 KV 的地址不变。批次结束时容量全部恢复，缺失权重按需回填。
- 初始 128 槽且从未借出过槽的层，直接按专家 ID 寻址，更新使用年龄并跳过回填。借出过槽的层即使恢复到 128 槽，仍通过缓存状态判断命中，避免误读空槽。

`model.pool.slots` 为各层可用槽数，`model.pool.peak_pages` 为最近一批的 KV 峰值页数。逐位一致性只在上述 A10 工具链上验证。

## 单 token GQA

批内每条请求只有一个查询位置时，FA2 将共享同一个 KV 头的 8 个查询头放在同一个线程块内。输入和输出按原步长寻址，无需转置拷贝。每组使用该请求实际的 KV 长度，包含刚写入的位置。多 token 及混合长度批次继续使用原有的因果掩码。

## 验证

`test.py` 覆盖生成、GQA、KV 借还和 Marlin 分块。`test_hybrid.py` 对照全驻留、部分驻留和自动分流，逐步核验全词表 FP16 logits、生成 token、异常释放和重复使用。请在具备 32 个可用物理核的机器上确认最后一组输出中 `cpu_experts` 大于零。

设置 `MODEL` 并保留 32 个物理核后运行 `python test_wide.py`，核对重复专家、非连续权重、低驻留、超过 256 路的分流及 289 行回退。

运行 `python test_selection.py`，用本分支的全驻留算子逐位核对部分驻留输出，检查活跃请求的热度、选层、单 tile 读穿、DMA 替换和下一步命中。此项无需模型权重。

# vLLM Minimal · V3 跨层专家选择

单卡 A10，Qwen3-30B-A3B GPTQ v1（对称 INT4、group 128、FP16）。只提供固定批次的贪心生成。运行时使用 PyTorch、Triton、safetensors 和本地编译的 `vmini/ops.so`，不导入 vLLM Python 包。

## 版本

| 分支 | 这一版解决的问题 |
| --- | --- |
| [V0](https://github.com/WongHuLin/vllm-minimal/tree/codex/V0-minimal) | 全驻留的确定性推理基线 |
| [V1](https://github.com/WongHuLin/vllm-minimal/tree/codex/V1-fixed-offload) | 各层固定相同数量的专家槽，只卸载权重，scale 留在 GPU |
| [V2](https://github.com/WongHuLin/vllm-minimal/tree/codex/V2-dynamic-memory-pool) | 动态互转专家槽与 KV 页，层间轮转、层内 LRU |
| [V3](https://github.com/WongHuLin/vllm-minimal/tree/codex/V3-kv-expert-eviction) | 按存活请求的专家热度跨层选槽，各层驻留量可以不同 |
| [V4](https://github.com/WongHuLin/vllm-minimal/tree/codex/V4-hybrid-expert-cache) | 处理专家 miss，结合 CPU 分流、GPU 读穿和异步 DMA 回填 |
| [V5](https://github.com/WongHuLin/vllm-minimal/tree/codex/V5-compute-aware-offload) | 根据 KV 缺口和异构计算代价决定借槽量，支持在线 FIFO 请求 |

## 构建

实测环境为 Linux、Python 3.12、CUDA 12.6、PyTorch 2.13.0+cu126、Triton 3.7.1、safetensors 0.8.0。需要 nvcc、C++ 编译器、Git 和 patch。准备三份外部源码，放在仓库外。

- [vLLM](https://github.com/vllm-project/vllm/tree/77154ca6116ae34cbfe314beef1016bde9b63989) 的干净 Git 工作树。
- [vLLM FlashAttention](https://github.com/vllm-project/flash-attention/tree/b273a02621d3c94bc747df67204f591b67f38fae) 的 `csrc/flash_attn/src` 头文件目录。
- [CUTLASS](https://github.com/NVIDIA/cutlass) 的 `include` 目录，实测版本 4.5.0。

在仓库根目录运行。构建从固定版本的上游源码中选取需要的模板，只编译本模型使用的算子。切换版本或升级后须重新编译 `ops.so`，不可跨版本复用。

```bash
python build.py "$VLLM_SRC" "$FA2_SRC" "$CUTLASS_INCLUDE"
export MODEL=/path/to/Qwen3-30B-A3B-GPTQ-Int4
CUDA_VISIBLE_DEVICES=0 python test.py
```

## 推理

权重目录需要 `config.json` 和单文件 `model.safetensors`。输入和输出均为按请求排列的 token ID 列表。输出只含新生成的 token，包括触发停止的 EOS。一次预填最多 16,384 个 token，同一实例在创建它的 CUDA 流上串行使用。

```python
import os
from vmini import LLM

model = LLM(os.environ["MODEL"])
tokens = model.generate([[785, 6722, 315, 9625, 374]], max_tokens=12)
print(tokens, model.pool.peak_pages)
```

本分支默认使用动态池。`LLM(path)` 等同于 `LLM(path, gpu_expert_slots=128, kv_base_pages=0)`。每层上限为 1–128 个槽。初始 KV 页数可以为 0，若每层仅一个槽则至少需要一页。CPU 锁页内存保存 13.5 GiB 的打包权重，所有 scale 常驻 GPU。

## 计算分块

A10 上按输入行数选择 Marlin 的 M 维分块。少于 512 行使用 16 行分块，512 至 2,047 行使用 32 行分块，从 2,048 行开始使用 48 行分块。稠密投影和专家计算均保持 K 维归约顺序不变。

## 借还规则

- 共享池大小为 `108 MiB × 每层槽数上限 + 1.5 MiB × 初始页数`，不含其他参数和工作区。每个单元为 768 KiB。W13 初次装载时占相邻的两个单元，归还后的两个地址可以不连续。W2 使用一个单元。KV 每 16 个 token 计两个单元，分别供前后 24 层使用。同一请求同一步新增的页按层紧邻排布，单元内先存 K 再存 V。扩容只追加新地址，原页不重排。
- 从 128 槽起步时全局保留至少 4,608 槽，首次预填轮转借出。后续借槽按存活请求逐专家热度之和、最近激活步和专家 ID 选层，限制每层的执行波次。层内先借空槽，再按 LRU 淘汰。其他起始容量保留每层一槽的测试边界。需求超出容量时，在写入前抛出 ValueError 并归还借槽。
- 请求结束时直接释放单元，凑齐三个就逆序归还一槽。保留专家与存活 KV 的地址不变。批次结束时容量全部恢复，缺失权重按需回填。
- 初始 128 槽且从未借出过槽的层，直接按专家 ID 寻址，更新使用年龄并跳过回填。借出过槽的层即使恢复到 128 槽，仍通过缓存状态判断命中，避免误读空槽。

`model.pool.slots` 为各层可用槽数，`model.pool.peak_pages` 为最近一批的 KV 峰值页数。逐位一致性只在上述 A10 工具链上验证。

## 单 token GQA

批内每条请求只有一个查询位置时，FA2 将共享同一个 KV 头的 8 个查询头放在同一个线程块内。输入和输出按原步长寻址，无需转置拷贝。每组使用该请求实际的 KV 长度，包含刚写入的位置。多 token 及混合长度批次继续使用原有的因果掩码。

## 验证

运行 `python test_selection.py`，用本分支的全驻留 `moe` 逐位核对 `tracked_moe`。测试覆盖冷层优先、空槽优先、层内热度更新和请求退出。只需本分支的 `ops.so` 和一张 A10，无需加载模型权重。

每个请求逐 token 更新专家热度，半衰期为 8 个 token。借槽时汇总存活请求的热度。结束或抢占时 `pool.release(keep)` 移除离场请求的热度，新请求通过 `pool.admit(count)` 从零开始。最近激活步由同层共享。

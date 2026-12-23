# vLLM Minimal · V2 动态显存池

单卡 A10，Qwen3-30B-A3B GPTQ v1（对称 INT4、group 128、FP16）。只提供固定批次的贪心生成。运行时使用 PyTorch、Triton、safetensors 和本地编译的 `vmini/ops.so`，不导入 vLLM Python 包。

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

V2 默认使用动态池。`LLM(path)` 等同于 `LLM(path, gpu_expert_slots=128, kv_base_pages=0)`。每层上限为 1–128 个槽。初始 KV 页数可以为 0，若每层仅一个槽则至少需要一页。CPU 锁页内存保存 13.5 GiB 的打包权重，所有 scale 常驻 GPU。

## 计算分块

A10 上按输入行数选择 Marlin 的 M 维分块。少于 512 行使用 16 行分块，512 至 2,047 行使用 32 行分块，从 2,048 行开始使用 48 行分块。稠密投影和专家计算均保持 K 维归约顺序不变。

## 借还规则

- 共享池大小为 `108 MiB × 每层槽数上限 + 1.5 MiB × 初始页数`，不含其他参数和工作区。每个单元为 768 KiB。W13 初次装载时占相邻的两个单元，归还后的两个地址可以不连续。W2 使用一个单元。KV 每 16 个 token 计两个单元，分别供前后 24 层使用。同一请求同一步新增的页按层紧邻排布，单元内先存 K 再存 V。扩容只追加新地址，原页不重排。
- KV 先用空闲单元，再从第 0 到第 47 层轮转借槽。层内先借空槽，再按 LRU 淘汰。每层至少留一个槽，各层相差最多一个槽。需求超出容量时，在写入前抛出 ValueError 并归还借槽。
- 请求结束时直接释放单元，凑齐三个就逆序归还一槽。保留专家与存活 KV 的地址不变。批次结束时容量全部恢复，缺失权重按需回填。
- 初始 128 槽且从未借出过槽的层，直接按专家 ID 寻址，更新使用年龄并跳过回填。借出过槽的层即使恢复到 128 槽，仍通过缓存状态判断命中，避免误读空槽。

`model.pool.slots` 为各层可用槽数，`model.pool.peak_pages` 为最近一批的 KV 峰值页数。逐位一致性只在上述 A10 工具链上验证。

## 单 token GQA

批内每条请求只有一个查询位置时，FA2 将共享同一个 KV 头的 8 个查询头放在同一个线程块内。输入和输出按原步长寻址，无需转置拷贝。每组使用该请求实际的 KV 长度，包含刚写入的位置。多 token 及混合长度批次继续使用原有的因果掩码。

## V4 / 06 · 单层选路 kernel

本分支新增独立 GPU 选路算子，未接入模型前向，不会申请专家槽或改写缓存。沿用上方构建步骤。输入均为当前 GPU 的连续 int32 张量。

```python
from vmini.dispatch import plan, Prices

# prices 是 Prices 实例，各项为调用方提供的非负整数纳秒数。
costs = prices.tensor(ids.device)
result = plan(ids, kind, costs, cpu_ns, temporary_slots=0)
paths = result[:128]    # 按逻辑专家 ID 排列，见 vmini.dispatch.Path
```

- ids 为 [m, 8]，取值 0–127。kind 为 [128]，0 表示命中，1 表示无专属回填目的地，2 表示有独占且允许写入的回填槽。不能把仍有读者的槽标为可写。传入的临时槽数只能计入已安全保留的空间。
- 每个未命中且没有专属槽的专家作为整体参与 CPU 选择，先比较路由数再比较 ID。GPU 并行评估每个前缀。cpu_ns[j] 给出 j 路激活往返和计算时间，负值或缺失表示不可用。输入超过 32 行或 CPU 超过 128 路的分流禁用。只用 GPU 可传单元素零表。
- GPU 耗时按启动、活跃专家、展开路由、分块和读穿估算。单块已分槽专家选融合回填，多块可选显式回填。仅多块权重且具备目的地才进入 DMA 估算。暂存空间有限时优先给路由较多的专家。DMA 只扣除驻留专家可并行计算的时间，另外计入启动开销。
- 比较 CPU 和 GPU 两侧时间的最大值，加上有 CPU 分支时的合流时间。第 128–130 项返回 CPU 专家数、DMA 开关和预测纳秒数（限 int32 最大值）。这里只搜索指定顺序的前缀，估价没有经过联合执行校准，测试中的价格为验证路径翻转的输入。
- 返回的路径是建议。实际执行前仍需由调用方完成资源所有权检查、运行时支持性判断和流依赖。没有跨分支调度或模型级吞吐承诺。

运行 `python test_dispatch.py --out plans.csv` 比较 GPU 计划与独立的 CPU 枚举。可添加 `--capture /path/to/verify18/capture` 重放保存的 top-k 与 owner。捕获样例的可写槽分派按固定 ID 构造，不使用未来的 owner。16 位载荷测试只检查原路由顺序能否恢复。

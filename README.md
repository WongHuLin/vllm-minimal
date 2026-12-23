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

## V4 独立分支 05 · 逐专家 DMA

该分支保留默认 `moe` 入口，额外提供单层 `moe_dma`。从本分支根目录重新编译，构建时需可链接的 CUDA 驱动库 `libcuda.so`。传入原有路由 logits、GPU 常驻 scale、不可变的锁页主机权重和单层的 V3 槽表。使用同一条计算流，保证锁页权重在流完成前有效，禁止其他流同时写本层缓存。要求硬件和驱动支持流内存写入。这里没有更改默认调度、Attention、KV 借还或权重淘汰策略。

```python
stats = torch.zeros(4, dtype=torch.int32, device=x.device)
out = torch.ops.vmini.moe_dma(x, logits, *layer.w13, *layer.w2, *pool.layer(i),
                              stats, 2_000_000, 0, False)
```

最后三个参数分别为 CTA 等待预算（纳秒）、测试延时（纳秒，正常为 0）、是否强制串行。默认等待预算 1 ms，示例和验证采用 2 ms。stats 的四个累积项依次为 W13 遇到未就绪、W13 超时、W2 遇到未就绪、W2 超时的 CTA 检查次数，不是专家个数。为 stats 使用独立的连续显存。

- 路由和原始 LRU 计划在当前流生成，先写一份临时元数据。主机同步取回计划与物理地址。一个 slot 的两个 W13 单元可不连续。每个缺失专家传 2.25 MiB，scale 始终在 GPU 上。
- DMA 流先发送空槽或不活跃槽的 W13，第一笔发布后立即启动驻留 W13、SiLU 和 W2。若后续缺失需要复用刚用过的驻留槽，DMA 流等驻留 W2 结束事件后再写这些槽。所有依赖拷贝均在启动缺失专家计算前提交。
- 每次调用的 256 个标记随工作区分配，并在发送前清零。DMA 流在对应投影拷贝之后执行 `cuStreamWriteValue32`。冷 CTA 在首次读取该 tile 权重前执行系统域 acquire，等待超时则整 CTA 读锁页主机原件。即使超时，仍会等传输流完成才在计算流上发布新 owner。异常时已开始覆盖的 DMA 目标保留空槽状态。
- 当缺失数超过槽数或所有槽都被命中占用时，直接延用原有的分波计算与回填。该实现不预留临时专家槽。计算流上的当前结果被读取前需遵守 PyTorch 的通常流顺序。此路径包含同步读取计划、启动传输流和收尾等待，不能用于 CUDA Graph 捕获。

单层测试不执行生成。先以原 V3 的库在单独进程产生参考结果，再用本分支库执行受控测试。可选的第三、四行在已提取的真实第 0 层张量上重放，不调用调度器。测试使用空闲的 A10、相同模型和同一 CPU 亲和，设定 `MODEL`、`V3_LIBRARY`、`OUT` 和 `CAPTURE`。

```bash
python -Bu test_dma.py ref "$OUT" "$V3_LIBRARY"
python -Bu test_dma.py test "$OUT"
python -Bu test_dma.py ref "$OUT" "$V3_LIBRARY" "$CAPTURE"
python -Bu test_dma.py test "$OUT" "$V3_LIBRARY" "$CAPTURE"
```

受控测试使用第 23 层权重和固定种子合成输入，核对输出的 FP16 位模式、最终驻留权重、owner、年龄、未分配单元和 scale。包括强制 20 ms 慢传输、非连续单元、连续调用和多波回退。CUPTI 对三个混合批记录驻留三个 kernel 与 H2D 的实际区间交集，计时另跑。自然输入的归档重放以相同 owner 和确定性构造的槽年龄开始，另核对冻结 V3 两步的完整输出、状态和整个 arena 的 SHA-256。

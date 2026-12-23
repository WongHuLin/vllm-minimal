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

## V4 实验 03 · GPU 按专家直接读穿

构建方式与上文一致。此分支为 `torch.ops.vmini.moe` 追加可选参数 `readthrough`，调用方可传连续且 16 字节对齐的 CUDA bool[128]。原接口不传该参数时仍按原策略显式回填。仅单层算子选路，LLM 默认生成路径不变。

```python
mask = torch.zeros(128, dtype=torch.bool, device=x.device)
mask[127] = True
y = torch.ops.vmini.moe(x, logits, *layer.w13, *layer.w2, *pool.layer(i),
                        readthrough=mask)
```

命中始终读取原槽。掩码标出的缺失专家排到普通回填工作之后，其 W13 和 W2 直接读取原有锁页主存行，不分配新槽，不写回。scale 始终在 GPU。其余缺失仍使用原有空槽优先和层内 LRU。按原始 top-k 位置归约。只读穿的专家有多个 M tile 时，各 tile 会重复访问主存。临时张量、锁页主权重和池的生存期必须覆盖该流上算子完成，原池只支持同一 CUDA 流。

单层验收不加载整个模型。先单独运行 `python check_miss.py --baseline /path/to/original/vmini/ops.so --out original.json`，再运行 `python check_miss.py --compare original.json --out result.json`。两次使用相同的 MODEL 环境变量。可对两条指令同时添加 `--capture <verify18/capture/runs/new/capture>`。后缀 -96、-124 表示将捕获布局截断为前 96、124 槽的定向实验。

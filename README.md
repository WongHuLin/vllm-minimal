# vLLM Minimal · V3 旧 MATH64 专家选择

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

V3 默认使用动态池。`LLM(path)` 等同于 `LLM(path, gpu_expert_slots=128, kv_base_pages=0)`。每层上限为 1–128 个槽。初始 KV 页数可以为 0，若每层仅一个槽则至少需要一页。CPU 锁页内存保存 13.5 GiB 的打包权重，所有 scale 常驻 GPU。

## 计算分块

A10 上按输入行数选择 Marlin 的 M 维分块。少于 512 行使用 16 行分块，512 至 2,047 行使用 32 行分块，从 2,048 行开始使用 48 行分块。稠密投影和专家计算均保持 K 维归约顺序不变。

## 借还规则

- 共享池大小为 `108 MiB × 每层槽数上限 + 1.5 MiB × 初始页数`，不含其他参数和工作区。每个单元为 768 KiB。W13 初次装载时占相邻的两个单元，归还后的两个地址可以不连续。W2 使用一个单元。KV 每 16 个 token 计两个单元，分别供前后 24 层使用。同一请求同一步新增的页按层紧邻排布，单元内先存 K 再存 V。扩容只追加新地址，原页不重排。
- 初始 128 槽时，总槽数至少为 4,608。KV 最多在基础页之外扩充 2,304 页。较小的初始专家库仍可用于测试，采用每层至少 1 槽的边界，不外推 128 槽的校准表。
- 借出时按当前请求数查询 `vmini/floors.json`。表来自旧框架的 MATH64 动态池配置，31 请求以后各行相同。候选层须高于该层下限，依次比较本次已借槽数、原槽数降序、下限和层号。每轮最多取四个物理尾槽，受当前层和全局余量约束。只改所有权，不搬移权重。
- 释放请求后，三个空闲单元逆序恢复一个槽。归还的槽初始为空，按需回填。已借过的层通过所有权表寻址，防止全宽时把空槽误判成有效专家。

## 专家选择

旧 MATH64 的 cache policy 0 在部分驻留的解码和短块上使用逻辑专家热度。每步按真实路由数更新 `heat = 0.94 * heat + count / (8 * tokens)`，不加入校准先验。当步命中受保护。缺失专家按次数降序、ID 升序，与空槽优先、其余按热度和槽号升序的候选一一配对。缺少可用槽，或仅激活一次且原槽热度高于新热度减去半次路由时，GPU 直接从锁页内存读权重并保留原槽。其余缺失使用原有的 W13、W2 回填。长预填先计算命中，按需分波，后续波次优先重用本批路由数较小的已完成槽，不更新解码热度。

`model.pool.slots` 为各层槽数，`model.pool.peak_pages` 为最近一批的 KV 峰值页数。借还元数据可用 `python test_donors.py` 在 CPU 测试，完整模型测试见构建步骤。

## 单 token GQA

批内每条请求只有一个查询位置时，FA2 将共享同一个 KV 头的 8 个查询头放在同一个线程块内。输入和输出按原步长寻址，无需转置拷贝。每组使用该请求实际的 KV 长度，包含刚写入的位置。多 token 及混合长度批次继续使用原有的因果掩码。

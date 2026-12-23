# vLLM Minimal · V1 固定容量卸载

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

权重目录需要 `config.json` 和单文件 `model.safetensors`。每批预填最多 16,384 个 token。输入、输出均为按请求排列的 token ID 列表，输出只含新生成的 token，包括触发停止的 EOS。

```python
import os
from vmini import LLM

model = LLM(os.environ["MODEL"], gpu_expert_slots=96)
tokens = model.generate([[785, 6722, 315, 9625, 374]], max_tokens=12)
print(tokens)
```

`gpu_expert_slots` 为每层固定槽数，可取 1–128，默认 128 全驻留。卸载时 CPU 锁页内存保留 13.5 GiB INT4 权重，所有 scale 常驻 GPU。每层独立按 LRU 回填，激活专家超过槽数时分批计算。请在同一 CUDA 流上串行调用。

KV 按批内最长序列预留，每页 16 个位置。Marlin 按路由展开前的输入行数选择 M 分块，少于 512 行用 16，512–2,047 行用 32，2,048 行及以上用 48。K 维归约顺序固定。逐位一致性只在上述 A10 工具链验证。

## 单 token GQA

批内每条请求只有一个查询位置时，FA2 将共享同一个 KV 头的 8 个查询头放在同一个线程块内。输入和输出按原步长寻址，无需转置拷贝。每组使用该请求实际的 KV 长度，包含刚写入的位置。多 token 及混合长度批次继续使用原有的因果掩码。

## V1 固定槽上的 V4 miss 处理

此实验分支构建时还需要 Intel oneAPI 2025.1 的 `icpx`（可用 `CXX` 指定路径），与 Sapphire Rapids CPU。构建会将 `cpu.so` 与 `ops.so` 放在同一目录。原 `generate` 用法保持不变。需要异构处理时，使用下面的上下文，模型应有 1–127 个槽，最多同时运行 32 个请求。

```python
model = LLM(os.environ["MODEL"], gpu_expert_slots=96)
with model.hybrid(first_cpu=16, sibling_offset=96):
    tokens = model.generate([[785, 6722, 315, 9625, 374]] * 16, max_tokens=12)
```

示例适用物理核 16–47、对应 SMT 线程 112–143 的机器。省略 `sibling_offset` 只用物理核。进入上下文时额外在 CPU 打包一份专家权重及计算所需的 scale 副本，原 GPU scale 全部保留。线程组持续运行，结束时退出上下文释放。单层核验命令为 `V4_CPU_FIRST=16 V4_SMT_OFFSET=96 python test_miss.py`。

16–32 行时，每层将本批仅激活一次且请求热度总和不超过 1.5 的未命中专家分给 CPU，最多 12 路。每次激活给该请求的热度加 1，每个 token 衰减一次，半衰期 8 个 token。GPU 对超出槽容量的单次激活可只读主存，能装入单个 M 分块的其他 miss 在计算时一起写回，多分块先回填再复用。GPU 槽仍在层内按 LRU 选择。全程没有与 KV 互借显存。

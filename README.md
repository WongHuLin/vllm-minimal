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

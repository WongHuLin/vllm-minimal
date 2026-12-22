# vLLM Minimal

单卡 A10，Qwen3-30B-A3B GPTQ v1（对称 INT4、group 128、FP16）。只提供固定批次的贪心生成。运行时使用 PyTorch、Triton、safetensors 和本地编译的 `vmini/ops.so`，不导入 vLLM Python 包。

## 构建

实测环境为 Linux、Python 3.12、CUDA 12.6、PyTorch 2.13.0+cu126、Triton 3.7.1、safetensors 0.8.0。需要 nvcc、C++ 编译器、Git 和 patch。准备三份外部源码，放在仓库外。

- [vLLM](https://github.com/vllm-project/vllm/tree/77154ca6116ae34cbfe314beef1016bde9b63989) 的干净 Git 工作树。
- [vLLM FlashAttention](https://github.com/vllm-project/flash-attention/tree/b273a02621d3c94bc747df67204f591b67f38fae) 的 `csrc/flash_attn/src` 头文件目录。
- [CUTLASS](https://github.com/NVIDIA/cutlass) 的 `include` 目录，实测版本 4.5.0。

在仓库根目录运行。构建从固定版本的上游源码中选取需要的模板，只编译本模型使用的算子。升级后须重新编译 `ops.so`，旧版算子接口不兼容。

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

model = LLM(os.environ["MODEL"], gpu_expert_slots=128, kv_base_pages=0)
tokens = model.generate([[785, 6722, 315, 9625, 374]], max_tokens=12)
print(tokens, model.pool.peak_pages)
```

| 版本 | 配置 | 行为 |
|---|---|---|
| V0 | `LLM(path)` | 全驻留，作为逐位对照 |
| V1 | `LLM(path, gpu_expert_slots=96)` | 每层固定 96 个槽，KV 独立分配 |
| V2 | `LLM(path, gpu_expert_slots=128, kv_base_pages=0)` | 初始每层 128 槽，按需借槽给 KV |

每层槽数上限为 1 到 128。固定卸载和动态池均只卸载 INT4 专家权重，CPU 锁页内存保存 13.5 GiB 打包权重，scale 常驻 GPU。缺失时按需回填，活跃专家超过槽数时分批计算。

## V2 动态显存池

指定 `kv_base_pages` 开启共享池。初始页数可为 0，每层仅一槽时须至少有一页。池容量为 `108 MiB × 每层槽数上限 + 1.5 MiB × 初始页数`，另需常驻参数、索引和工作区。

- 一个单元为 768 KiB。一个专家的 W13 占两个单元，W2 占一个。两个单元组成一页 KV，分别服务前后 24 层，各保存 16 个 token。物理地址可以不连续。
- KV 先用空闲单元，再从第 0 到第 47 层轮转借槽。层内先借空槽，再淘汰最久未用的专家。每层至少留一槽，各层槽数最多相差一。超出容量时在写入前抛出 ValueError 并归还借槽。
- 请求结束时直接释放单元，每满三个逆序归还一槽。保留的专家和存活 KV 不搬移。批次结束后容量全部恢复，归还槽按需回填。

`model.pool.slots` 为各层可用槽数，`model.pool.peak_pages` 为最近一批的 KV 峰值页数。确定性验证范围为上述 A10 工具链，未验证跨架构一致性。

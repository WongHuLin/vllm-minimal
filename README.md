# vLLM Minimal

单卡 A10，Qwen3-30B-A3B GPTQ v1（对称 INT4、group 128、FP16）。只提供固定批次的贪心生成。运行时使用 PyTorch、Triton、safetensors 和本地编译的 `vmini/ops.so`，不导入 vLLM Python 包。

## 构建

实测环境为 Linux、Python 3.12、CUDA 12.6、PyTorch 2.13.0+cu126、Triton 3.7.1、safetensors 0.8.0。需要 nvcc、C++ 编译器、Git 和 patch。准备三份外部源码，放在仓库外。

- [vLLM](https://github.com/vllm-project/vllm/tree/77154ca6116ae34cbfe314beef1016bde9b63989) 的干净 Git 工作树。
- [vLLM FlashAttention](https://github.com/vllm-project/flash-attention/tree/b273a02621d3c94bc747df67204f591b67f38fae) 的 `csrc/flash_attn/src` 头文件目录。
- [CUTLASS](https://github.com/NVIDIA/cutlass) 的 `include` 目录，实测版本 4.5.0。

在仓库根目录执行，三个路径参数依次对应上述目录。

```bash
python build.py "$VLLM_SRC" "$FA2_SRC" "$CUTLASS_INCLUDE"
export MODEL=/path/to/Qwen3-30B-A3B-GPTQ-Int4
CUDA_VISIBLE_DEVICES=0 python test.py
```

## 推理

权重目录需要 `config.json` 和单文件 `model.safetensors`。接口输入和返回都是按请求排列的 token ID 列表。例子使用可选的 tokenizers 包进行文本转换。

```python
import os
from tokenizers import Tokenizer
from vmini import LLM

path = os.environ["MODEL"]
tok = Tokenizer.from_file(path + "/tokenizer.json")
model = LLM(path)
ids = tok.encode("The capital of France is", add_special_tokens=False).ids
output = model.generate([ids], max_tokens=12)[0]
print(tok.decode(output))
```

`max_tokens` 限制新增 token 数。返回值不含输入，遇到 EOS 时包含终止 token。默认所有专家驻留 GPU。一次预填总计最多 16384 个 token，KV 按批内最长序列分配，每页 16 个位置，实际容量受可用显存限制。

## V1 固定容量专家卸载

```python
model = LLM(path, gpu_expert_slots=96)
```

所有 48 层共用同一个容量配置，每层有独立的槽和替换状态。取值为 1 到 128 的整数，默认 128 等同 V0 全驻留。只卸载 INT4 专家权重，所有 scale 留在 GPU。

小于 128 时，CPU 锁页内存保留全部专家的打包权重（有效数据 13.5 GiB）。GPU 每层初始缓存前 N 个专家。每层少一个槽，全模型共节省 108 MiB 的权重显存。加载期间有单层打包临时开销。

每次前向先安排命中的专家，缺失权重由 GPU 从锁页内存读入空闲时间最长的槽。同一步内按槽号打破平局。活跃专家超过容量时按批次复用槽，W13 和 W2 分别按同一个计划执行。计算结果写回原路由位置。缓存跨调用保留，同一模型实例请在同一 CUDA 流上串行使用。升级后需重新编译 ops.so。

## 计算分块

Marlin 根据路由展开前的输入行数选择 M 分块。少于 512 行使用 16 行，512 到 2,047 行使用 32 行，2,048 行及以上使用 48 行。QKV、输出投影、W13 和 W2 保持相同的 K 维归约顺序。升级后须重新编译 `ops.so`。

## 确定性

Marlin 每个输出块独立完成全 K 归约，MoE 按原路由位置稳定打包。门控和输出头使用固定分块的 Triton 投影，分页 FA2 使用单 split。测试覆盖固定参考 token、单请求与反序组批、拆分预填后的逐位 logits 和非法输入。参考用例来自同一检查点的 MoE Infer FP16 确定性路径。未验证跨 GPU 架构或跨工具链逐位一致。

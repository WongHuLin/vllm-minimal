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

`max_tokens` 限制新增 token 数。返回值不含输入，遇到 EOS 时包含终止 token。默认所有专家驻留 GPU。一次预填总计最多 16384 个 token，默认 KV 按批内最长序列分配，每页 16 个位置，实际容量受可用显存限制。

## V1 固定容量专家卸载

```python
model = LLM(path, gpu_expert_slots=96)
```

所有 48 层共用同一个容量配置，每层有独立的槽和替换状态。取值为 1 到 128 的整数，默认 128 等同 V0 全驻留。只卸载 INT4 专家权重，所有 scale 留在 GPU。

小于 128 时，CPU 锁页内存保留全部专家的打包权重（有效数据 13.5 GiB）。GPU 每层初始缓存前 N 个专家。每层少一个槽，全模型共节省 108 MiB 的权重显存。加载期间有单层打包临时开销。

每次前向先安排命中的专家，缺失权重由 GPU 从锁页内存读入空闲时间最长的槽。同一步内按逻辑槽号打破平局。活跃专家超过容量时按批次复用槽，W13 和 W2 分别按同一个计划执行。计算结果写回原路由位置。缓存跨调用保留，同一模型实例请在同一 CUDA 流上串行使用。升级后需重新编译 ops.so。

## V3 跨层全局 LRU 显存池

```python
model = LLM(path, gpu_expert_slots=128, kv_base_pages=0)
tokens = model.generate(prompts, max_tokens=65)
print(model.pool.peak_pages)  # 最近一次生成的 KV 峰值页数
print(model.pool.slots)       # 48 层各自的可用槽数，生成结束后恢复至上限
```

指定 `kv_base_pages` 开启动态池。省略或传入 `None` 保留 V1 固定模式。动态模式下，`gpu_expert_slots` 是每层槽数上限，`kv_base_pages` 是初始 KV 页数。两者共同决定池的大小。初始页数可为 0，每层上限为 1 时至少需要 1 个初始页。旧 V3（`99df8ff`）升级后须重新编译 `ops.so`。

- 一个单元为 768 KiB，可保存 24 层各 16 个 token 的 KV。一个完整逻辑页由两个任意单元组成，分别服务第 0–23 层与第 24–47 层。
- 每个专家只占用三个单元。两个单元保存 Marlin 打包后 W13 的前半和后半，一个保存 W2。三个物理地址可以完全不连续。计算和缺失回填共用同一张单元表。全部 scale 始终按专家 ID 驻留在池外 GPU。
- 容量固定为 `108 MiB × 每层槽数上限 + 1.5 MiB × 初始页数`，不含其他参数、索引和计算工作区。CPU 锁页内存保留完整 INT4 权重副本（有效数据 13.5 GiB）。

KV 增长时先消耗空闲单元。若不足，跨 48 层先借空槽，再借连续未使用步数最多的专家槽。每层保护一个最近使用的槽，以便分批执行。并列时优先选择逻辑槽号较大、层号较小的槽。只有借出时才回读选中槽的层号和年龄以更新每层的执行容量。

请求提前结束时直接释放对应的两个单元，存活 KV 和保留专家的地址均不变。每凑齐三个空闲单元，就按借出时记录的最近使用步，优先恢复近期使用过的捐槽层的容量。新槽标为空，下一次需要时从 CPU 回填。批次结束时归还所有借槽。超过物理容量的步骤会在 KV 写入前抛出 ValueError 并退出本轮生成。

固定批次，请在创建模型的 CUDA 流上串行调用。`pool.units[layer, slot]` 为槽的三个物理单元号，`pool.pairs` 为当前各逻辑 KV 页的两个单元号，`pool.free` 为未分配单元号。

## 确定性

Marlin 每个输出块独立完成全 K 归约，MoE 按原路由位置稳定打包。门控和输出头使用固定分块的 Triton 投影，分页 FA2 使用单 split。测试覆盖固定参考 token、单请求与反序组批、拆分预填后的逐位 logits 和非法输入。参考用例来自同一检查点的 MoE Infer FP16 确定性路径。未验证跨 GPU 架构或跨工具链逐位一致。

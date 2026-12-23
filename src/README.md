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

## V4 / 02 · CPU 处理单层缺失专家

实验基线为 2a9a30e。此分支提供显式单层算子，默认 GPU 调用、请求调度与 Attention 保持原状。只验证了 SM86、Intel Xeon 8488C、Qwen3-30B-A3B-GPTQ-Int4 对称分组 128、有限 FP16 输入及中间值不溢出的情形。CPU 额外使用 Intel oneAPI icpx 2025.1，默认路径见 build.py。按上面的构建命令生成同目录的 ops.so 和 cpu.so，勿混用其他版本。

在同一个线程、同一个 CUDA 流里使用。模型已有的锁页权重、GPU scale 和 768 KiB 单元保持不变。调用前按相同的 checkpoint 和层编号生成 CPU 布局。每层增加 306 MiB 主存，每个 CPU 专家包括只读 scale 副本与指数元数据。CPU 团队额外使用约 1 MiB 锁页激活缓冲。CPU 上限是本次请求可用的展开路由数，不能代替按设备测量的延迟预算。

```python
from safetensors import safe_open
from vmini.cpu_experts import CPUExperts, pack_experts

with safe_open(checkpoint, framework="pt", device="cpu") as f:
    packed = pack_experts(f.get_tensor, layer_id)

allow = torch.ones(128, dtype=torch.int32, device=x.device)
with CPUExperts(first_cpu=48, sibling_offset=96) as team:
    y, routed, stats = team.forward(
        x, gate_logits, model.layers[layer_id], model.pool.layer(layer_id),
        packed, allow, limit=12, profile=False,
    )
```

- 适用于 1–32 个 token、0–128 条 CPU 路由。超过此范围时调用原 GPU 算子。allow 标记可在 CPU 执行的专家，设备端先排除命中，再按专家 ID 顺序整组分配。放不下的组保留原 GPU 路径。CPU 组不占用 GPU expert slot，也不回填。
- GPU 写入锁页工作区后先提交剩余的 Marlin 计算。CPU 只等待输入就绪事件，使用 acc12 精确累加和由本机 GPU SiLU 生成的查找表。GPU 按原路由下标读取 CPU 结果并做 FP16 权重乘，最后使用原有八路归约。返回的 routed 已加权，统计依次为实际 CPU 路数、CPU 用时、选择与输入用时、返回与归位用时，单位微秒。后两项需 profile=True 才会计时并额外同步，不能与异步 GPU 时间简单相加。
- 团队使用连续 32 个物理核。sibling_offset=0 时每核一个线程，96 时包含测试机 SMT 兄弟线程。调用线程固定在最后一个核，退出上下文时恢复亲和性并停止自旋工作线程。其他拓扑应按实际 CPU 编号设置。

单层验证在独占测试卡上依次运行两个独立的 Python 进程。GPU_REFERENCE 指向未修改的原 V3 二进制。脚本读取下标 23 的单层权重，使用固定种子的合成激活和路由。无请求生成。--cold 旋转 64 个不同主存区的权重副本，增加约 1.8 GiB 已写主存。对照回填每次都重置初始槽位，重置不进入计时，结果不代表真实服务吞吐。

```bash
mkdir -p "$OUT"
numactl --physcpubind=48-79,144-175 --membind=1 python -B test_cpu.py --output "$OUT" --reference --lib "$GPU_REFERENCE"
numactl --physcpubind=48-79,144-175 --membind=1 python -B test_cpu.py --output "$OUT" --cold --smt-offset 96
numactl --physcpubind=48-79,144-175 --membind=1 python -B test_cpu.py --output "$OUT" --smt-offset 0
```

精确 CPU 算术来自原项目 experiments/hetero 的 cpu.cpp、ampere.h，依次套用 cpu32.patch、cpu32_span.patch、cpu32_acc12.patch。保留 acc12 的 ampere.h 原始散列 caa99f57025cd916eb8b383a13cedee040c23b740c8972a6fb5ef5913408beb2。CPU 入口仅保留 W4 精确路径和单 NUMA 节点。

已有捕获数据时，在上面相同的 GPU、亲和和 NUMA 设置下执行以下单层回放。输入目录应包含 manifest.json 及记录 x、logits、ids、owners 和 y 的 npz 文件。只读不超过 32 行且有实际 miss 的记录。按原 owner 恢复一个专家三个单元的 W13/W2，GPU 槽位编号沿用捕获记录，地址由本算子重建，LRU 初始年龄置零。参考输出由独立进程的原 V3 库生成。每个形状交替测 GPU 回填、CPU 限 12 路和 CPU 限 128 路。CPU 模式按专家 ID 选择整组，故限额不意味着一定填满。

```bash
numactl --physcpubind=48-79,144-175 --membind=1 python -B test_capture.py --output "$OUT" --capture "$CAPTURE" --reference --lib "$GPU_REFERENCE"
numactl --physcpubind=48-79,144-175 --membind=1 python -B test_capture.py --output "$OUT" --capture "$CAPTURE"
```

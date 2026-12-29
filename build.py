"""Build the SM86 and CPU operators plus the host-only admission estimator."""
import argparse
import os
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import torch

PIN = "77154ca6116ae34cbfe314beef1016bde9b63989"
ROOT = Path(__file__).resolve().parent
CSRC = ROOT / "csrc"
TORCH = Path(torch.__file__).parent


def build(vllm, fa2, cutlass, out):
    if subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=vllm, text=True).strip() != PIN:
        raise SystemExit(f"Expected vLLM {PIN}")
    subprocess.run(["git", "diff", "--exit-code", "HEAD", "--", "csrc"], cwd=vllm, check=True)
    # vllm-project/flash-attention @ b273a02621d3c94bc747df67204f591b67f38fae
    fa_headers = ("block_info.h dropout.h flash.h flash_fwd_kernel.h kernel_traits.h "
               "mask.h namespace_config.h philox.cuh rotary.h softmax.h utils.h")
    digest = sha256(b"".join((fa2 / h).read_bytes() for h in fa_headers.split()))
    if digest.hexdigest() != "c1e457ffd4c33031ed1bdd31c73a78fa438504ce885bbf7ce470934d223f53d2":
        raise SystemExit("Expected the pinned vLLM FA2 headers")
    # Specialize the verified FA2 source only in the private build tree.
    for name in ("flash_fwd_kernel.h", "mask.h"):
        (out / name).write_bytes((fa2 / name).read_bytes())
    subprocess.run(["patch", "-p0", "-i", CSRC / "gqa.patch"], cwd=out, check=True)
    src = vllm / "csrc"
    dense = src / "quantization/marlin"
    moe = src / "moe/marlin_moe_wna16"
    # Patch build-local copies. Never change a shared upstream checkout.
    for name, folder in (("dense", dense), ("moe", moe)):
        (out / f"{name}.h").write_bytes((folder / "marlin_template.h").read_bytes())
    subprocess.run(["patch", "-p0", "-i", CSRC / "marlin.patch"], cwd=out, check=True)
    repack = (dense / "gptq_marlin_repack.cu").read_text()
    repack = repack.replace("STABLE_TORCH_LIBRARY_IMPL(_C,", "STABLE_TORCH_LIBRARY_IMPL(vmini,")
    # GPTQ INT4 with FP16 activations has exactly one valid packing layout.
    (out / "repack.cu").write_text("".join(
        line for line in repack.splitlines(keepends=True)
        if not line.startswith("  CALL_IF(") or line.strip() == "CALL_IF(4, false)"
    ))

    # Use only the kernel templates from the pinned sources. Compiling
    # their dispatchers also instantiates MLA, LoRA and unused model shapes.
    def templates(name, last, depth=1):
        text = (src / f"{name}.cu").read_text()
        end = text.index("\n}\n", text.index(last)) + 3
        return text[:end] + "}" * depth + "\n"

    (out / "norm.cuh").write_text(templates("layernorm_kernels", "fused_add_rms_norm_kernel("))
    (out / "rope.cuh").write_text(templates("pos_encoding_kernels", "void rotary_embedding_kernel("))
    (out / "routing.cuh").write_text(templates("moe/topk_softmax_kernels", "void topkGatingLauncherHelper(", 2))
    (out / "sum.cuh").write_text(templates("moe/moe_align_sum_kernels", "void moe_sum_vec_kernel(", 2))
    (out / "silu.cuh").write_text(templates("activation_kernels", "packed_silu_kernel("))
    cache = templates("cache_kernels", "void reshape_and_cache_flash_kernel(")
    # Skip the block-swap host functions before the first kernel namespace.
    cache = cache.replace('#include "concat_mla_q.cuh"', '')
    cache = cache[:cache.index("void swap_blocks(")] + cache[cache.index("namespace vllm {"):]
    (out / "kv.cuh").write_text(cache)

    includes = {
        out / "repack.cu": [dense],
        CSRC / "dense.cu": [dense],
        CSRC / "moe.cu": [moe, src / "moe"],
        CSRC / "attention.cu": [fa2, cutlass],
    }

    def compile_one(unit):
        obj = out / (unit.stem + ".o")
        headers = [src, out, TORCH / "include", *includes[unit]]
        flags = ["-DUSE_CUDA", "-DTORCH_TARGET_VERSION=0x020B000000000000ULL"]
        if unit.stem == "attention":
            flags += ["--use_fast_math", "-DFLASHATTENTION_DISABLE_DROPOUT"]
        print(unit.name, flush=True)
        subprocess.run(["nvcc", "-std=c++17", "-O3", "-arch=sm_86", "-Xcompiler=-fPIC",
                        "--expt-relaxed-constexpr", "--extended-lambda", *flags,
                        *[f"-I{p}" for p in headers], "-c", unit, "-o", obj], check=True)
        return obj

    with ThreadPoolExecutor(max_workers=len(includes)) as pool:
        objects = list(pool.map(compile_one, includes))
    cpu = out / "cpu.so"
    cxx = os.environ.get("CXX", "/opt/intel/oneapi/compiler/2025.1/bin/icpx")
    subprocess.run([cxx, "-std=c++17", "-O3", "-march=sapphirerapids", "-fp-model=precise",
                    "-fPIC", "-static-intel", "-shared", "-pthread", CSRC / "cpu/cpu.cpp",
                    "-Wl,-soname,cpu.so", "-o", cpu], check=True)
    lib = out / "ops.so"
    subprocess.run(["nvcc", "--shared", *objects, f"-L{TORCH / 'lib'}",
                    str(cpu), "-Xlinker", "-rpath", "-Xlinker", "$ORIGIN",
                    "-lcuda", "-ltorch_cpu", "-ltorch_cuda", "-lc10", "-lc10_cuda", "-o", lib], check=True)
    cost = out / "libcost.so"
    subprocess.run(["c++", "-std=c++17", "-O3", "-ffp-contract=off", "-fPIC", "-shared",
                    CSRC / "cost.cpp", "-o", cost], check=True)
    cost.replace(ROOT / "vmini/libcost.so")
    cpu.replace(ROOT / "vmini/cpu.so")
    lib.replace(ROOT / "vmini/ops.so")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("vllm", type=Path)
    parser.add_argument("fa2", type=Path, help="vLLM FlashAttention csrc/flash_attn/src")
    parser.add_argument("cutlass", type=Path, help="CUTLASS include directory")
    args = parser.parse_args()
    with TemporaryDirectory(dir=ROOT) as tmp:
        build(args.vllm, args.fa2, args.cutlass, Path(tmp))

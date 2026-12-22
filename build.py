"""Build only the CUDA operators used by the single-GPU Qwen3 MoE runner."""
import argparse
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
    src = vllm / "csrc"
    dense = src / "quantization/marlin"
    moe = src / "moe/marlin_moe_wna16"
    # Patch build-local copies. Never change a shared upstream checkout.
    for name, folder in (("dense", dense), ("moe", moe)):
        (out / f"{name}.h").write_bytes((folder / "marlin_template.h").read_bytes())
    subprocess.run(["patch", "-p0", "-i", CSRC / "marlin.patch"], cwd=out, check=True)
    repack = (dense / "gptq_marlin_repack.cu").read_text()
    (out / "repack.cu").write_text(repack.replace("STABLE_TORCH_LIBRARY_IMPL(_C,", "STABLE_TORCH_LIBRARY_IMPL(vmini,"))
    # Fixed vectorized FP16 normalization, independent of environment and M.
    norm = (src / "layernorm_kernels.cu").read_text()
    norm = norm.replace("vllm::vllm_is_batch_invariant()", "false")
    norm = norm.replace("((num_tokens < 256) ? 1024 : 256)", "256")
    (out / "norm.cu").write_text(norm)
    units = [src / f"{name}.cu" for name in (
        "pos_encoding_kernels", "cache_kernels",
        "activation_kernels", "moe/topk_softmax_kernels", "moe/moe_align_sum_kernels",
    )] + [out / "repack.cu", out / "norm.cu", CSRC / "bindings.cpp",
          CSRC / "dense.cu", CSRC / "moe.cu", CSRC / "attention.cu"]

    def compile_one(unit):
        obj = out / (unit.stem + ".o")
        headers = [src, out, TORCH / "include"]
        flags = ["-DUSE_CUDA", "-DENABLE_FP8", "-DTORCH_TARGET_VERSION=0x020B000000000000ULL"]
        if unit.stem in ("dense", "repack"):
            headers.append(dense)
        if unit.stem == "moe":
            headers.append(moe)
        if unit.stem == "attention":
            headers.extend([fa2, cutlass])
            flags += ["--use_fast_math", "-DFLASHATTENTION_DISABLE_DROPOUT"]
        print(unit.name, flush=True)
        subprocess.run(["nvcc", "-std=c++17", "-O3", "-arch=sm_86", "-Xcompiler=-fPIC",
                        "--expt-relaxed-constexpr", "--extended-lambda", *flags,
                        *[f"-I{p}" for p in headers], "-c", unit, "-o", obj], check=True)
        return obj

    with ThreadPoolExecutor(max_workers=6) as pool:
        objects = list(pool.map(compile_one, units))
    lib = out / "ops.so"
    subprocess.run(["nvcc", "--shared", *objects, f"-L{TORCH / 'lib'}",
                    "-ltorch_cpu", "-ltorch_cuda", "-lc10", "-lc10_cuda", "-o", lib], check=True)
    lib.replace(ROOT / "vmini/ops.so")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("vllm", type=Path)
    parser.add_argument("fa2", type=Path, help="vLLM FlashAttention csrc/flash_attn/src")
    parser.add_argument("cutlass", type=Path, help="CUTLASS include directory")
    args = parser.parse_args()
    with TemporaryDirectory(dir=ROOT) as tmp:
        build(args.vllm, args.fa2, args.cutlass, Path(tmp))

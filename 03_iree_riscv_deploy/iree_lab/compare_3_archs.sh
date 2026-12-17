#!/usr/bin/env bash
set -e
export PATH="/usr/lib/llvm-18/bin:$HOME/ai-compiler-lab/.venv/bin:$PATH"

rm -rf out_rvv out_neon out_sve2
mkdir -p out_rvv out_neon out_sve2

echo "=== [1/2] IREE 交叉编译 PyTorch FFN → RISC-V RVV 1.0 & Arm64 NEON ==="
iree-compile mini_ffn.mlir \
  --iree-hal-target-device=local \
  --iree-hal-local-target-device-backends=llvm-cpu \
  --iree-llvmcpu-target-triple=riscv64-unknown-linux-gnu \
  --iree-llvmcpu-target-cpu-features="+m,+a,+f,+d,+c,+v,+zvl256b" \
  --iree-hal-dump-executable-binaries-to=out_rvv \
  -o mini_ffn_rvv.vmfb

iree-compile mini_ffn.mlir \
  --iree-hal-target-device=local \
  --iree-hal-local-target-device-backends=llvm-cpu \
  --iree-llvmcpu-target-triple=aarch64-unknown-linux-gnu \
  --iree-llvmcpu-target-cpu-features="+neon" \
  --iree-hal-dump-executable-binaries-to=out_neon \
  -o mini_ffn_neon.vmfb

echo "=== [2/2] 你自研的 my-opt + LLVM 18 一键编译 MatMul → Arm64 SVE2 (正对此芯 P1 Cortex-A720!) ==="
../../02_mlir_cpp_pass/build/my-opt ../../02_mlir_cpp_pass/test/matmul_256.mlir \
  --convert-linalg-to-affine-loops \
  --my-matmul-opt="tile-size=64 interchange=true" \
  --lower-affine --convert-scf-to-cf --convert-arith-to-llvm \
  --convert-func-to-llvm --finalize-memref-to-llvm --reconcile-unrealized-casts \
| mlir-translate --mlir-to-llvmir \
| opt -mtriple=aarch64-linux-gnu -mcpu=cortex-a720 -mattr=+sve,+sve2 -O3 \
| llc -mtriple=aarch64-linux-gnu -mcpu=cortex-a720 -mattr=+sve,+sve2 -O3 -fp-contract=fast -o out_sve2/matmul_sve2.s

echo ""
echo "================================================================================"
echo "  三大顶级 SIMD 向量架构汇编横向同框对比（RISC-V RVV vs Arm NEON vs Arm SVE2）"
echo "================================================================================"

echo ""
echo "--- [架构 1] RISC-V RVV 1.0 (动态 vsetvli 控制向量长度 + vle32.v / vfmacc) ---"
llvm-objdump -d out_rvv/*.so | grep -E "vset|vle32|vfmacc|vfmadd" | head -n 6

echo ""
echo "--- [架构 2] Arm64 NEON (固定 128-bit 寄存器 v0.4s，1 次算 4 个 FP32) ---"
llvm-objdump -d out_neon/*.so | grep -E "\bfmla\b" | head -n 6

echo ""
echo "--- [架构 3] Arm64 SVE2 (可变长寄存器 z0.s + 谓词寄存器 p0 + whilelt，正对此芯 P1!) ---"
grep -E "whilelt|fmla\s+z|ld1w|st1w|ptrue|cntw" out_sve2/matmul_sve2.s | head -n 10

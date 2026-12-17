#!/usr/bin/env bash
set -e
export PATH="/usr/lib/llvm-18/bin:$PATH"
mkdir -p build/bench_bins

compile_variant() {
  local name="$1"
  local pass_flag="$2"
  local mattr="$3"

  ./build/my-opt test/matmul_256.mlir \
    --convert-linalg-to-affine-loops \
    ${pass_flag:+"$pass_flag"} \
    --lower-affine --convert-scf-to-cf --convert-arith-to-llvm \
    --convert-func-to-llvm --finalize-memref-to-llvm --reconcile-unrealized-casts \
  | mlir-translate --mlir-to-llvmir \
  | opt -mtriple=riscv64 -mattr=${mattr} -O3 \
  | llc -mtriple=riscv64 -mattr=${mattr} -O3 -fp-contract=fast -filetype=obj -o "build/bench_bins/${name}.o"

  riscv64-linux-gnu-gcc -O2 test/bench_256.c "build/bench_bins/${name}.o" -lm -static -o "build/bench_bins/${name}"
}

echo "=== 正在用你自研的 my-opt 交叉编译 5 个对比版本 (256x256 MatMul) ==="
compile_variant "v1_naive_scalar"     ""                                             "+m,+a,+f,+d,+c"
compile_variant "v2_rvv_no_tile"      ""                                             "+m,+a,+f,+d,+c,+v,+zvl256b"
compile_variant "v3_tile32_no_inter"  "--my-matmul-opt=tile-size=32 interchange=false" "+m,+a,+f,+d,+c,+v,+zvl256b"
compile_variant "v4_tile16_inter_on"  "--my-matmul-opt=tile-size=16 interchange=true"  "+m,+a,+f,+d,+c,+v,+zvl256b"
compile_variant "v5_tile32_inter_on"  "--my-matmul-opt=tile-size=32 interchange=true"  "+m,+a,+f,+d,+c,+v,+zvl256b"
compile_variant "v6_tile64_inter_on"  "--my-matmul-opt=tile-size=64 interchange=true"  "+m,+a,+f,+d,+c,+v,+zvl256b"

echo "=== 正在传到 Orange Pi RV2 真机开测 ==="
ssh rv2 "mkdir -p ~/ai-lab/m2_bench"
scp -q build/bench_bins/v* rv2:~/ai-lab/m2_bench/

echo ""
echo "================================================================================"
echo "  Orange Pi RV2 单核真机实测：你自研 my-opt C++ Pass 不同策略对比 (256x256)"
echo "================================================================================"
ssh rv2 'cd ~/ai-lab/m2_bench && \
  ./v1_naive_scalar     "1. Naive Scalar (无RVV)" && \
  ./v2_rvv_no_tile      "2. 仅开RVV (无my-opt)" && \
  ./v3_tile32_no_inter  "3. my-opt Tile=32 无重排" && \
  ./v4_tile16_inter_on  "4. my-opt Tile=16 + 重排" && \
  ./v5_tile32_inter_on  "5. my-opt Tile=32 + 重排" && \
  ./v6_tile64_inter_on  "6. my-opt Tile=64 + 重排"'
echo "================================================================================"

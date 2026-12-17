#!/usr/bin/env bash
set -e
export PATH="/usr/lib/llvm-18/bin:$PATH"
mkdir -p build

echo "[1/4] Building RISC-V RVV 1.0 libmyblas (1T & OpenMP 8T)..."
riscv64-linux-gnu-gcc -O3 -march=rv64gcv -mabi=lp64d -Iinclude -c src/sgemm_rvv.c -o build/sgemm_rvv_1t.o
riscv64-linux-gnu-ar rcs build/libmyblas_rvv_1t.a build/sgemm_rvv_1t.o
riscv64-linux-gnu-gcc -O3 -march=rv64gcv -mabi=lp64d -Iinclude bench/test_myblas.c build/libmyblas_rvv_1t.a -lm -static -o build/bench_rvv_1t

riscv64-linux-gnu-gcc -O3 -march=rv64gcv -mabi=lp64d -fopenmp -Iinclude -c src/sgemm_rvv.c -o build/sgemm_rvv_omp.o
riscv64-linux-gnu-ar rcs build/libmyblas_rvv_omp.a build/sgemm_rvv_omp.o
riscv64-linux-gnu-gcc -O3 -march=rv64gcv -mabi=lp64d -fopenmp -Iinclude bench/test_myblas.c build/libmyblas_rvv_omp.a -lm -static -o build/bench_rvv_omp

echo "[2/4] Building End-to-End MLIR (--my-matmul-to-ukernel) -> libmyblas_rvv_omp.a..."
../02_mlir_cpp_pass/build/my-opt ../02_mlir_cpp_pass/test/matmul_to_ukernel.mlir \
  --my-matmul-to-ukernel \
  --convert-arith-to-llvm --convert-func-to-llvm \
  --finalize-memref-to-llvm --reconcile-unrealized-casts \
| mlir-translate --mlir-to-llvmir \
| llc -mtriple=riscv64 -mattr=+m,+a,+f,+d,+c,+v,+zvl256b -O3 -filetype=obj -o build/mlir_ukernel_caller.o
riscv64-linux-gnu-gcc -O2 -fopenmp ../02_mlir_cpp_pass/test/bench_256.c build/mlir_ukernel_caller.o build/libmyblas_rvv_omp.a -lm -static -o build/bench_mlir_to_myblas

echo "[3/4] Building Arm64 NEON static library (libmyblas_neon.a)..."
clang-18 --target=aarch64-linux-gnu -ffreestanding -O3 -march=armv8-a+simd -Iinclude -c src/sgemm_neon.c -o build/sgemm_neon.o
llvm-ar-18 rcs build/libmyblas_neon.a build/sgemm_neon.o

echo "[4/4] Building Arm64 SVE2 static library (libmyblas_sve2.a)..."
clang-18 --target=aarch64-linux-gnu -ffreestanding -O3 -march=armv9-a+sve2 -Iinclude -c src/sgemm_sve2.c -o build/sgemm_sve2.o
llvm-ar-18 rcs build/libmyblas_sve2.a build/sgemm_sve2.o

echo "Done! All libraries and binaries built in ./build/"

# AI Compiler & Multi-Arch SIMD Microkernel Lab (MLIR / LLVM / IREE / RISC-V RVV 1.0 / Arm NEON & SVE2)

面向 **RISC-V RVV 1.0（Orange Pi RV2, 8 核 256-bit RVV）** 与 **Arm64（NEON / SVE2）** 的端到端 AI 编译优化、多架构 SIMD 微内核加速库开发与端侧大模型量化部署实战工程。

```mermaid
flowchart LR
    A["PyTorch / ONNX / Linalg IR"] --> B["01_quant_and_import\nLLM PTQ 量化 & 异常值剖析"]
    A --> C["02_mlir_cpp_pass (my-opt)\nTiling + Loop Interchange\nOpRewritePattern ukernel"]
    A --> D["03_iree_riscv_deploy\nIREE 算子融合 & 三架构编译"]
    C --> E["04_simd_accel_lib (libmyblas)\n手写 RVV 1.0 / NEON / SVE2 微内核"]
    B --> F["Orange Pi RV2 真机实测\n8 核 256-bit RVV 1.0 + Zvfh"]
    E --> F
```

---

## 一、 核心真机实测战绩（Orange Pi RV2 · 8 核 RISC-V Ky X1, 256-bit RVV 1.0）

### 1. 矩阵乘法 `256×256`（FP32）五级编译优化演进（误差全程 `0.00000 PASS`）

| 优化阶段 | 核心技术 | Orange Pi RV2 实测耗时 | 实测算力 | 综合加速比 |
| :--- | :--- | :---: | :---: | :---: |
| **1. Naive Scalar** | 无 Tiling、无 RVV（RV64GC 标量基准） | `316.58 ms` | `0.106 GFLOPS` | `1.0×` |
| **2. 仅开 LLVM RVV** | 不分块直接开 `+v,+zvl256b` | `185.55 ms` | `0.181 GFLOPS` | `1.7×` |
| **3. 自研 C++ MLIR `my-opt`** | 单核 `Tile=64` + 循环重排 (`i-j-k → i-k-j`) | `33.33 ms` | `1.007 GFLOPS` | **`9.5×`** |
| **4. 手写 `libmyblas` RVV (单核)** | `4×VL (m4, 32路)` 寄存器分块 + `KC=64` 缓存分块 | **`5.83 ms`** | **`5.753 GFLOPS`** | **🔥 `54.3×`** |
| **5. `MLIR ukernel → libmyblas` (8核)** | `--my-matmul-to-ukernel` 下沉 + OpenMP 8 核并行 | **🚀 `1.44 ms`** | **🚀 `23.382 GFLOPS`** | **💥 `220×`** |
| **6. `512×512` 大矩阵 (8核)** | `libmyblas_rvv_omp.a` 8 核满载 | `16.56 ms` | **`16.212 GFLOPS`** | 稳吃 8 核算力 |

> **典型编译调优闭环记录（`llvm-objdump` 定位自动向量化失效）**：
> - 在 `Tile=32 + 循环重排` 下实测出现性能回退（`97.61 ms`）。通过 `llvm-objdump -d` 拆解机器码定位到 **0 条 RVV 向量指令**——系 LLVM 18 后端代价模型对内层短循环（trip count=32）保守放弃向量化所致；
> - 在 MLIR 中端引入显式向量化 `--affine-super-vectorize="virtual-vector-size=16"` 强制生成 `vsetivli e32, m2` + `vfmacc.vf`，耗时立即砍半至 **`47.48 ms`（`2.06×` 提速）**；进一步扫描确定 `Tile=64` 无掩码开销并刷新单核 MLIR 最优解（`33.33 ms`）。

---

### 2. 多架构 SIMD 微内核加速库对比（`04_simd_accel_lib`）

| 静态库目标 | 芯片指令集 | 寄存器分块策略 | 反汇编核心向量指令验证 |
| :--- | :--- | :--- | :--- |
| `libmyblas_rvv_omp.a` | **RISC-V RVV 1.0** (`rv64gcv`) | `4 × VL (LMUL=m4)` = 128 累加器驻留 + OpenMP | `vsetvli e32, m4` / `vle32.v` / `vfmacc.vf` |
| `libmyblas_neon.a` | **Arm64 NEON** (`armv8-a+simd`) | `4 × 8`（8 根 128-bit `v` 寄存器 + 标量收尾） | `fmla v4.4s, v16.4s, v18.s[0]` |
| `libmyblas_sve2.a` | **Arm64 SVE2** (`armv9-a+sve2`) | `4 × svcntw()`（VLA 谓词循环，免标量收尾） | `whilelt p1.s` / `ld1w {z0.s}, p1/z` / `fmla z0.s, p1/m` |

---

### 3. IREE 端到端编译与算子融合剖析（`03_iree_riscv_deploy`）
- 将 PyTorch 2 层 FFN（`MatMul1 + Bias1 + ReLU + MatMul2 + Bias2` 共 5 算子）经 `ONNX → iree-import-onnx → iree-compile` 编译至 RISC-V RVV 1.0 与 Arm64 NEON：
  - **数值对齐**：PyTorch vs IREE 最大绝对误差 **`3×10⁻⁷` (PASS)**；
  - **自动算子融合**：5 个独立算子自动融合为 **2 个 Dispatch 内核**（消除中间 DRAM 访存）；
  - **跨架构向量化**：RISC-V 后端生成 `vsetvli e32, m4`（32 路 FP32 并行），Arm64 后端生成 `fmla v.4s`，单文件 `.vmfb` 仅 `274 KB`。

---

### 4. 端侧大模型 `Qwen2.5-0.5B-Instruct` PTQ 量化与 RV2 真机部署（`01_quant_and_import`）

#### (a) 手写 PTQ 量化精度与异常值救援（WSL2）
扫描定位 `model.layers.8.self_attn.q_proj` 存在 **`65.5×` 标准差**权重异常值：

| 量化方案 | 估算权重体积 | 困惑度 PPL（越低越好） | 现象结论 |
| :--- | :---: | :---: | :--- |
| FP32 原版基准 | `1976.1 MB` | `40.35` | 基准 |
| Per-Tensor INT8 | `630.2 MB` | `43.05` | 几乎无损 |
| Per-Tensor INT4 | `451.3 MB` | **`56,966,995.71`** | 异常值撑爆 Scale，输出完全乱码 |
| Per-Channel INT4 | `451.9 MB` | `107.16` | 恢复正常语言能力 |
| **Per-Group(128) INT4** | **`456.9 MB` (`4.3×` 压缩)** | **`52.05`** | 仅增 `5.6 MB` Scale 开销即救回精度 |

#### (b) Orange Pi RV2（8 核 + Clang 18 交叉编译 `rv64gcv_zfh_zvfh`）真机实测

| GGUF 精度 | 文件体积 | 首字预填充 `pp64` (Compute-bound) | 逐字生成 `tg64` (Memory-bound) |
| :--- | :---: | :---: | :---: |
| `FP16` | `1.17 GiB` | `22.22 t/s` (`1.00×`) | `7.02 t/s` (`1.00×`) |
| `Q8_0` (INT8) | `638.74 MiB` | `53.34 t/s` (`2.40×`) | `11.31 t/s` (`1.61×`) |
| **`Q4_0` (INT4)** | **`403.20 MiB`** | **🔥 `101.74 t/s` (`4.58×`)** | **🔥 `15.56 t/s` (`2.22×`)** |

---

## 二、 仓库目录结构

```text
ai-compiler-lab/
├── lessons/lesson01_mlir_rvv/     # MLIR Lowering 到 RISC-V RVV 1.0 入门基准 (128x128 17.1x 加速)
├── 01_quant_and_import/           # 模块 1：量化数学实验 (lab01) & Qwen2.5-0.5B 手写 PTQ 评测 (lab02)
├── 02_mlir_cpp_pass/              # 模块 2：Out-of-tree C++ MLIR 优化器 (my-opt)
│   ├── CMakeLists.txt
│   ├── src/
│   │   ├── my-opt.cpp             # 自定义优化器入口
│   │   ├── MatMulOptPass.*        # --my-matmul-opt (L1 Tiling + Loop Interchange)
│   │   └── MatMulToUkernelPass.*  # --my-matmul-to-ukernel (OpRewritePattern ukernel 下沉)
│   ├── test/                      # FileCheck 自动化回归测试 & 256x256 真机压测外壳
│   └── run_rv2_sweep.sh           # 一键交叉编译 6 变体并在 RV2 真机压测脚本
├── 03_iree_riscv_deploy/iree_lab/ # 模块 3：PyTorch->ONNX->IREE 端到端编译 & 三架构汇编对比
└── 04_simd_accel_lib/             # 模块 4：手写多架构 SIMD 加速库 (libmyblas)
    ├── include/myblas.h           # 统一 C-ABI & MLIR ukernel 接口
    ├── src/sgemm_rvv.c            # RISC-V RVV 1.0 (4xVL m4 + KC=64 + OpenMP)
    ├── src/sgemm_neon.c           # Arm64 NEON (4x8 寄存器分块)
    ├── src/sgemm_sve2.c           # Arm64 SVE2 (VLA 谓词循环)
    ├── bench/test_myblas.c        # 精度验证与 GFLOPS 压测框架
    └── build_all.sh               # 一键编译三架构静态库与 MLIR->ukernel 全链路二进制
```

---

## 三、 快速复现指南（Ubuntu 24.04 + LLVM/MLIR 18）

```bash
# 1. 编译自研 C++ MLIR 优化器并运行 FileCheck 回归测试
cd 02_mlir_cpp_pass
cmake -G Ninja -B build -DCMAKE_C_COMPILER=clang-18 -DCMAKE_CXX_COMPILER=clang++-18 \
  -DCMAKE_EXE_LINKER_FLAGS="-fuse-ld=lld-18" \
  -DMLIR_DIR=/usr/lib/llvm-18/lib/cmake/mlir -DLLVM_DIR=/usr/lib/llvm-18/lib/cmake/llvm
cmake --build build -j
./build/my-opt test/matmul_opt.mlir --convert-linalg-to-affine-loops \
  --my-matmul-opt="tile-size=32 interchange=true" | FileCheck test/matmul_opt.mlir
./build/my-opt test/matmul_to_ukernel.mlir --my-matmul-to-ukernel | FileCheck test/matmul_to_ukernel.mlir

# 2. 编译三架构手写 SIMD 加速库 (RVV 1.0 / Arm NEON / Arm SVE2) & MLIR ukernel 联调
cd ../04_simd_accel_lib
./build_all.sh

# 3. 运行 IREE 端到端编译与三大 SIMD 架构汇编同框对比
cd ../03_iree_riscv_deploy/iree_lab
python3 export_ffn.py
iree-import-onnx mini_ffn.onnx --opset-version 17 -o mini_ffn.mlir
./compare_3_archs.sh
```

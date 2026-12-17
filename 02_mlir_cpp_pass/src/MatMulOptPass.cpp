#include "MatMulOptPass.h"

#include "mlir/Dialect/Affine/Analysis/LoopAnalysis.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Affine/LoopUtils.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Pass/Pass.h"
#include "llvm/Support/raw_ostream.h"
#include <vector>

using namespace mlir;
using namespace mlir::affine;

namespace {

/// 我们亲手写的第一个 C++ MLIR 优化 Pass！
/// 功能：自动扫描函数里的 3 层嵌套矩阵乘法循环 (i, j, k)，
///      1) 先做 Tiling 分块（适配 L1 Cache，对抗内存墙）
///      2) 再把内层循环从 i-j-k 重排成 i-k-j（让内存按行连续访问，吃满缓存行！）
struct MatMulOptPass
    : public PassWrapper<MatMulOptPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(MatMulOptPass)

  MatMulOptPass() = default;
  MatMulOptPass(const MatMulOptPass &other) : PassWrapper(other) {}

  Option<unsigned> tileSize{
      *this, "tile-size",
      llvm::cl::desc("L1 Cache 分块大小 (默认 32，可调成 16 / 32 / 64 做实验)"),
      llvm::cl::init(32)};

  Option<bool> enableInterchange{
      *this, "interchange",
      llvm::cl::desc("是否把内层循环从 i-j-k 重排成 i-k-j (默认开启)"),
      llvm::cl::init(true)};

  StringRef getArgument() const final { return "my-matmul-opt"; }
  StringRef getDescription() const final {
    return "Custom C++ MLIR Pass: MatMul L1-Cache Tiling + Loop Interchange (i-j-k -> i-k-j)";
  }

  void runOnOperation() override {
    func::FuncOp func = getOperation();

    // 第 1 步：收集函数中最外层的完美 3 层嵌套 affine.for 循环 (i -> j -> k)
    std::vector<SmallVector<AffineForOp, 6>> bands;
    getTileableBands(func, &bands);

    for (auto &band : bands) {
      if (band.size() < 3)
        continue;

      // 取最内层的 3 维循环 (i, j, k)
      SmallVector<AffineForOp, 3> targetBand(band.end() - 3, band.end());

      // 第 2 步：对 3 维循环统一做 Tiling 分块（每维步长 = tileSize）
      SmallVector<unsigned, 3> tileSizes(3, tileSize);
      SmallVector<AffineForOp, 6> tiledNest;
      if (failed(tilePerfectlyNested(targetBand, tileSizes, &tiledNest))) {
        llvm::errs() << "[my-matmul-opt] Tiling skipped on a loop band.\n";
        continue;
      }

      // 分块后变成了 6 层循环: [i_out, j_out, k_out, i_in, j_in, k_in]
      // 第 3 步：如果开启了循环重排，把内层 (j_in, k_in) 交换成 (k_in, j_in)！
      // 原因：原来的 B[k, j] 按列跳着读内存（Cache Miss 极高），
      //      交换后最内层是 j_in，B[k, j] 和 C[i, j] 全变成连续按行读，完美触发 RVV 向量化！
      if (enableInterchange && tiledNest.size() == 6) {
        SmallVector<AffineForOp, 2> innerPair = {tiledNest[4], tiledNest[5]};
        if (isValidLoopInterchangePermutation(innerPair, {1, 0})) {
          permuteLoops(innerPair, {1, 0});
        }
      }
    }
  }
};

} // namespace

namespace mycompiler {

std::unique_ptr<mlir::Pass> createMatMulOptPass() {
  return std::make_unique<MatMulOptPass>();
}

void registerMatMulOptPass() {
  PassRegistration<MatMulOptPass>();
}

} // namespace mycompiler

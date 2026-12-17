#include "MatMulToUkernelPass.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

using namespace mlir;

namespace {

/// MLIR 最核心的图改写写法：继承 OpRewritePattern<T>！
/// 模拟工业界 IREE ukernel 架构：
/// 匹配静态形状的 linalg.matmul，将其改写为调用手写 SIMD 加速库微内核：
///   func.call @my_sgemm_ukernel(%A_dyn, %B_dyn, %C_dyn, %M, %N, %K)
struct MatmulToUkernelPattern : public OpRewritePattern<linalg::MatmulOp> {
  using OpRewritePattern<linalg::MatmulOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(linalg::MatmulOp op,
                                PatternRewriter &rewriter) const override {
    // 1. 只匹配已经 bufferize 完的 memref 形式 (3 个操作数: A, B, C)
    if (!op.hasPureBufferSemantics())
      return failure();

    Value A = op.getDpsInputOperand(0)->get();
    Value B = op.getDpsInputOperand(1)->get();
    Value C = op.getDpsInitOperand(0)->get();

    auto aType = dyn_cast<MemRefType>(A.getType());
    auto bType = dyn_cast<MemRefType>(B.getType());
    auto cType = dyn_cast<MemRefType>(C.getType());
    if (!aType || !bType || !cType)
      return failure();
    if (!aType.getElementType().isF32() || !aType.hasStaticShape() ||
        !bType.hasStaticShape() || !cType.hasStaticShape())
      return failure();

    int64_t M = aType.getShape()[0];
    int64_t K = aType.getShape()[1];
    int64_t N = bType.getShape()[1];

    Location loc = op.getLoc();
    ModuleOp module = op->getParentOfType<ModuleOp>();
    constexpr StringRef kUkernelName = "my_sgemm_ukernel";

    // 统一转成动态 2D memref<?x?xf32>，这样 1 个加速库函数可通吃任意尺寸矩阵！
    auto dyn2DType =
        MemRefType::get({ShapedType::kDynamic, ShapedType::kDynamic},
                        rewriter.getF32Type());
    auto i64Type = rewriter.getI64Type();

    // 2. 如果模块里还没有声明 @my_sgemm_ukernel，自动插入外部函数声明
    if (!module.lookupSymbol<func::FuncOp>(kUkernelName)) {
      PatternRewriter::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointToStart(module.getBody());
      auto fnType = rewriter.getFunctionType(
          {dyn2DType, dyn2DType, dyn2DType, i64Type, i64Type, i64Type}, {});
      auto fnDecl = rewriter.create<func::FuncOp>(loc, kUkernelName, fnType);
      fnDecl.setPrivate();
    }

    // 3. 把静态 memref<MxKxf32> cast 成动态 memref<?x?xf32>，并生成 M/N/K 常量
    Value aCast = rewriter.create<memref::CastOp>(loc, dyn2DType, A);
    Value bCast = rewriter.create<memref::CastOp>(loc, dyn2DType, B);
    Value cCast = rewriter.create<memref::CastOp>(loc, dyn2DType, C);

    Value cM = rewriter.create<arith::ConstantIntOp>(loc, M, 64);
    Value cN = rewriter.create<arith::ConstantIntOp>(loc, N, 64);
    Value cK = rewriter.create<arith::ConstantIntOp>(loc, K, 64);

    // 4. 插入对外部 SIMD 加速库微内核的调用，并删掉原来的 linalg.matmul！
    rewriter.create<func::CallOp>(
        loc, kUkernelName, TypeRange{},
        ValueRange{aCast, bCast, cCast, cM, cN, cK});
    rewriter.eraseOp(op);

    return success();
  }
};

struct MatMulToUkernelPass
    : public PassWrapper<MatMulToUkernelPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(MatMulToUkernelPass)

  StringRef getArgument() const final { return "my-matmul-to-ukernel"; }
  StringRef getDescription() const final {
    return "Custom OpRewritePattern Pass: Lower linalg.matmul to external SIMD ukernel call (@my_sgemm_ukernel)";
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<arith::ArithDialect, func::FuncDialect,
                    memref::MemRefDialect>();
  }

  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    patterns.add<MatmulToUkernelPattern>(&getContext());
    if (failed(applyPatternsAndFoldGreedily(getOperation(), std::move(patterns))))
      signalPassFailure();
  }
};

} // namespace

namespace mycompiler {

std::unique_ptr<mlir::Pass> createMatMulToUkernelPass() {
  return std::make_unique<MatMulToUkernelPass>();
}

void registerMatMulToUkernelPass() {
  PassRegistration<MatMulToUkernelPass>();
}

} // namespace mycompiler

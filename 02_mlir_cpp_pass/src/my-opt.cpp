#include "MatMulOptPass.h"
#include "MatMulToUkernelPass.h"

#include "mlir/InitAllDialects.h"
#include "mlir/InitAllPasses.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"

int main(int argc, char **argv) {
  mlir::registerAllPasses();
  // 注册我们亲手写的 2 个 C++ MLIR 优化 Pass！
  mycompiler::registerMatMulOptPass();
  mycompiler::registerMatMulToUkernelPass();

  mlir::DialectRegistry registry;
  mlir::registerAllDialects(registry);

  return mlir::asMainReturnCode(
      mlir::MlirOptMain(argc, argv, "My Custom AI Compiler Optimizer (my-opt)\n", registry));
}

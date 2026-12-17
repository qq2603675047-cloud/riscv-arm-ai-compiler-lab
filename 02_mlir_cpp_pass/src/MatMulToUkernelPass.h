#pragma once
#include "mlir/Pass/Pass.h"
#include <memory>

namespace mycompiler {
std::unique_ptr<mlir::Pass> createMatMulToUkernelPass();
void registerMatMulToUkernelPass();
} // namespace mycompiler

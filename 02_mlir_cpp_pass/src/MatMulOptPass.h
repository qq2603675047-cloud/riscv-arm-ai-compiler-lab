#pragma once
#include "mlir/Pass/Pass.h"
#include <memory>

namespace mycompiler {
std::unique_ptr<mlir::Pass> createMatMulOptPass();
void registerMatMulOptPass();
} // namespace mycompiler

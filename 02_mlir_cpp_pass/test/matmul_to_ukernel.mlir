// RUN: ../build/my-opt %s --my-matmul-to-ukernel | FileCheck %s

// CHECK: func.func private @my_sgemm_ukernel(memref<?x?xf32>, memref<?x?xf32>, memref<?x?xf32>, i64, i64, i64)
// CHECK-LABEL: func.func @matmul
// CHECK-NOT: linalg.matmul
// CHECK-DAG: %[[C256:.*]] = arith.constant 256 : i64
// CHECK: %[[A:.*]] = memref.cast %arg0 : memref<256x256xf32> to memref<?x?xf32>
// CHECK: %[[B:.*]] = memref.cast %arg1 : memref<256x256xf32> to memref<?x?xf32>
// CHECK: %[[C:.*]] = memref.cast %arg2 : memref<256x256xf32> to memref<?x?xf32>
// CHECK: call @my_sgemm_ukernel(%[[A]], %[[B]], %[[C]], %[[C256]], %[[C256]], %[[C256]])
func.func @matmul(
    %A: memref<256x256xf32> {llvm.noalias},
    %B: memref<256x256xf32> {llvm.noalias},
    %C: memref<256x256xf32> {llvm.noalias}) {
  linalg.matmul ins(%A, %B : memref<256x256xf32>, memref<256x256xf32>)
                outs(%C : memref<256x256xf32>)
  return
}

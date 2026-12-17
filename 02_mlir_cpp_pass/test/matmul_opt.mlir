// RUN: ../build/my-opt %s --convert-linalg-to-affine-loops --my-matmul-opt="tile-size=32 interchange=true" | FileCheck %s

// CHECK-LABEL: func.func @matmul
// 验证外层 3 个 Tiling 循环步长为 32：
// CHECK: affine.for %[[I0:.*]] = 0 to 128 step 32
// CHECK:   affine.for %[[J0:.*]] = 0 to 128 step 32
// CHECK:     affine.for %[[K0:.*]] = 0 to 128 step 32
// 验证内层循环已重排成 i_in -> k_in -> j_in（最内层是 j_in，连续访问 B[k, j] 和 C[i, j]！）：
// CHECK:       affine.for %[[I1:.*]] = #map(%[[I0]]) to #map1(%[[I0]])
// CHECK:         affine.for %[[K1:.*]] = #map(%[[K0]]) to #map1(%[[K0]])
// CHECK:           affine.for %[[J1:.*]] = #map(%[[J0]]) to #map1(%[[J0]])
// CHECK:             affine.load %arg0[%[[I1]], %[[K1]]]
// CHECK:             affine.load %arg1[%[[K1]], %[[J1]]]
// CHECK:             affine.load %arg2[%[[I1]], %[[J1]]]
func.func @matmul(
    %A: memref<128x128xf32> {llvm.noalias},
    %B: memref<128x128xf32> {llvm.noalias},
    %C: memref<128x128xf32> {llvm.noalias}) {
  linalg.matmul ins(%A, %B : memref<128x128xf32>, memref<128x128xf32>)
                outs(%C : memref<128x128xf32>)
  return
}

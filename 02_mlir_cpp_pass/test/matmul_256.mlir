func.func @matmul(
    %A: memref<256x256xf32> {llvm.noalias},
    %B: memref<256x256xf32> {llvm.noalias},
    %C: memref<256x256xf32> {llvm.noalias}) {
  linalg.matmul ins(%A, %B : memref<256x256xf32>, memref<256x256xf32>)
                outs(%C : memref<256x256xf32>)
  return
}

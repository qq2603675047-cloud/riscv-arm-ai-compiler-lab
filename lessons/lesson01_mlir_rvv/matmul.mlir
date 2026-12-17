// 第 1 课实验文件：128x128 矩阵乘法 C += A * B
// memref<128x128xf32> 表示 128 行 128 列的 FP32 浮点内存缓冲区
// {llvm.noalias} 告诉编译器 A、B、C 三块内存互不重叠，放心做向量化优化
func.func @matmul(
    %A: memref<128x128xf32> {llvm.noalias},
    %B: memref<128x128xf32> {llvm.noalias},
    %C: memref<128x128xf32> {llvm.noalias}) {
  linalg.matmul ins(%A, %B : memref<128x128xf32>, memref<128x128xf32>)
                outs(%C : memref<128x128xf32>)
  return
}

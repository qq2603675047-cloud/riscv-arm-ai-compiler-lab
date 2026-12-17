"""
模块 1 · 第 1 课：亲手看懂大模型 PTQ 量化核心数学
覆盖：
  1. 对称量化 (Symmetric) vs 非对称量化 (Asymmetric)
  2. INT8 vs INT4 量化误差对比
  3. 异常值 (Outlier) 破坏实验：Per-Tensor vs Per-Channel vs Per-Group (Group=32)
"""
import argparse
import numpy as np


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    a_flat = a.reshape(-1).astype(np.float64)
    b_flat = b.reshape(-1).astype(np.float64)
    denom = np.linalg.norm(a_flat) * np.linalg.norm(b_flat) + 1e-12
    return float(np.dot(a_flat, b_flat) / denom)


def quant_symmetric_per_tensor(x: np.ndarray, bits: int = 8):
    """整个张量共用 1 个 Scale（最简单，但最怕异常值！）"""
    qmax = (1 << (bits - 1)) - 1  # INT8 -> 127, INT4 -> 7
    scale = np.max(np.abs(x)) / qmax + 1e-12
    q = np.clip(np.round(x / scale), -qmax, qmax).astype(np.int32)
    x_hat = q.astype(np.float32) * scale
    return q, scale, x_hat


def quant_symmetric_per_channel(x: np.ndarray, bits: int = 8):
    """按行(通道)分别算 Scale：把异常值的破坏力锁死在它自己那一行！"""
    qmax = (1 << (bits - 1)) - 1
    scales = np.max(np.abs(x), axis=1, keepdims=True) / qmax + 1e-12
    q = np.clip(np.round(x / scales), -qmax, qmax).astype(np.int32)
    x_hat = q.astype(np.float32) * scales
    return q, scales, x_hat


def quant_symmetric_per_group(x: np.ndarray, bits: int = 4, group_size: int = 32):
    """分组量化(GPTQ/AWQ/GGUF INT4 的灵魂)：每 group_size 个数共用 1 个 Scale！"""
    rows, cols = x.shape
    assert cols % group_size == 0, f"cols ({cols}) must be divisible by group_size ({group_size})"
    qmax = (1 << (bits - 1)) - 1
    x_g = x.reshape(rows, cols // group_size, group_size)
    scales = np.max(np.abs(x_g), axis=-1, keepdims=True) / qmax + 1e-12
    q = np.clip(np.round(x_g / scales), -qmax, qmax).astype(np.int32)
    x_hat = (q.astype(np.float32) * scales).reshape(rows, cols)
    return q, scales, x_hat


def quant_asymmetric_per_tensor(x: np.ndarray, bits: int = 8):
    """非对称量化（带零点 Zero-Point）：专门拯救 ReLU 等单边非负激活值！"""
    qmin, qmax = 0, (1 << bits) - 1  # UINT8: [0, 255]
    x_min, x_max = float(np.min(x)), float(np.max(x))
    scale = (x_max - x_min) / (qmax - qmin) + 1e-12
    zero_point = int(np.clip(np.round(-x_min / scale), qmin, qmax))
    q = np.clip(np.round(x / scale) + zero_point, qmin, qmax).astype(np.int32)
    x_hat = (q - zero_point).astype(np.float32) * scale
    return q, scale, zero_point, x_hat


def report(name: str, orig: np.ndarray, recon: np.ndarray, num_scales: int):
    mse = float(np.mean((orig - recon) ** 2))
    max_err = float(np.max(np.abs(orig - recon)))
    cos = cosine_sim(orig, recon)
    # 看看正常小权重（排除异常值本身）有多少被压成了 0
    zero_ratio = float(np.mean(recon == 0.0)) * 100.0
    print(f"{name:<28} | MSE: {mse:10.6f} | CosSim: {cos:.6f} | 归零率: {zero_ratio:5.1f}% | Scale数: {num_scales}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bits", type=int, default=8, choices=[4, 8], help="量化位宽 (8 或 4)")
    parser.add_argument("--outlier", type=float, default=0.0, help="向矩阵注入1个异常值的大小 (如 0.0 或 100.0)")
    parser.add_argument("--group-size", type=int, default=32, help="Per-Group 分组大小")
    args = parser.parse_args()

    np.random.seed(42)
    # 模拟一层 LLM 线性层权重 W (64 x 128)，服从标准正态分布 N(0, 0.5)
    W = np.random.normal(0.0, 0.5, size=(64, 128)).astype(np.float32)
    if args.outlier > 0:
        W[0, 0] = args.outlier  # 只注入 1 个“捣乱的异常值”！

    print("=" * 98)
    print(f"实验配置: 权重矩阵 W=(64x128) | 目标位宽: INT{args.bits} | 注入异常值: {args.outlier}")
    print("=" * 98)

    _, _, hat_t = quant_symmetric_per_tensor(W, bits=args.bits)
    report(f"1. Per-Tensor  INT{args.bits}", W, hat_t, num_scales=1)

    _, _, hat_c = quant_symmetric_per_channel(W, bits=args.bits)
    report(f"2. Per-Channel INT{args.bits}", W, hat_c, num_scales=W.shape[0])

    _, _, hat_g = quant_symmetric_per_group(W, bits=args.bits, group_size=args.group_size)
    report(f"3. Per-Group({args.group_size}) INT{args.bits}", W, hat_g, num_scales=(W.size // args.group_size))

    # 额外对比：模拟 ReLU 后的单边非负激活值 [0, +inf)
    print("\n--- 额外实验：模拟 ReLU 输出激活值（全部 >= 0），对比 对称 vs 非对称 INT8 ---")
    act = np.maximum(0.0, np.random.normal(0.0, 1.0, size=(64, 128)).astype(np.float32))
    _, _, hat_sym = quant_symmetric_per_tensor(act, bits=8)
    _, _, zp, hat_asym = quant_asymmetric_per_tensor(act, bits=8)
    report("A. 对称量化   INT8 (浪费一半刻度)", act, hat_sym, num_scales=1)
    report(f"B. 非对称量化 UINT8 (ZP={zp})", act, hat_asym, num_scales=1)


if __name__ == "__main__":
    main()

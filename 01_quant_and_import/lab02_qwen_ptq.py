"""
模块 1 · 第 2 课：真大模型 Qwen2.5-0.5B-Instruct 手写 PTQ 量化实战
对比：FP32 原版 vs Per-Tensor INT8/INT4 vs Per-Channel INT4 vs Per-Group(128) INT4
指标：理论权重体积(MB) | 困惑度 PPL(越低越好) | 真实中文生成效果
"""
import argparse
import copy
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
LOCAL_DIR = Path(__file__).parent / "models" / "Qwen2.5-0.5B-Instruct"

EVAL_TEXT = (
    "人工智能编译器负责将高层深度学习框架（如 PyTorch、ONNX）构建的计算图，"
    "通过多级中间表示（MLIR）进行算子融合、分块优化、循环重排与 SIMD 向量化，"
    "最终生成面向 CPU、GPU 或 RISC-V RVV 向量处理器的高效机器码。"
    "在端侧芯片上，由于主内存带宽有限，大语言模型推理往往受限于内存墙，"
    "因此采用 PTQ 后训练量化将 FP32 权重压缩至 INT8 或 INT4，能够显著降低访存带宽压力。"
)

PROMPT_TEXT = "用一句话通俗解释什么是AI编译器："


@torch.no_grad()
def fake_quant_weight(w: torch.Tensor, bits: int, mode: str, group_size: int = 128) -> torch.Tensor:
    """用我们在第 1 课学的纯数学公式，对真实 LLM 线性层权重做对称量化 + 反量化"""
    qmax = (1 << (bits - 1)) - 1  # INT8 -> 127, INT4 -> 7

    if mode == "per_tensor":
        scale = w.abs().max() / qmax + 1e-12
        q = torch.clamp(torch.round(w / scale), -qmax, qmax)
        return q * scale

    elif mode == "per_channel":
        # 权重形状 [out_features, in_features]，按每一行 (out_channel) 独立算 Scale
        scale = w.abs().amax(dim=1, keepdim=True) / qmax + 1e-12
        q = torch.clamp(torch.round(w / scale), -qmax, qmax)
        return q * scale

    elif mode == "per_group":
        # 工业界 GPTQ / AWQ / GGUF Q4 核心：每 group_size 个权重共用 1 个 Scale
        out_f, in_f = w.shape
        if in_f % group_size != 0:
            # 极少数不能整除的层退回 per_channel
            scale = w.abs().amax(dim=1, keepdim=True) / qmax + 1e-12
            return torch.clamp(torch.round(w / scale), -qmax, qmax) * scale
        w_g = w.view(out_f, in_f // group_size, group_size)
        scale = w_g.abs().amax(dim=-1, keepdim=True) / qmax + 1e-12
        q = torch.clamp(torch.round(w_g / scale), -qmax, qmax)
        return (q * scale).view(out_f, in_f)

    else:
        raise ValueError(f"Unknown mode: {mode}")


def load_model():
    src = str(LOCAL_DIR) if LOCAL_DIR.exists() else MODEL_ID
    print(f"正在加载模型 ({src})...")
    tokenizer = AutoTokenizer.from_pretrained(src)
    model = AutoModelForCausalLM.from_pretrained(src, dtype=torch.float32)
    model.eval()
    return tokenizer, model


def inspect_model(model: nn.Module):
    total_params = sum(p.numel() for p in model.parameters())
    linear_layers = [(n, m) for n, m in model.named_modules() if isinstance(m, nn.Linear) and "lm_head" not in n]
    linear_params = sum(m.weight.numel() for _, m in linear_layers)

    print("\n" + "=" * 88)
    print(f"模型总览: {MODEL_ID}")
    print("=" * 88)
    print(f"总参数量        : {total_params / 1e6:.2f} M ({total_params / 1e9:.3f} B)")
    print(f"Transformer线性层: {len(linear_layers)} 层 (占总参数 {linear_params / total_params * 100:.1f}%)")
    print(f"理论权重体积    : FP32 = {total_params*4/1e6:.0f} MB | FP16 = {total_params*2/1e6:.0f} MB "
          f"| INT8 = {total_params*1/1e6:.0f} MB | INT4 ≈ {total_params*0.55/1e6:.0f} MB")

    # 扫描真实 LLM 里的“异常值大户” (max(|W|) / std(W) 越大说明异常值越极端！)
    ratios = []
    for name, mod in linear_layers:
        w = mod.weight.data
        mx = float(w.abs().max())
        sd = float(w.std()) + 1e-12
        ratios.append((mx / sd, mx, sd, name, tuple(w.shape)))
    ratios.sort(reverse=True)

    print("\n--- 扫描 Qwen2.5-0.5B 真实权重里“异常值最极端”的 Top 5 线性层 ---")
    for ratio, mx, sd, name, shape in ratios[:5]:
        print(f"  {name:<42} shape={str(shape):<14} | max={mx:6.3f} | std={sd:.4f} | max/std={ratio:5.1f}x")
    print("=" * 88)


@torch.no_grad()
def compute_ppl(model: nn.Module, tokenizer) -> float:
    enc = tokenizer(EVAL_TEXT, return_tensors="pt")
    out = model(**enc, labels=enc["input_ids"])
    return math.exp(float(out.loss))


@torch.no_grad()
def sample_generate(model: nn.Module, tokenizer, max_new_tokens: int = 36) -> str:
    messages = [{"role": "user", "content": PROMPT_TEXT}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    enc = tokenizer(text, return_tensors="pt")
    out_ids = model.generate(
        **enc,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
    )
    gen_ids = out_ids[0][enc["input_ids"].shape[1]:]
    return tokenizer.decode(gen_ids, skip_special_tokens=True).replace("\n", " ").strip()


def estimate_weight_mb(model: nn.Module, bits: int, mode: str, group_size: int = 128) -> float:
    """估算：量化层按 bits + FP16 scale 存盘，其余层(Embedding/LN/lm_head)按 FP16 存盘"""
    total_bytes = 0.0
    quantized_ids = set()
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and "lm_head" not in name:
            w = mod.weight
            quantized_ids.add(id(w))
            n = w.numel()
            if bits == 32:
                total_bytes += n * 4
            else:
                total_bytes += n * (bits / 8.0)
                if mode == "per_tensor":
                    total_bytes += 2
                elif mode == "per_channel":
                    total_bytes += w.shape[0] * 2
                elif mode == "per_group":
                    total_bytes += (n / group_size) * 2
    for p in model.parameters():
        if id(p) not in quantized_ids:
            total_bytes += p.numel() * (4 if bits == 32 else 2)
    return total_bytes / 1e6


def run_benchmark(tokenizer, base_model: nn.Module, group_size: int):
    # 备份原始线性层权重，避免反复复制整模型占内存
    orig_weights = {
        name: mod.weight.data.clone()
        for name, mod in base_model.named_modules()
        if isinstance(mod, nn.Linear) and "lm_head" not in name
    }

    configs = [
        ("1. FP32 原版基准", 32, "none"),
        ("2. Per-Tensor  INT8", 8, "per_tensor"),
        ("3. Per-Tensor  INT4", 4, "per_tensor"),
        ("4. Per-Channel INT4", 4, "per_channel"),
        (f"5. Per-Group({group_size}) INT4", 4, "per_group"),
    ]

    print("\n" + "=" * 100)
    print(f"真模型量化对比评测: {MODEL_ID} (group_size={group_size})")
    print("提示: PPL(困惑度)越低说明模型越聪明，越高说明量化把模型搞傻了！")
    print("=" * 100)

    for label, bits, mode in configs:
        t0 = time.time()
        # 还原并应用当前量化策略
        for name, mod in base_model.named_modules():
            if name in orig_weights:
                if bits == 32:
                    mod.weight.data.copy_(orig_weights[name])
                else:
                    mod.weight.data.copy_(fake_quant_weight(orig_weights[name], bits, mode, group_size))

        ppl = compute_ppl(base_model, tokenizer)
        ans = sample_generate(base_model, tokenizer, max_new_tokens=36)
        size_mb = estimate_weight_mb(base_model, bits, mode, group_size)
        dt = time.time() - t0
        print(f"\n[{label}]  估算体积: {size_mb:6.1f} MB | PPL: {ppl:8.2f} | 耗时: {dt:.1f}s")
        print(f"  模型回答: {ans}")

    print("\n" + "=" * 100)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inspect", action="store_true", help="只检查模型结构与真实异常值分布")
    parser.add_argument("--eval", action="store_true", help="运行 5 种量化方案的 PPL 与真实生成对比")
    parser.add_argument("--group-size", type=int, default=128, help="Per-Group 分组大小 (默认 128，可改成 32 或 64 对比)")
    args = parser.parse_args()

    tokenizer, model = load_model()
    if args.inspect or not args.eval:
        inspect_model(model)
    if args.eval:
        run_benchmark(tokenizer, model, args.group_size)


if __name__ == "__main__":
    main()

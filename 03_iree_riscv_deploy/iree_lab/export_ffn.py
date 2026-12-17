import numpy as np
import torch
import torch.nn as nn

torch.manual_seed(42)

class MiniFFN(nn.Module):
    """标准神经网络块: y = ReLU(X @ W1 + b1) @ W2 + b2 (方便观察 IREE 算子融合!)"""
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(128, 256)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(256, 128)

    def forward(self, x):
        return self.fc2(self.relu(self.fc1(x)))

model = MiniFFN().eval()
x = torch.randn(32, 128, dtype=torch.float32)

# 保存输入与 PyTorch 基准输出，用于和 IREE 推理结果做数值对齐校验
with torch.no_grad():
    y_ref = model(x).numpy()
np.save("input_x.npy", x.numpy())
np.save("ref_y.npy", y_ref)

torch.onnx.export(
    model, (x,), "mini_ffn.onnx",
    input_names=["x"], output_names=["y"],
    opset_version=17,
    dynamo=False,
)
print(f"Exported mini_ffn.onnx | Input: {x.shape} | Ref Output: {y_ref.shape} | Sample y[0,:4]: {y_ref[0,:4]}")

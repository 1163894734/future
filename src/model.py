import torch
import torch.nn as nn
from ultralytics import YOLO
from ultralytics.nn.backbone import Conv

class FeatureFusionYOLOv8(nn.Module):
    def __init__(self, base_model):
        super().__init__()
        # 替换第一层卷积（适配6通道输入）
        self.conv0 = Conv(6, 32, 3, 2)  # 原始3→32 → 6→32
        # 复用YOLOv8-S的Backbone/Neck/Head
        self.backbone = nn.Sequential(
            self.conv0,
            *list(base_model.model.children())[0][1:],  # 跳过原始第一层卷积
            *list(base_model.model.children())[1:-2]     # Neck前的层
        )
        self.neck = list(base_model.model.children())[-2]
        self.head = list(base_model.model.children())[-1]

    def forward(self, x):
        x = self.backbone(x)
        x = self.neck(x)
        return self.head(x)

# 测试模型（可选）
if __name__ == '__main__':
    # 加载基础YOLOv8-S
    base_model = YOLO('yolov8s.pt').model
    # 构建融合模型
    fusion_model = FeatureFusionYOLOv8(base_model)
    # 测试输入：6通道 (1,6,640,640)
    test_input = torch.randn(1, 6, 640, 640)
    output = fusion_model(test_input)
    print(f"模型输出形状：{[o.shape for o in output]}")
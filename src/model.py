import torch
import torch.nn as nn
from ultralytics import YOLO
from ultralytics.nn.modules import Conv

class FeatureFusionYOLOv8(nn.Module):
    def __init__(self, base_model):
        super().__init__()
        # 替换第一层卷积（适配6通道输入）
        self.conv0 = Conv(6, 32, 3, 2)  # 原始3→32 → 6→32
        
        # 正确拆分YOLOv8的层：仅替换backbone的第一层，保留其余结构
        # base_model.model的结构：[backbone, neck, head]
        self.backbone = nn.Sequential(
            self.conv0,  # 替换原backbone的第一层卷积
            *list(base_model.model[0].children())[1:]  # 保留原backbone的剩余层
        )
        self.neck = base_model.model[1]  # 完整复用neck
        self.head = base_model.model[2]  # 完整复用head

    def forward(self, x):
        x = self.backbone(x)  # 输出多尺度特征图列表（符合neck的输入要求）
        x = self.neck(x)
        return self.head(x)

# 测试模型（可选）
if __name__ == '__main__':
    base_model = YOLO('yolov8s.pt').model
    fusion_model = FeatureFusionYOLOv8(base_model)
    test_input = torch.randn(1, 6, 640, 640)  # 6通道输入
    output = fusion_model(test_input)
    print(f"模型输出形状：{[o.shape for o in output]}")  # 应与原YOLOv8输出形状一致
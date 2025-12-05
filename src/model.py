import torch
import torch.nn as nn
from ultralytics import YOLO
from ultralytics.nn.modules import Conv

class FeatureFusionYOLOv8(nn.Module):
    def __init__(self, base_model):
        super().__init__()
        # 替换第一层卷积（适配6通道输入）
        self.conv0 = Conv(6, 32, 3, 2)  # 原始3→32 → 6→32
        
        # 修正：获取YOLOv8的backbone层（跳过原始第一层Conv）
        # base_model.model.children()的结构：[初始Conv, CSP模块1, CSP模块2, ..., Neck, Head]
        # 取除初始Conv外的所有backbone层（从索引1开始）
        backbone_layers = list(base_model.model.children())[1:-2]  # 排除Head和Neck的部分
        
        # 构建新的backbone：自定义conv0 + 原始backbone后续层
        self.backbone = nn.Sequential(
            self.conv0,
            *backbone_layers
        )
        self.neck = list(base_model.model.children())[-2]  # Neck层
        self.head = list(base_model.model.children())[-1]  # Head层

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
# 伪装物体检测模型（CAMO数据集）
适配8张RTX 2080 Ti的伪装物体检测模型，基于YOLOv8融合3种图像处理特征，完成CAMO数据集训练+10张图像可视化。

## 环境要求
- 系统：Linux（Ubuntu 18.04+/CentOS 7+）
- GPU：8张RTX 2080 Ti（11GB显存）
- 软件：CUDA 11.8 + PyTorch 2.0.1 + Python 3.8+
- 依赖安装：
  ```bash
  pip install torch==2.0.1+cu118 torchvision==0.15.2+cu118 --index-url https://download.pytorch.org/whl/cu118
  pip install ultralytics opencv-python matplotlib pyyaml
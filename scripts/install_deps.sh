#!/bin/bash
set -e  # 出错立即退出

# ===================== 配置项（替换为你的conda环境名） =====================
CONDA_ENV_NAME="py38"  # 改为你实际的conda环境名
PYTHON_VERSION="3.8"             
CUDA_VERSION="11.1"                   
TORCH_VERSION="1.9.1"            

# ===================== 第一步：安装Ubuntu20.04系统依赖 =====================
echo "===== 安装Ubuntu20.04系统依赖 ====="
sudo apt update && sudo apt install -y \
    libgl1-mesa-glx \
    libglib2.0-0 \
    gcc \
    g++ \
    make \
    wget \
    unzip \
    libsm6 \
    libxext6 \
    libxrender-dev

# 可选：安装系统级NCCL（适配CUDA11.0，失败则跳过）
echo -e "\n===== 安装系统级NCCL（适配CUDA11.0） ====="
if ! sudo apt install -y libnccl2=2.8.4-1+cuda11.0 libnccl-dev=2.8.4-1+cuda11.0; then
    echo "⚠️ 系统级NCCL安装失败（源问题），将使用PyTorch内置NCCL，不影响训练"
fi

# ===================== 第二步：激活现有conda环境 =====================
echo -e "\n===== 激活conda环境 ${CONDA_ENV_NAME} ====="
if ! command -v conda &> /dev/null; then
    echo "错误：未检测到Miniconda3，请确认已安装并配置环境变量！"
    exit 1
fi

if ! conda info --envs | grep -q "$CONDA_ENV_NAME"; then
    echo "错误：conda环境 ${CONDA_ENV_NAME} 不存在！"
    echo "当前已存在的conda环境："
    conda info --envs
    exit 1
fi

# 激活conda环境
source $HOME/miniconda3/bin/activate $CONDA_ENV_NAME

# ===================== 第三步：验证核心包版本 =====================
echo -e "\n===== 验证核心包版本 ====="
python -c "
import torch
import sys
# 验证Python版本
assert sys.version_info >= (3,8) and sys.version_info < (3,9), 'Python版本需为3.8.x'
# 验证PyTorch版本
assert '${TORCH_VERSION}' in torch.__version__, f'PyTorch版本需包含${TORCH_VERSION}'
# 验证CUDA（核心分布式训练依赖）
assert torch.cuda.is_available(), 'CUDA不可用，请检查CUDA11.0配置'
assert torch.cuda.device_count() >= 1, '未检测到GPU'
print('✅ 核心包版本验证通过！')
"

# ===================== 第四步：安装项目必需的Python依赖（仅保留核心） =====================
echo -e "\n===== 安装项目所需Python依赖 ====="
pip install --upgrade pip -i https://pypi.tuna.tsinghua.edu.cn/simple

# 核心依赖（全部可pip安装，适配PyTorch1.9.1/CUDA11.0）
pip install -i https://pypi.tuna.tsinghua.edu.cn/simple \
ultralytics==8.0.0 \
opencv-python==4.5.5.62 \
matplotlib==3.4.3 \
pyyaml==6.0 \
numpy==1.21.6 \
pandas==1.4.4 \
tqdm==4.64.1 \
scipy==1.7.3 \
pillow==8.4.0 \
seaborn==0.11.2 \
scikit-image==0.21.0

# ===================== 第五步：最终验证（确保项目能运行） =====================
echo -e "\n===== 验证所有依赖安装 ====="
python -c "
import torch
import cv2
import ultralytics
import yaml
import matplotlib
import numpy
import scipy
import PIL
# 核心功能验证
print(f'✅ PyTorch版本: {torch.__version__}')
print(f'✅ CUDA可用: {torch.cuda.is_available()}')
print(f'✅ 检测到GPU数量: {torch.cuda.device_count()}')
print(f'✅ OpenCV版本: {cv2.__version__}')
print(f'✅ YOLOv8版本: {ultralytics.__version__}')
print(f'✅ NumPy版本: {numpy.__version__}')
print(f'✅ 所有依赖安装完成！可直接运行训练脚本')
"

echo -e "\n===== 使用说明 ====="
echo "1. 每次运行项目前激活环境：conda activate ${CONDA_ENV_NAME}"
echo "2. 训练脚本运行路径：/wangchao/camo_detection/scripts/run_train.sh"
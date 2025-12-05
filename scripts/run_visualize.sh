#!/bin/bash
cd /wangchao/future
source /root/miniconda3/bin/activate py38

# 指定训练好的权重
MODEL_PATH="results/train_weights/camo_fused_epoch_100.pth"

# 运行可视化
python src/visualize.py --model_path $MODEL_PATH > logs/visualize.log 2>&1

echo "可视化完成！结果路径：results/visualization/"
echo "日志文件：logs/visualize.log"
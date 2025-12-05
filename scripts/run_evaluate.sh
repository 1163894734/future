#!/bin/bash
cd /wangchao/future
source /root/miniconda3/bin/activate py38

# 指定训练好的权重（默认最后一轮）
MODEL_PATH="results/train_weights/camo_fused_epoch_100.pth"

# 运行评估
python src/evaluate.py --model_path $MODEL_PATH > logs/evaluate.log 2>&1

echo "评估完成！结果保存在：logs/evaluate.log"
cat logs/evaluate.log  # 打印评估结果
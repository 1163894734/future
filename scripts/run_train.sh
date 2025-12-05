#!/bin/bash
# 切换到项目根目录
cd /wangchao/future

# 激活conda环境（根据你的环境修改）
source /root/anaconda3/bin/activate py38

echo "转换标注文件..."
python src/convert_anno.py

# 运行训练脚本，输出日志
python src/train.py > logs/train.log 2>&1

echo "训练完成！日志文件：logs/train.log"
echo "训练权重：results/train_weights/"
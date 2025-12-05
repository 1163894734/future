# test_dataloader.py
import torch
from torch.utils.data import DataLoader
from dataset import CAMODataset
import os

config = {
    'data_root': 'your_data_path',
    'imgsz': 640,
    'batch_size_per_card': 4,
    'workers': 0  # 关键：设为0
}

train_img_dir = os.path.join(config['data_root'], "train")
train_label_dir = os.path.join(config['data_root'], "labels/train")

print("创建数据集...")
train_dataset = CAMODataset(train_img_dir, train_label_dir, config['imgsz'])
print(f"数据集大小: {len(train_dataset)}")

print("创建DataLoader...")
train_loader = DataLoader(
    train_dataset,
    batch_size=config['batch_size_per_card'],
    num_workers=config['workers'],
    shuffle=True
)

print("测试迭代...")
for batch_idx, (imgs, labels) in enumerate(train_loader):
    print(f"Batch {batch_idx}: imgs={imgs.shape}, labels={labels.shape}")
    if batch_idx >= 2:  # 只测试前3个batch
        break

print("✓ DataLoader测试通过！")
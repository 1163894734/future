import os
import cv2
import numpy as np
from torch.utils.data import Dataset

class CAMODataset(Dataset):
    def __init__(self, img_dir, label_dir, imgsz=640):
        self.img_dir = img_dir
        self.label_dir = label_dir
        self.imgsz = imgsz
        
        # 过滤有效图像（仅保留有YOLO标注的）
        self.img_paths = []
        for f in os.listdir(img_dir):
            if not f.endswith(('.jpg', '.jpeg', '.png')):
                continue
            # 标注文件名（图像名→txt）
            label_name = os.path.splitext(f)[0] + '.txt'
            if os.path.exists(os.path.join(label_dir, label_name)):
                self.img_paths.append(os.path.join(img_dir, f))
        
        if len(self.img_paths) == 0:
            raise ValueError(f"未找到有效图像/标注：{img_dir}/{label_dir}")

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        # 1. 加载图像
        img_path = self.img_paths[idx]
        img = cv2.imread(img_path)
        if img is None:
            raise ValueError(f"无法读取图像：{img_path}")
        img = cv2.resize(img, (self.imgsz, self.imgsz))

        # 2. 加载YOLO标注（class_id cx cy w h）
        label_name = os.path.splitext(os.path.basename(img_path))[0] + '.txt'
        label_path = os.path.join(self.label_dir, label_name)
        with open(label_path, 'r') as f:
            lines = f.readlines()
        
        # 解析标注为numpy数组（适配YOLOv8）
        labels = []
        for line in lines:
            line = line.strip()
            if not line:
                continue
            class_id, cx, cy, w, h = map(float, line.split())
            labels.append([class_id, cx, cy, w, h])
        labels = np.array(labels, dtype=np.float32) if labels else np.empty((0, 5))

        # 3. 归一化+转CHW（BGR→RGB，适配PyTorch）
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = img.transpose(2, 0, 1).astype(np.float32) / 255.0
        return img, labels

# 测试（可选）
if __name__ == '__main__':
    from utils import load_config
    config = load_config("../config/train_config.yaml")
    train_img_dir = os.path.join(config['data_root'], "train")  # 原始train图像目录
    train_label_dir = os.path.join(config['data_root'], "labels/train")  # 转换后的标注
    dataset = CAMODataset(train_img_dir, train_label_dir)
    print(f"训练集有效样本数：{len(dataset)}")
    img, label = dataset[0]
    print(f"图像形状：{img.shape}, 标注形状：{label.shape}")
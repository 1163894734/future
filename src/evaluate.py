import os
import cv2
import numpy as np
import torch
import argparse
from ultralytics import YOLO

from model import FeatureFusionYOLOv8
from features import fuse_features
from utils import load_config

def calculate_iou(pred_box, true_box, imgsz=640):
    """
    计算IoU（归一化框→像素框）
    pred_box: [x_center, y_center, w, h] 归一化
    true_box: [x_center, y_center, w, h] 归一化
    """
    def norm2pixel(box):
        x1 = (box[0] - box[2]/2) * imgsz
        y1 = (box[1] - box[3]/2) * imgsz
        x2 = (box[0] + box[2]/2) * imgsz
        y2 = (box[1] + box[3]/2) * imgsz
        return max(0, x1), max(0, y1), min(imgsz, x2), min(imgsz, y2)
    
    x1_1, y1_1, x2_1, y2_1 = norm2pixel(pred_box)
    x1_2, y1_2, x2_2, y2_2 = norm2pixel(true_box)
    
    # 交集/并集
    inter_area = max(0, x2_1 - x1_1) * max(0, y2_1 - y1_1)
    area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
    area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
    union_area = area1 + area2 - inter_area
    
    return inter_area / union_area if union_area > 0 else 0.0

def calculate_mae(pred_mask, true_mask):
    """像素级MAE计算"""
    pred_mask = pred_mask.astype(np.float32)
    true_mask = true_mask.astype(np.float32)
    return np.mean(np.abs(pred_mask - true_mask))

def box2mask(box, imgsz):
    """归一化框→像素掩码"""
    mask = np.zeros((imgsz, imgsz))
    x1 = int((box[0] - box[2]/2) * imgsz)
    y1 = int((box[1] - box[3]/2) * imgsz)
    x2 = int((box[0] + box[2]/2) * imgsz)
    y2 = int((box[1] + box[3]/2) * imgsz)
    mask[y1:y2, x1:x2] = 1
    return mask

def evaluate_model(model_path, config):
    """评估模型mIoU和MAE"""
    # 1. 加载模型
    base_model = YOLO('yolov8s.pt').model
    fusion_model = FeatureFusionYOLOv8(base_model)
    fusion_model.load_state_dict(torch.load(model_path, map_location='cuda:0'))
    fusion_model = fusion_model.cuda()
    fusion_model.eval()
    
    # 2. 加载验证集
    val_img_dir = os.path.join(config['data_root'], "images/val")
    val_label_dir = os.path.join(config['data_root'], "labels/val")
    from dataset import CAMODataset
    val_dataset = CAMODataset(val_img_dir, val_label_dir, config['imgsz'])
    
    # 3. 批量评估
    ious = []
    maes = []
    with torch.no_grad():
        for img, label in val_dataset:
            if len(label) == 0:
                continue
            
            # 特征融合
            img_np = img.transpose(1, 2, 0) * 255.0
            img_bgr = cv2.cvtColor(img_np.astype(np.uint8), cv2.COLOR_RGB2BGR)
            fused_img = fuse_features(img_bgr)
            fused_img = torch.tensor(
                fused_img.transpose(2, 0, 1).astype(np.float32) / 255.0
            ).unsqueeze(0).cuda()
            
            # 预测
            outputs = fusion_model(fused_img)
            pred_box = outputs[0].cpu().numpy()[0][:4]
            true_box = label[0][1:]  # 跳过类别列
            
            # IoU
            iou = calculate_iou(pred_box, true_box, config['imgsz'])
            ious.append(iou)
            
            # MAE
            pred_mask = box2mask(pred_box, config['imgsz'])
            true_mask = box2mask(true_box, config['imgsz'])
            mae = calculate_mae(pred_mask, true_mask)
            maes.append(mae)
    
    # 输出结果
    mIoU = np.mean(ious)
    avg_MAE = np.mean(maes)
    print(f"===== 评估结果 =====")
    print(f"验证集mIoU: {mIoU:.4f}")
    print(f"验证集平均MAE: {avg_MAE:.4f}")
    return mIoU, avg_MAE

if __name__ == '__main__':
    # 解析命令行参数
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str, required=True, help='训练好的权重路径')
    parser.add_argument('--config_path', type=str, default="../config/train_config.yaml", help='配置文件路径')
    args = parser.parse_args()
    
    # 加载配置+评估
    config = load_config(args.config_path)
    evaluate_model(args.model_path, config)
import os
import cv2
import numpy as np
import torch
import matplotlib.pyplot as plt
import argparse

from ultralytics import YOLO
from model import FeatureFusionYOLOv8
from features import fuse_features, extract_glcm_feature, extract_edge_feature, extract_hsv_feature
from utils import load_config

def visualize_10_images(model_path, config):
    """对10张指定图像预测并可视化"""
    # 1. 加载模型
    base_model = YOLO('yolov8s.pt').model
    fusion_model = FeatureFusionYOLOv8(base_model)
    fusion_model.load_state_dict(torch.load(model_path, map_location='cuda:0'))
    fusion_model = fusion_model.cuda()
    fusion_model.eval()
    
    # 2. 获取10张可视化图像
    vis_img_paths = [
        os.path.join(config['visual_img_root'], f)
        for f in os.listdir(config['visual_img_root'])
        if f.endswith(('.jpg', '.png'))
    ][:10]  # 确保仅取10张
    
    if len(vis_img_paths) < 10:
        raise ValueError(f"可视化目录不足10张图像：{config['visual_img_root']}")
    
    # 3. 逐张预测+可视化
    for idx, img_path in enumerate(vis_img_paths):
        img_name = os.path.basename(img_path)
        # 加载原始图像
        img_origin = cv2.imread(img_path)
        h, w = img_origin.shape[:2]
        # 缩放至模型输入尺寸
        img_resized = cv2.resize(img_origin, (config['imgsz'], config['imgsz']))
        
        # 特征融合+预测
        fused_img = fuse_features(img_resized)
        fused_img_tensor = torch.tensor(
            fused_img.transpose(2, 0, 1).astype(np.float32) / 255.0
        ).unsqueeze(0).cuda()
        
        with torch.no_grad():
            outputs = fusion_model(fused_img_tensor)
        pred_box = outputs[0].cpu().numpy()[0][:4]  # 取第一个预测框
        
        # 还原预测框到原始尺寸
        x_center = pred_box[0] * config['imgsz']
        y_center = pred_box[1] * config['imgsz']
        box_w = pred_box[2] * config['imgsz']
        box_h = pred_box[3] * config['imgsz']
        
        scale_x = w / config['imgsz']
        scale_y = h / config['imgsz']
        x1 = int((x_center - box_w/2) * scale_x)
        y1 = int((y_center - box_h/2) * scale_y)
        x2 = int((x_center + box_w/2) * scale_x)
        y2 = int((y_center + box_h/2) * scale_y)
        
        # 绘制检测框
        cv2.rectangle(img_origin, (x1, y1), (x2, y2), (0, 255, 0), 3)
        cv2.putText(
            img_origin,
            "Camouflaged Target",
            (x1, y1-10),
            cv2.FONT_HERSHEY_SIMPLEX,
            1, (0, 255, 0), 2
        )
        
        # 生成特征图
        glcm_feat = extract_glcm_feature(img_resized)
        edge_feat = extract_edge_feature(img_resized)
        hsv_feat = extract_hsv_feature(img_resized)
        
        # 绘制子图
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        # 原始图+检测结果
        axes[0,0].imshow(cv2.cvtColor(img_origin, cv2.COLOR_BGR2RGB))
        axes[0,0].set_title(f"Detection Result (No.{idx+1})", fontsize=12)
        axes[0,0].axis('off')
        # GLCM特征
        axes[0,1].imshow(glcm_feat.squeeze(), cmap='jet')
        axes[0,1].set_title("GLCM Texture Feature", fontsize=12)
        axes[0,1].axis('off')
        # 边缘特征
        axes[1,0].imshow(edge_feat.squeeze(), cmap='gray')
        axes[1,0].set_title("Canny Edge Feature", fontsize=12)
        axes[1,0].axis('off')
        # HSV特征
        axes[1,1].imshow(hsv_feat.squeeze(), cmap='hsv')
        axes[1,1].set_title("HSV Saturation Feature", fontsize=12)
        axes[1,1].axis('off')
        
        # 保存结果
        save_path = os.path.join(config['visual_save_dir'], f"visual_{idx+1}_{img_name}")
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"已保存第{idx+1}张：{save_path}")
    
    print(f"\n所有10张图像可视化完成！结果路径：{config['visual_save_dir']}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str, required=True, help='权重路径')
    parser.add_argument('--config_path', type=str, default="../config/train_config.yaml", help='配置文件路径')
    args = parser.parse_args()
    
    config = load_config(args.config_path)
    visualize_10_images(args.model_path, config)
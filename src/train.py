import os
import torch
import numpy as np
from torch.utils.data import DataLoader, DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP
from ultralytics import YOLO

from dataset import CAMODataset
from model import FeatureFusionYOLOv8
from features import fuse_features
from utils import load_config, setup_ddp, create_dirs, unzip_camo

def train(rank, world_size, config):
    # 1. 初始化DDP
    setup_ddp(rank, world_size, config['master_port'])
    
    # 2. 加载基础模型+构建融合模型
    base_model = YOLO('yolov8s.pt').model.to(rank)
    fusion_model = FeatureFusionYOLOv8(base_model).to(rank)
    fusion_model = DDP(fusion_model, device_ids=[rank], find_unused_parameters=True)
    
    # 3. 加载数据集
    # 加载数据集的部分（修正为你的实际路径）
    train_img_dir = os.path.join(config['data_root'], "train")  # CAMO-D的train图像目录
    train_label_dir = os.path.join(config['data_root'], "labels/train")  # 转换后的YOLO标注
    val_img_dir = os.path.join(config['data_root'], "test")  # CAMO-D的test作为val
    val_label_dir = os.path.join(config['data_root'], "labels/val")  # 转换后的test标注
    
    train_dataset = CAMODataset(train_img_dir, train_label_dir, config['imgsz'])
    val_dataset = CAMODataset(val_img_dir, val_label_dir, config['imgsz'])
    
    # 分布式采样器
    train_sampler = DistributedSampler(train_dataset)
    val_sampler = DistributedSampler(val_dataset)
    
    # 数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['batch_size_per_card'],
        sampler=train_sampler,
        num_workers=config['workers'],
        pin_memory=True,
        drop_last=True
    )
    
    # 4. 优化器+混合精度
    optimizer = torch.optim.SGD(
        fusion_model.parameters(),
        lr=config['lr0'],
        momentum=config['momentum'],
        weight_decay=config['weight_decay']
    )
    scaler = torch.cuda.amp.GradScaler()  # 混合精度
    
    # 5. 训练循环
    fusion_model.train()
    for epoch in range(config['epochs']):
        train_sampler.set_epoch(epoch)
        total_loss = 0.0
        
        for batch_idx, (imgs, labels) in enumerate(train_loader):
            # 数据移到GPU
            imgs = imgs.to(rank, non_blocking=True)
            labels = labels.to(rank, non_blocking=True)
            
            # 特征融合：CHW→HWC+BGR
            imgs_np = imgs.cpu().numpy().transpose(0, 2, 3, 1) * 255.0
            fused_imgs = []
            for img in imgs_np:
                img_bgr = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_RGB2BGR)
                fused = fuse_features(img_bgr)
                fused_imgs.append(fused.transpose(2, 0, 1).astype(np.float32) / 255.0)
            fused_imgs = torch.tensor(np.array(fused_imgs)).to(rank, non_blocking=True)
            
            # 前向传播（混合精度）
            with torch.cuda.amp.autocast():
                outputs = fusion_model(fused_imgs)
                loss = base_model.loss(outputs, labels)[0]  # YOLOv8损失
            
            # 反向传播+梯度累积
            scaler.scale(loss).backward()
            if (batch_idx + 1) % config['gradient_accumulation'] == 0:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
            
            total_loss += loss.item()
            
            # 打印日志（仅主进程）
            if rank == 0 and batch_idx % 10 == 0:
                print(f"Epoch [{epoch+1}/{config['epochs']}], Batch [{batch_idx}/{len(train_loader)}], Loss: {loss.item():.4f}")
        
        # 保存权重（仅主进程）
        if rank == 0:
            avg_loss = total_loss / len(train_loader)
            print(f"Epoch [{epoch+1}/{config['epochs']}], Avg Loss: {avg_loss:.4f}")
            
            # 每save_period保存一次
            if (epoch + 1) % config['save_period'] == 0:
                weight_path = os.path.join(
                    config['train_weights_save_dir'],
                    f"camo_fused_epoch_{epoch+1}.pth"
                )
                torch.save(fusion_model.module.state_dict(), weight_path)
                print(f"权重已保存：{weight_path}")
    
    # 清理分布式环境
    torch.distributed.destroy_process_group()

if __name__ == '__main__':
    # 1. 加载配置
    config = load_config("../config/train_config.yaml")
    # 2. 创建目录
    create_dirs(config)
    # 3. 解压CAMO数据集
    unzip_camo(config['camo_zip_path'], config['data_root'])
    # 4. 设置GPU可见性
    os.environ['CUDA_VISIBLE_DEVICES'] = config['cuda_visible_devices']
    # 5. 启动8卡训练
    torch.multiprocessing.spawn(
        train,
        args=(config['device_num'], config),
        nprocs=config['device_num'],
        join=True
    )
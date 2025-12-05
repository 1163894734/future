import os
import cv2
import torch
import numpy as np
from torch.utils.data import DataLoader, DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP
from ultralytics import YOLO
from tqdm import tqdm
import time
import logging

from ultralytics.utils.loss import v8DetectionLoss
from dataset import CAMODataset
from model import FeatureFusionYOLOv8
from features import fuse_features
from utils import load_config, setup_ddp, create_dirs, unzip_camo


def setup_logger(rank, log_dir):
    """配置日志系统"""
    if rank == 0:
        os.makedirs(log_dir, exist_ok=True)
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(os.path.join(log_dir, 'train.log')),
                logging.StreamHandler()
            ]
        )
    return logging.getLogger(__name__)


def collate_fn(batch):
    """
    自定义collate函数，处理不同目标数量的情况
    batch: list of (img, labels)
    """
    imgs = []
    labels = []
    
    for i, (img, label) in enumerate(batch):
        # 确保img是tensor
        if not isinstance(img, torch.Tensor):
            img = torch.from_numpy(img)
        imgs.append(img)
        
        # 确保label是tensor
        if not isinstance(label, torch.Tensor):
            label = torch.from_numpy(label)
        
        # 处理维度: [num_objs, 1, 5] -> [num_objs, 5]
        if label.dim() == 3:
            label = label.squeeze(1)
        elif label.dim() == 1:  # 单个目标 [5] -> [1, 5]
            label = label.unsqueeze(0)
        
        # 给每个label添加batch索引（第一列）
        # 格式从 [num_objs, 5] -> [num_objs, 6]
        # 新格式: [batch_idx, class, x, y, w, h]
        if label.shape[0] > 0:  # 如果有目标
            batch_idx = torch.full((label.shape[0], 1), i, dtype=torch.float32)
            label_with_idx = torch.cat([batch_idx, label], dim=1)
            labels.append(label_with_idx)
    
    imgs = torch.stack(imgs, 0)
    
    # 将所有labels连接成一个大tensor
    if len(labels) > 0:
        labels = torch.cat(labels, 0)
    else:
        labels = torch.zeros((0, 6), dtype=torch.float32)
    
    return imgs, labels


def batch_fuse_features(imgs_tensor, rank, logger):
    """批量特征融合（优化版）"""
    
    # ===== 快速测试模式：跳过真实融合 =====
    SKIP_FUSION = True  # 改为False启用真实融合
    
    if SKIP_FUSION:
        if rank == 0:
            logger.info("⚠️ 特征融合已跳过（测试模式）- 使用原图复制")
        imgs_gpu = imgs_tensor.to(rank, non_blocking=True)
        return torch.cat([imgs_gpu, imgs_gpu], dim=1)  # 直接复制原图到6通道
    # =========================================
    
    start_time = time.time()
    batch_size = imgs_tensor.shape[0]
    
    if rank == 0:
        logger.info(f"开始特征融合 (batch_size={batch_size})...")
    
    try:
        # 转换为numpy（CHW→HWC，归一化到0-255）
        if rank == 0:
            logger.info("  - 转换为numpy...")
        imgs_np = imgs_tensor.cpu().numpy().transpose(0, 2, 3, 1) * 255.0
        
        if rank == 0:
            logger.info(f"  - 逐张处理特征融合...")
        
        fused_imgs_list = []
        for i, img in enumerate(imgs_np):
            img_start = time.time()
            
            try:
                # RGB→BGR转换
                img_bgr = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_RGB2BGR)
                
                if rank == 0:
                    logger.info(f"    [{i+1}/{batch_size}] 开始fuse_features...")
                
                # 特征融合
                fused = fuse_features(img_bgr)
                
                img_time = time.time() - img_start
                if rank == 0:
                    logger.info(f"    [{i+1}/{batch_size}] 完成，耗时: {img_time:.2f}s")
                
                # HWC→CHW，归一化到0-1
                fused_imgs_list.append(fused.transpose(2, 0, 1).astype(np.float32) / 255.0)
                
            except Exception as e:
                if rank == 0:
                    logger.warning(f"    [{i+1}/{batch_size}] 特征融合失败: {e}, 使用原图")
                # 失败时使用原图
                fused_imgs_list.append(imgs_np[i].transpose(2, 0, 1).astype(np.float32) / 255.0)
        
        if rank == 0:
            logger.info("  - 转换回tensor...")
        fused_tensor = torch.tensor(np.array(fused_imgs_list), dtype=torch.float32).to(rank, non_blocking=True)
        
        # 拼接原图和融合特征 (3+3=6通道)
        if rank == 0:
            logger.info("  - 拼接原图和融合特征...")
        imgs_gpu = imgs_tensor.to(rank, non_blocking=True)
        combined = torch.cat([imgs_gpu, fused_tensor], dim=1)  # [B, 6, H, W]
        
        elapsed = time.time() - start_time
        if rank == 0:
            logger.info(f"✓ 特征融合完成，总耗时: {elapsed:.2f}s")
        
        return combined
        
    except Exception as e:
        if rank == 0:
            logger.error(f"批量特征融合失败: {e}", exc_info=True)
        # 如果融合失败，复制原图到6通道
        imgs_gpu = imgs_tensor.to(rank, non_blocking=True)
        return torch.cat([imgs_gpu, imgs_gpu], dim=1)


def train(rank, world_size, config):
    """训练主函数"""
    
    # ========== 1. 初始化 ==========
    logger = setup_logger(rank, config.get('log_dir', 'logs'))
    
    if rank == 0:
        logger.info("=" * 50)
        logger.info("开始训练流程")
        logger.info(f"World Size: {world_size}, Rank: {rank}")
        logger.info("=" * 50)
    
    # DDP初始化
    if rank == 0:
        logger.info("[1/7] 初始化分布式训练环境...")
    setup_ddp(rank, world_size, config['master_port'])
    
    # ========== 2. 加载模型 ==========
    if rank == 0:
        logger.info("[2/7] 加载YOLOv8基础模型...")
    
    try:
        base_model = YOLO('yolov8s.pt').model.to(rank)
        
        # 【新增】确保模型有超参数 (args)，否则 Loss 初始化会报错
        if not hasattr(base_model, 'args'):
            # 如果加载的是纯权重，可能没有 args，需要手动赋予默认配置
            base_model.args = YOLO('yolov8s.pt').overrides 
            
        fusion_model = FeatureFusionYOLOv8(base_model).to(rank)
        fusion_model = DDP(fusion_model, device_ids=[rank], find_unused_parameters=True)
        
        # 【关键修复 Step 1】初始化 Loss 计算器
        # v8DetectionLoss 需要传入 base_model 以获取 anchor 和 stride 信息
        loss_fn = v8DetectionLoss(base_model) 
        
    except Exception as e:
        logger.error(f"模型加载失败: {e}")
        raise
    
    # ========== 3. 加载数据集 ==========
    if rank == 0:
        logger.info("[3/7] 加载数据集...")
    
    try:
        train_img_dir = os.path.join(config['data_root'], "train")
        train_label_dir = os.path.join(config['data_root'], "labels/train")
        val_img_dir = os.path.join(config['data_root'], "test")
        val_label_dir = os.path.join(config['data_root'], "labels/val")
        
        train_dataset = CAMODataset(train_img_dir, train_label_dir, config['imgsz'])
        val_dataset = CAMODataset(val_img_dir, val_label_dir, config['imgsz'])
        
        if rank == 0:
            logger.info(f"训练集: {len(train_dataset)} 样本")
            logger.info(f"验证集: {len(val_dataset)} 样本")
        
        train_sampler = DistributedSampler(train_dataset, shuffle=True)
        
        train_loader = DataLoader(
            train_dataset,
            batch_size=config['batch_size_per_card'],
            sampler=train_sampler,
            num_workers=config['workers'],
            pin_memory=True,
            drop_last=True,
            collate_fn=collate_fn,  # 关键：使用自定义collate_fn
            persistent_workers=True if config['workers'] > 0 else False
        )
        
        if rank == 0:
            logger.info(f"每卡批次大小: {config['batch_size_per_card']}")
            logger.info(f"总批次大小: {config['batch_size_per_card'] * world_size}")
            logger.info(f"每epoch批次数: {len(train_loader)}")
            
    except Exception as e:
        logger.error(f"数据集加载失败: {e}")
        raise
    
    # ========== 4. 优化器+混合精度 ==========
    if rank == 0:
        logger.info("[4/7] 初始化优化器...")
    
    optimizer = torch.optim.SGD(
        fusion_model.parameters(),
        lr=config['lr0'],
        momentum=config['momentum'],
        weight_decay=config['weight_decay']
    )
    scaler = torch.cuda.amp.GradScaler(enabled=config.get('amp', True))
    
    # 学习率调度器
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, 
        T_max=config['epochs'],
        eta_min=config.get('lrf', 0.01) * config['lr0']
    )
    
    # ========== 5. 恢复训练（可选） ==========
    start_epoch = 0
    if config.get('resume', False) and os.path.exists(config.get('resume_path', '')):
        if rank == 0:
            logger.info(f"[5/7] 从检查点恢复训练: {config['resume_path']}")
        checkpoint = torch.load(config['resume_path'], map_location=f'cuda:{rank}')
        fusion_model.module.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
    else:
        if rank == 0:
            logger.info("[5/7] 从头开始训练")
    
    # ========== 6. 训练循环 ==========
    if rank == 0:
        logger.info("[6/7] 开始训练...")
        logger.info("=" * 50)
    
    fusion_model.train()
    
    for epoch in range(start_epoch, config['epochs']):
        epoch_start_time = time.time()
        train_sampler.set_epoch(epoch)
        
        total_loss = 0.0
        batch_times = []
        
        # 创建进度条（仅主进程）
        if rank == 0:
            pbar = tqdm(
                train_loader, 
                desc=f"Epoch {epoch+1}/{config['epochs']}", 
                total=len(train_loader),
                ncols=120
            )
        else:
            pbar = train_loader
        
        for batch_idx, (imgs, labels) in enumerate(pbar):
            batch_start_time = time.time()
            
            try:
                # 数据移到GPU
                imgs = imgs.to(rank, non_blocking=True)
                labels = labels.to(rank, non_blocking=True)
                
                # 第一个batch打印调试信息
                if rank == 0 and batch_idx == 0:
                    logger.info(f"输入: imgs.shape={imgs.shape}, labels.shape={labels.shape}")
                    logger.info(f"Labels前5行:\n{labels[:5]}")
                
                # 特征融合（拼接为6通道）
                fused_imgs = batch_fuse_features(imgs, rank, logger)
                
                if rank == 0 and batch_idx == 0:
                    logger.info(f"融合后: fused_imgs.shape={fused_imgs.shape}")
                
                # 前向传播（混合精度）
                with torch.cuda.amp.autocast(enabled=config.get('amp', True)):
                    outputs = fusion_model(fused_imgs)
                    
                    # YOLOv8的loss需要特定格式的labels
                    # 格式: [batch_idx, class, x, y, w, h] 已经在collate_fn中处理
                    # loss_items = base_model.loss(outputs, labels)
                    # loss = loss_items[0] if isinstance(loss_items, tuple) else loss_items
                    loss_batch = {
                        "batch_idx": labels[:, 0],
                        "cls": labels[:, 1].view(-1, 1), # 变成 (N, 1) 维度
                        "bboxes": labels[:, 2:],         # 取后4列 (x,y,w,h)
                        "device": rank
                    }
                    
                    # 计算 Loss
                    # loss_fn 返回 (total_loss, loss_items_tensor)
                    loss, loss_items = loss_fn(outputs, loss_batch)
                
                # 检查loss是否有效
                if torch.isnan(loss) or torch.isinf(loss):
                    if rank == 0:
                        logger.warning(f"检测到无效损失值: {loss.item()}, 跳过此批次")
                    continue
                
                # 反向传播+梯度累积
                scaler.scale(loss).backward()
                
                if (batch_idx + 1) % config['gradient_accumulation'] == 0:
                    # 梯度裁剪
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(fusion_model.parameters(), max_norm=10.0)
                    
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad()
                
                total_loss += loss.item()
                
                # 记录批次时间
                batch_time = time.time() - batch_start_time
                batch_times.append(batch_time)
                
                # 更新进度条
                if rank == 0:
                    current_lr = optimizer.param_groups[0]['lr']
                    pbar.set_postfix({
                        'loss': f'{loss.item():.4f}',
                        'lr': f'{current_lr:.6f}',
                        'time': f'{batch_time:.2f}s'
                    })
                
                # 定期打印详细信息
                if rank == 0 and batch_idx % 10 == 0:
                    avg_batch_time = np.mean(batch_times[-10:]) if len(batch_times) >= 10 else np.mean(batch_times)
                    logger.info(
                        f"Epoch [{epoch+1}/{config['epochs']}] "
                        f"Batch [{batch_idx}/{len(train_loader)}] "
                        f"Loss: {loss.item():.4f} "
                        f"AvgTime: {avg_batch_time:.2f}s/batch"
                    )
                
            except Exception as e:
                if rank == 0:
                    logger.error(f"批次 {batch_idx} 训练出错: {e}", exc_info=True)
                continue
        
        # 学习率调度
        scheduler.step()
        
        # Epoch统计
        if rank == 0:
            avg_loss = total_loss / len(train_loader) if len(train_loader) > 0 else 0
            epoch_time = time.time() - epoch_start_time
            avg_batch_time = np.mean(batch_times) if len(batch_times) > 0 else 0
            
            logger.info("=" * 50)
            logger.info(f"Epoch {epoch+1}/{config['epochs']} 完成!")
            logger.info(f"平均损失: {avg_loss:.4f}")
            logger.info(f"Epoch耗时: {epoch_time:.2f}s")
            logger.info(f"平均批次耗时: {avg_batch_time:.2f}s")
            logger.info(f"学习率: {optimizer.param_groups[0]['lr']:.6f}")
            logger.info("=" * 50)
        
        # 保存检查点（仅主进程）
        if rank == 0 and (epoch + 1) % config['save_period'] == 0:
            checkpoint_path = os.path.join(
                config['train_weights_save_dir'],
                f"camo_fused_epoch_{epoch+1}.pth"
            )
            
            torch.save({
                'epoch': epoch,
                'model_state_dict': fusion_model.module.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'loss': avg_loss,
            }, checkpoint_path)
            
            logger.info(f"✓ 检查点已保存: {checkpoint_path}")
        
        # DDP同步
        torch.distributed.barrier()
    
    # ========== 7. 训练完成 ==========
    if rank == 0:
        logger.info("[7/7] 训练完成!")
        logger.info("清理分布式环境...")
    
    torch.distributed.destroy_process_group()


if __name__ == '__main__':
    # 加载配置
    config = load_config("config/train_config.yaml")
    
    # 创建必要目录
    create_dirs(config)
    config['log_dir'] = config.get('log_dir', 'logs')
    os.makedirs(config['log_dir'], exist_ok=True)
    
    # 解压数据集
    print("检查数据集...")
    unzip_camo(config['camo_zip_path'], config['data_root'])
    
    # 设置可见GPU
    os.environ['CUDA_VISIBLE_DEVICES'] = config['cuda_visible_devices']
    
    # 启动多进程训练
    print(f"启动分布式训练 (GPU数量: {config['device_num']})")
    torch.multiprocessing.spawn(
        train,
        args=(config['device_num'], config),
        nprocs=config['device_num'],
        join=True
    )
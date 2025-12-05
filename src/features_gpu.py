import torch
import torch.nn.functional as F

def rgb_to_hsv_gpu(rgb):
    """
    RGB转HSV（GPU实现）
    输入: (B, 3, H, W) 张量，值范围[0,1]
    输出: (B, 3, H, W) 张量，H/S/V范围[0,1]
    """
    r, g, b = rgb[:, 0:1], rgb[:, 1:2], rgb[:, 2:3]
    max_rgb, _ = torch.max(rgb, dim=1, keepdim=True)
    min_rgb, _ = torch.min(rgb, dim=1, keepdim=True)
    delta = max_rgb - min_rgb

    # 计算Hue
    h = torch.zeros_like(max_rgb)
    # 当delta为0时H为0（灰色）
    mask = delta > 1e-6
    r_mask = (max_rgb == r) & mask
    g_mask = (max_rgb == g) & mask
    b_mask = (max_rgb == b) & mask

    h[r_mask] = ((g[r_mask] - b[r_mask]) / delta[r_mask]) % 6
    h[g_mask] = (b[g_mask] - r[g_mask]) / delta[g_mask] + 2
    h[b_mask] = (r[b_mask] - g[b_mask]) / delta[b_mask] + 4
    h = h / 6  # 归一化到[0,1)
    h = (h + 1) % 1  # 确保非负

    # 计算Saturation
    s = torch.where(max_rgb > 1e-6, delta / max_rgb, torch.zeros_like(max_rgb))

    # Value直接使用max
    v = max_rgb

    return torch.cat([h, s, v], dim=1)

def extract_glcm_feature_gpu(img):
    """
    GLCM纹理特征（GPU实现，基于滑动窗口统计）
    输入: (B, 3, H, W) RGB张量（值范围[0,1]）
    输出: (B, 1, H, W) 纹理特征图
    """
    # 1. RGB转灰度
    gray = torch.mean(img, dim=1, keepdim=True)  # (B,1,H,W)

    # 2. 量化灰度级（GLCM通常用8-16级）
    levels = 8
    gray_quantized = (gray * (levels - 1)).long()  # 量化到0~7

    # 3. 构建4个方向的共生矩阵（0°, 45°, 90°, 135°）
    # 关键修复：卷积核显式指定为float32类型，与输入保持一致
    kernels = [
        torch.tensor([[[[0, 1], [0, 0]]]], device=img.device, dtype=torch.float32),  # 0°（右移1）
        torch.tensor([[[[0, 0], [1, 0]]]], device=img.device, dtype=torch.float32),  # 45°（右下）
        torch.tensor([[[[0, 0], [0, 1]]]], device=img.device, dtype=torch.float32),  # 90°（下移1）
        torch.tensor([[[[1, 0], [0, 0]]]], device=img.device, dtype=torch.float32)   # 135°（左下）
    ]

    # 4. 计算每个方向的对比度特征
    contrast = 0.0
    for kernel in kernels:
        # 滑动窗口获取邻域像素值（已修正尺寸和数据类型）
        neighbor = F.conv2d(
            gray_quantized.float(),  # 输入为FloatTensor
            kernel,                  # 已修正为FloatTensor
            padding=1
        ).long()
        
        # 裁剪尺寸（确保与gray_quantized匹配）
        neighbor = neighbor[..., :-1, :-1]

        # 关键修复：将差值转换为浮点类型（避免LongTensor计算均值报错）
        diff = (gray_quantized - neighbor).float()  # 转为FloatTensor
        contrast += torch.mean(diff** 2, dim=1, keepdim=True)  # 现在可正常计算均值

    # 归一化到[0,1]
    contrast = contrast / 4  # 平均4个方向
    contrast = (contrast - contrast.min()) / (contrast.max() - contrast.min() + 1e-8)
    return contrast

def extract_edge_feature_gpu(img):
    """
    边缘特征（GPU实现，基于Sobel算子）
    输入: (B, 3, H, W) RGB张量（值范围[0,1]）
    输出: (B, 1, H, W) 边缘特征图
    """
    # 1. 转灰度
    gray = torch.mean(img, dim=1, keepdim=True)  # (B,1,H,W)

    # 2. Sobel算子（x和y方向）
    sobel_x = torch.tensor([[[[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]]], device=img.device, dtype=torch.float32)
    sobel_y = torch.tensor([[[[-1, -2, -1], [0, 0, 0], [1, 2, 1]]]], device=img.device, dtype=torch.float32)

    # 3. 卷积计算梯度
    grad_x = F.conv2d(gray, sobel_x, padding=1)
    grad_y = F.conv2d(gray, sobel_y, padding=1)

    # 4. 梯度幅度（边缘强度）
    edge = torch.sqrt(grad_x**2 + grad_y**2)
    edge = torch.sigmoid(edge * 5)  # 增强对比度并归一化
    return edge

def fuse_features_gpu(img):
    """
    融合特征（GPU版）
    输入: (B, 3, H, W) RGB张量（值范围[0,1]，已在GPU上）
    输出: (B, 6, H, W) 融合特征（RGB + GLCM + 边缘 + HSV饱和度）
    """
    # 提取各特征
    glcm_feat = extract_glcm_feature_gpu(img)  # (B,1,H,W)
    edge_feat = extract_edge_feature_gpu(img)  # (B,1,H,W)
    hsv_feat = rgb_to_hsv_gpu(img)            # (B,3,H,W)
    s_channel = hsv_feat[:, 1:2, :, :]        # 取饱和度通道 (B,1,H,W)

    # 拼接：RGB(3) + GLCM(1) + 边缘(1) + 饱和度(1) → 6通道
    fused = torch.cat([img, glcm_feat, edge_feat, s_channel], dim=1)
    return fused
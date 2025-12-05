# 导入必要的库
from skimage.feature import graycomatrix, graycoprops
import cv2
import numpy as np

def extract_glcm_feature(img):
    # 1. 转为灰度图
    if len(img.shape) == 3:
        img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        img_gray = img
    H, W = img_gray.shape  # 获取图像的H, W
    
    # 2. 计算每个局部窗口的GLCM特征（示例：5x5窗口）
    # （这里用滑动窗口模拟，实际可根据需要调整窗口大小）
    glcm_feat = np.zeros((H, W, 4))  # 存储4个特征的3维特征图
    window_size = 5
    pad = window_size // 2
    img_padded = np.pad(img_gray, pad, mode='edge')  # 边缘填充
    
    for i in range(H):
        for j in range(W):
            # 取当前像素的局部窗口
            window = img_padded[i:i+window_size, j:j+window_size]
            # 计算窗口的GLCM
            glcm = graycomatrix(
                window, distances=[1], angles=[0, np.pi/4, np.pi/2, 3*np.pi/4],
                levels=256, symmetric=True, normed=True
            )
            # 提取4个特征，赋值给当前像素
            glcm_feat[i, j, 0] = graycoprops(glcm, 'contrast').mean()
            glcm_feat[i, j, 1] = graycoprops(glcm, 'correlation').mean()
            glcm_feat[i, j, 2] = graycoprops(glcm, 'energy').mean()
            glcm_feat[i, j, 3] = graycoprops(glcm, 'homogeneity').mean()
    # return glcm_feat  # 形状为 (H, W, 4)，3维特征图
    return np.array([contrast, correlation, energy, homogeneity])
    
def extract_edge_feature(img):
    """
    提取Canny边缘特征（输入BGR图像）
    img: (H,W,3) 未归一化图像
    return: (H,W,1) 边缘特征图
    """
    blur = cv2.GaussianBlur(img, (3, 3), 0)
    edges = cv2.Canny(blur, 15, 70)  # 适配伪装弱边缘
    # 形态学闭运算填充间隙
    kernel = np.ones((3, 3), np.uint8)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
    return edges[:, :, np.newaxis]

def extract_hsv_feature(img):
    """
    提取HSV饱和度特征（输入BGR图像）
    img: (H,W,3) 未归一化图像
    return: (H,W,1) HSV特征图
    """
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    s_channel = cv2.normalize(hsv[:, :, 1], None, 0, 255, cv2.NORM_MINMAX)
    return s_channel[:, :, np.newaxis]

# def fuse_features(img):
#     """
#     融合3种特征与原始RGB图像
#     img: (H,W,3) BGR未归一化图像
#     return: (H,W,6) 融合图像（RGB+GLCM+Edge+HSV）
#     """
#     glcm_feat = extract_glcm_feature(img)
#     edge_feat = extract_edge_feature(img)
#     hsv_feat = extract_hsv_feature(img)
#     # 拼接：RGB(3) + GLCM(1) + Edge(1) + HSV(1)
#     fused_img = np.concatenate([img, glcm_feat, edge_feat, hsv_feat], axis=-1)
#     return fused_img
def fuse_features(img_bgr):
    H, W = img_bgr.shape[0], img_bgr.shape[1]  # 图像的H, W
    
    # 1. 获取GLCM全局特征（1维），扩展为 (H, W, 4)
    glcm_feat = extract_glcm_feature(img_bgr)  # 形状 (4,)
    glcm_feat = np.tile(glcm_feat, (H, W, 1))  # 扩展为 (H, W, 4)
    
    # 2. 其他特征同理，确保维度为 (H, W, C)
    edge_feat = extract_edge_feature(img_bgr)  # 假设为 (H, W)
    edge_feat = edge_feat[..., np.newaxis]  # 扩展为 (H, W, 1)
    
    hsv_feat = extract_hsv_feature(img_bgr)  # 假设为 (H, W, 3)
    
    # 3. 拼接（所有都是3维，维度匹配）
    fused_img = np.concatenate([img_bgr, glcm_feat, edge_feat, hsv_feat], axis=-1)
    return fused_img

# 测试特征融合（可选）
if __name__ == '__main__':
    img = cv2.imread("../data/visual_images/1.jpg")  # 替换为实际测试图
    fused = fuse_features(img)
    print(f"融合后图像形状：{fused.shape}")  # 应输出 (H,W,6)
import cv2
import numpy as np

def extract_glcm_feature(img):
    """
    提取GLCM纹理特征（输入BGR图像）
    img: (H,W,3) 未归一化图像
    return: (H,W,1) 纹理特征图
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # 多角度GLCM（0°/45°/90°/135°）
    distances = [1]
    angles = [0, np.pi/4, np.pi/2, 3*np.pi/4]
    glcm = cv2.texture.GLCM_create(
        distances=distances, angles=angles, symmetric=True, normed=True
    )
    glcm_feat = glcm.compute(gray)
    # 取对比度均值
    contrast = np.mean(glcm_feat[:, :, 1], axis=-1)
    # 归一化到0-255
    contrast = cv2.normalize(contrast, None, 0, 255, cv2.NORM_MINMAX)
    return contrast[:, :, np.newaxis]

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

def fuse_features(img):
    """
    融合3种特征与原始RGB图像
    img: (H,W,3) BGR未归一化图像
    return: (H,W,6) 融合图像（RGB+GLCM+Edge+HSV）
    """
    glcm_feat = extract_glcm_feature(img)
    edge_feat = extract_edge_feature(img)
    hsv_feat = extract_hsv_feature(img)
    # 拼接：RGB(3) + GLCM(1) + Edge(1) + HSV(1)
    fused_img = np.concatenate([img, glcm_feat, edge_feat, hsv_feat], axis=-1)
    return fused_img

# 测试特征融合（可选）
if __name__ == '__main__':
    img = cv2.imread("../data/visual_images/1.jpg")  # 替换为实际测试图
    fused = fuse_features(img)
    print(f"融合后图像形状：{fused.shape}")  # 应输出 (H,W,6)
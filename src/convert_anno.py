import json
import os
from pathlib import Path

def convert_camo_json_to_yolo(json_path, img_dir, save_label_dir):
    """
    转换CAMO的JSON标注为YOLO格式txt标注
    :param json_path: train.json/test.json路径
    :param img_dir: 对应图像目录（train/test）
    :param save_label_dir: YOLO标注保存目录
    """
    # 创建标注保存目录
    os.makedirs(save_label_dir, exist_ok=True)
    
    # 读取JSON标注
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    # CAMO数据集只有1类（camouflage），类别ID为0
    class_id = 0
    
    for img_name, anno in data.items():
        # 图像路径
        img_path = os.path.join(img_dir, img_name)
        if not os.path.exists(img_path):
            print(f"跳过不存在的图像：{img_name}")
            continue
        
        # 获取图像尺寸（计算归一化坐标）
        import cv2
        img = cv2.imread(img_path)
        h, w = img.shape[:2]
        
        # 解析标注（polygon → 最小外接矩形，适配YOLO的bbox）
        polygons = anno['segmentation']
        if not polygons:
            continue
        
        # 转换polygon为bbox（xmin, ymin, xmax, ymax）
        all_x = []
        all_y = []
        for poly in polygons:
            all_x.extend(poly[::2])
            all_y.extend(poly[1::2])
        xmin = min(all_x)
        ymin = min(all_y)
        xmax = max(all_x)
        ymax = max(all_y)
        
        # YOLO格式：class_id cx cy w h（归一化）
        cx = (xmin + xmax) / 2 / w
        cy = (ymin + ymax) / 2 / h
        bw = (xmax - xmin) / w
        bh = (ymax - ymin) / h
        
        # 保存txt标注
        label_path = os.path.join(save_label_dir, Path(img_name).stem + '.txt')
        with open(label_path, 'w') as f:
            f.write(f"{class_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    
    print(f"✅ 标注转换完成：{json_path} → {save_label_dir}")

if __name__ == '__main__':
    # 项目根目录
    root = Path(__file__).parent.parent
    # CAMO数据集路径
    camo_root = root / "data/CAMO"
    
    # 转换训练集标注
    convert_camo_json_to_yolo(
        json_path=camo_root / "train.json",
        img_dir=camo_root / "train",
        save_label_dir=camo_root / "labels/train"
    )
    
    # 转换测试集标注（可选，代码用val，这里用test替代）
    convert_camo_json_to_yolo(
        json_path=camo_root / "test.json",
        img_dir=camo_root / "test",
        save_label_dir=camo_root / "labels/val"  # 代码用val，映射到test
    )
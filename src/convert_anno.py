import json
import os
import cv2
from pathlib import Path

def build_category_mapping(json_path):
    """
    从COCO格式JSON中构建category_id到class_id的映射（class_id从0开始）
    """
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    category_mapping = {}
    class_id = 0
    # 按category_id排序，确保映射稳定
    for cat in sorted(data['categories'], key=lambda x: x['id']):
        category_mapping[cat['id']] = class_id
        print(f"类别映射：{cat['id']}({cat['name']}) → class_id={class_id}")
        class_id += 1
    return category_mapping

def convert_coco_to_yolo(json_path, img_dir, save_label_dir):
    """
    转换COCO格式JSON标注为YOLO格式txt标注（支持多类别，适配segmentation为空时用bbox）
    """
    # 创建标注保存目录
    os.makedirs(save_label_dir, exist_ok=True)
    
    # 读取JSON
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    # 1. 构建图像ID到文件名/尺寸的映射
    img_info = {}  # key: image_id, value: (file_name, width, height)
    for img in data['images']:
        img_id = img['id']
        file_name = img['file_name']
        width = img['width']
        height = img['height']
        img_info[img_id] = (file_name, width, height)
    
    # 2. 构建类别映射
    cat_mapping = build_category_mapping(json_path)
    
    # 3. 按image_id分组标注
    anno_by_img_id = {}
    for anno in data['annotations']:
        img_id = anno['image_id']
        if img_id not in anno_by_img_id:
            anno_by_img_id[img_id] = []
        anno_by_img_id[img_id].append(anno)
    
    # 4. 生成YOLO标注文件
    success_count = 0
    skip_count = 0
    for img_id, annos in anno_by_img_id.items():
        # 检查图像信息是否存在
        if img_id not in img_info:
            print(f"跳过：image_id={img_id} 无对应图像信息")
            skip_count += 1
            continue
        file_name, img_w, img_h = img_info[img_id]
        
        # 图像路径
        img_path = os.path.join(img_dir, file_name)
        if not os.path.exists(img_path):
            print(f"跳过：图像不存在 {img_path}")
            skip_count += 1
            continue
        
        # 读取图像实际尺寸（若JSON中尺寸错误，用实际尺寸）
        img = cv2.imread(img_path)
        if img is None:
            print(f"跳过：无法读取图像 {img_path}")
            skip_count += 1
            continue
        real_h, real_w = img.shape[:2]
        if img_w != real_w or img_h != real_h:
            print(f"警告：{file_name} JSON尺寸({img_w}x{img_h})与实际({real_w}x{real_h})不符，使用实际尺寸")
            img_w, img_h = real_w, real_h
        
        # 生成标注内容
        label_lines = []
        for anno in annos:
            # 获取类别ID（映射为0开始的class_id）
            cat_id = anno['category_id']
            if cat_id not in cat_mapping:
                print(f"跳过：category_id={cat_id} 无对应映射")
                continue
            
            class_id = cat_mapping[cat_id]
            
            # 优先用segmentation，为空则用bbox
            if anno['segmentation'] and len(anno['segmentation']) > 0:
                # segmentation是多边形，计算最小外接矩形
                polygons = anno['segmentation']
                all_x = []
                all_y = []
                for poly in polygons:
                    all_x.extend(poly[::2])
                    all_y.extend(poly[1::2])
                xmin = min(all_x)
                ymin = min(all_y)
                xmax = max(all_x)
                ymax = max(all_y)
                bbox_w = xmax - xmin
                bbox_h = ymax - ymin
            else:
                # 用COCO bbox（xmin, ymin, width, height）
                xmin, ymin, bbox_w, bbox_h = anno['bbox']
                xmax = xmin + bbox_w
                ymax = ymin + bbox_h
            
            # 检查bbox有效性
            if bbox_w <= 0 or bbox_h <= 0:
                print(f"跳过：{file_name} 无效bbox {anno['bbox']}")
                continue
            
            # 转换为YOLO格式（归一化cx, cy, w, h）
            cx = (xmin + bbox_w / 2) / img_w
            cy = (ymin + bbox_h / 2) / img_h
            bw = bbox_w / img_w
            bh = bbox_h / img_h
            
            # 确保坐标在0-1范围内
            cx = max(0, min(1, cx))
            cy = max(0, min(1, cy))
            bw = max(0, min(1, bw))
            bh = max(0, min(1, bh))
            
            # 添加到标注行
            label_lines.append(f"{class_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        
        # 保存标注文件（一个图像对应一个txt）
        if label_lines:
            label_path = os.path.join(save_label_dir, Path(file_name).stem + '.txt')
            with open(label_path, 'w', encoding='utf-8') as f:
                f.write('\n'.join(label_lines))
            success_count += 1
        else:
            print(f"跳过：{file_name} 无有效标注")
            skip_count += 1
    
    # 打印统计信息
    print(f"\n===== 转换统计 =====")
    print(f"成功生成标注：{success_count} 个文件")
    print(f"跳过：{skip_count} 个图像/标注")
    print(f"标注保存目录：{os.path.abspath(save_label_dir)}")

if __name__ == '__main__':
    # 项目根目录
    root = Path(__file__).parent.parent
    camo_root = root / "data/CAMO"
    
    # 转换训练集（train.json + train图像目录）
    print("=== 开始转换训练集标注 ===")
    convert_coco_to_yolo(
        json_path=camo_root / "train.json",
        img_dir=camo_root / "train",
        save_label_dir=camo_root / "labels/train"
    )
    
    # 转换测试集（test.json + test图像目录，作为val）
    print("\n=== 开始转换测试集标注 ===")
    convert_coco_to_yolo(
        json_path=camo_root / "test.json",
        img_dir=camo_root / "test",
        save_label_dir=camo_root / "labels/val"
    )
    
    print("\n✅ 所有标注转换完成！")
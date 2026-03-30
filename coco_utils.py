#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""
COCO数据集工具类
用于加载和解析COCO格式的标注数据
"""

import os
import json
import numpy as np
from typing import Dict, List, Tuple, Optional
from collections import defaultdict


class COCODataset:
    """COCO数据集加载器"""

    def __init__(self, annotation_path: str, image_dir: str):
        """
        初始化COCO数据集

        Args:
            annotation_path: COCO标注文件路径
            image_dir: 图像目录
        """
        self.annotation_path = annotation_path
        self.image_dir = image_dir

        # 加载标注
        self._load_annotations()

    def _load_annotations(self):
        """加载COCO标注文件"""
        with open(self.annotation_path, 'r', encoding='utf-8') as f:
            self.coco_data = json.load(f)

        # 解析数据
        self.images = {img['id']: img for img in self.coco_data['images']}
        self.annotations = self.coco_data['annotations']
        self.categories = {cat['id']: cat for cat in self.coco_data['categories']}

        # 建立图像到标注的映射
        self.img_to_anns = defaultdict(list)
        for ann in self.annotations:
            self.img_to_anns[ann['image_id']].append(ann)

        print(f"加载完成: {len(self.images)} 张图像, {len(self.annotations)} 个标注, {len(self.categories)} 个类别")

    def get_image_ids(self) -> List[int]:
        """获取所有图像ID"""
        return list(self.images.keys())

    def get_image_path(self, image_id: int) -> str:
        """获取图像路径"""
        img_info = self.images[image_id]
        file_name = img_info['file_name']
        # 处理可能的路径前缀
        file_name = os.path.basename(file_name)
        return os.path.join(self.image_dir, file_name)

    def get_annotations(self, image_id: int) -> List[Dict]:
        """获取指定图像的标注"""
        return self.img_to_anns.get(image_id, [])

    def get_category_name(self, category_id: int) -> str:
        """获取类别名称"""
        cat = self.categories.get(category_id, {})
        return cat.get('name', f"category_{category_id}")

    def get_gt_detections(self, image_id: int) -> List[Dict]:
        """
        获取指定图像的Ground Truth检测框

        Returns:
            gt_detections: GT检测列表，格式与预测结果一致
        """
        anns = self.get_annotations(image_id)
        gt_dets = []

        for ann in anns:
            bbox = ann['bbox']  # COCO格式: [x, y, w, h]
            # 转换为 [x1, y1, x2, y2]
            x1, y1, w, h = bbox
            x2, y2 = x1 + w, y1 + h

            gt_dets.append({
                'bbox': [x1, y1, x2, y2],
                'category_id': ann['category_id'],
                'category_name': self.get_category_name(ann['category_id']),
                'id': ann.get('id', 0),
                'area': ann.get('area', w * h)
            })

        return gt_dets

    def get_image_info(self, image_id: int) -> Dict:
        """获取图像信息"""
        return self.images.get(image_id, {})

    def sample_images(self, num_samples: int, seed: int = 42) -> List[int]:
        """
        随机采样图像

        Args:
            num_samples: 采样数量
            seed: 随机种子

        Returns:
            采样的图像ID列表
        """
        np.random.seed(seed)
        image_ids = self.get_image_ids()
        num_samples = min(num_samples, len(image_ids))
        sampled = np.random.choice(image_ids, num_samples, replace=False)
        return sampled.tolist()

    def get_category_distribution(self) -> Dict[int, int]:
        """获取类别分布统计"""
        dist = defaultdict(int)
        for ann in self.annotations:
            dist[ann['category_id']] += 1
        return dict(dist)

    def print_statistics(self):
        """打印数据集统计信息"""
        print("\n" + "=" * 50)
        print("数据集统计信息")
        print("=" * 50)
        print(f"图像数量: {len(self.images)}")
        print(f"标注数量: {len(self.annotations)}")
        print(f"类别数量: {len(self.categories)}")

        # 类别分布
        print("\n类别分布:")
        cat_dist = self.get_category_distribution()
        for cat_id, count in sorted(cat_dist.items()):
            cat_name = self.get_category_name(cat_id)
            print(f"  {cat_name} (ID={cat_id}): {count}")

        # 每张图像的平均标注数
        avg_anns = len(self.annotations) / len(self.images) if self.images else 0
        print(f"\n每张图像平均标注数: {avg_anns:.2f}")

        # 标注框大小统计
        areas = [ann['area'] for ann in self.annotations if 'area' in ann]
        if areas:
            print(f"标注框面积 - 最小: {min(areas):.0f}, 最大: {max(areas):.0f}, 平均: {np.mean(areas):.0f}")
        print("=" * 50 + "\n")


def convert_to_coco_format(
    image_id: int,
    detections: List[Dict],
    score_threshold: float = 0.0
) -> List[Dict]:
    """
    将检测结果转换为COCO格式

    Args:
        image_id: 图像ID
        detections: 检测结果列表
        score_threshold: 分数阈值

    Returns:
        coco_results: COCO格式的结果列表
    """
    coco_results = []

    for det in detections:
        if det['score'] < score_threshold:
            continue

        x1, y1, x2, y2 = det['bbox']
        w, h = x2 - x1, y2 - y1

        result = {
            'image_id': image_id,
            'category_id': det['category_id'],
            'bbox': [float(x1), float(y1), float(w), float(h)],
            'score': float(det['score'])
        }
        coco_results.append(result)

    return coco_results


def save_coco_results(results: List[Dict], output_path: str):
    """保存COCO格式的结果"""
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"结果已保存到: {output_path}")

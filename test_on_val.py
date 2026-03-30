#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""
在验证集上快速测试模型性能
适用于快速筛选模型
"""

import os
import json
import argparse
from pathlib import Path
from datetime import datetime

import cv2
import yaml
import numpy as np
from tqdm import tqdm
from collections import defaultdict

from layout_detector import LayoutDetector
from coco_utils import COCODataset
from metrics import COCOEvaluator, match_detections


def quick_eval(
    model_path: str,
    annotation_path: str,
    image_dir: str,
    max_samples: int = 100,
    conf_threshold: float = 0.5,
    iou_threshold: float = 0.5,
    input_size: tuple = (800, 800)
):
    """
    快速评测模型

    Args:
        model_path: 模型路径
        annotation_path: 标注文件路径
        image_dir: 图像目录
        max_samples: 最大测试样本数
        conf_threshold: 置信度阈值
        iou_threshold: IoU阈值
        input_size: 输入尺寸

    Returns:
        metrics: 评测指标
    """
    print(f"\n{'='*60}")
    print(f"快速评测: {Path(model_path).name}")
    print(f"{'='*60}")

    # 加载模型
    print(f"\n加载模型...")
    detector = LayoutDetector(
        model_path=model_path,
        input_size=input_size,
        conf_threshold=conf_threshold
    )

    # 加载数据集
    print(f"加载数据集...")
    dataset = COCODataset(annotation_path, image_dir)
    dataset.print_statistics()

    # 采样
    image_ids = dataset.sample_images(max_samples)
    print(f"\n将测试 {len(image_ids)} 张图像\n")

    # 评测
    num_classes = len(dataset.categories)
    evaluator = COCOEvaluator(num_classes=num_classes, iou_thresholds=[iou_threshold])

    inference_times = []
    detections_per_image = []

    for image_id in tqdm(image_ids, desc="推理"):
        image_path = dataset.get_image_path(image_id)
        image = cv2.imread(image_path)

        if image is None:
            continue

        detections, inf_time = detector.detect(image)
        inference_times.append(inf_time)
        detections_per_image.append(len(detections))

        gt_dets = dataset.get_gt_detections(image_id)
        evaluator.add_result(image_id, gt_dets, detections)

    # 计算指标
    print("\n计算指标...")
    metrics = evaluator.evaluate()

    # 打印结果
    print("\n" + "="*60)
    print("评测结果")
    print("="*60)
    print(f"mAP@{int(iou_threshold*100)}:     {metrics[f'mAP@{int(iou_threshold*100)}']:.4f}")
    print(f"Precision:   {metrics['Precision']:.4f}")
    print(f"Recall:      {metrics['Recall']:.4f}")
    print(f"F1 Score:    {metrics['F1']:.4f}")
    print(f"\n推理时间:")
    print(f"  平均: {np.mean(inference_times):.2f} ms")
    print(f"  中位: {np.median(inference_times):.2f} ms")
    print(f"  FPS:  {1000/np.mean(inference_times):.2f}")
    print(f"\n平均每图检测框: {np.mean(detections_per_image):.1f}")
    print("="*60)

    # 每类详细指标
    per_class = evaluator.get_per_class_metrics()
    print("\n每类指标:")
    print(f"{'Class':<12} {'GT':<6} {'Pred':<6} {'Match':<6} {'Recall':<8} {'Precision':<10}")
    print("-"*60)
    for cat_id in sorted(per_class.keys()):
        m = per_class[cat_id]
        cat_name = dataset.get_category_name(cat_id)[:10]
        print(f"{cat_name:<12} {m['gt_count']:<6} {m['pred_count']:<6} {m['matched']:<6} "
              f"{m['recall']:<8.4f} {m['precision']:<10.4f}")

    return {
        'model_name': Path(model_path).name,
        'model_path': model_path,
        'metrics': metrics,
        'per_class': per_class,
        'timing': {
            'mean_ms': float(np.mean(inference_times)),
            'median_ms': float(np.median(inference_times)),
            'fps': float(1000/np.mean(inference_times))
        },
        'avg_detections': float(np.mean(detections_per_image))
    }


def compare_multiple_models(
    model_dir: str,
    annotation_path: str,
    image_dir: str,
    max_samples: int = 100,
    output_file: str = "model_comparison.json"
):
    """
    对比模型目录下的所有模型

    Args:
        model_dir: 模型目录
        annotation_path: 标注文件路径
        image_dir: 图像目录
        max_samples: 最大测试样本数
        output_file: 输出文件
    """
    model_dir = Path(model_dir)
    model_files = list(model_dir.glob("*.onnx"))

    if not model_files:
        print(f"在 {model_dir} 中没有找到 .onnx 模型文件")
        return

    print(f"找到 {len(model_files)} 个模型:")
    for mf in model_files:
        print(f"  - {mf.name}")

    results = []
    for model_path in model_files:
        try:
            result = quick_eval(
                model_path=str(model_path),
                annotation_path=annotation_path,
                image_dir=image_dir,
                max_samples=max_samples
            )
            results.append(result)
        except Exception as e:
            print(f"评测 {model_path.name} 时出错: {e}")

    # 保存结果
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\n对比结果已保存: {output_file}")

    # 打印对比表格
    print("\n" + "="*100)
    print("模型对比汇总")
    print("="*100)
    print(f"{'模型':<30} {'mAP@50':<10} {'Prec':<10} {'Rec':<10} {'F1':<10} {'Time(ms)':<12} {'FPS':<8}")
    print("-"*100)
    for r in results:
        m = r['metrics']
        t = r['timing']
        print(f"{r['model_name']:<30} {m['mAP@50']:<10.4f} {m['Precision']:<10.4f} "
              f"{m['Recall']:<10.4f} {m['F1']:<10.4f} {t['mean_ms']:<12.2f} {t['fps']:<8.2f}")
    print("="*100)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='验证集快速测试')
    parser.add_argument('--model', type=str, required=True,
                       help='模型路径或模型目录')
    parser.add_argument('--anno', type=str, required=True,
                       help='COCO标注文件路径')
    parser.add_argument('--images', type=str, required=True,
                       help='图像目录')
    parser.add_argument('--max-samples', type=int, default=100,
                       help='最大测试样本数')
    parser.add_argument('--compare-dir', action='store_true',
                       help='对比目录下所有模型')
    parser.add_argument('--output', type=str, default='quick_eval_result.json',
                       help='输出文件')
    parser.add_argument('--conf', type=float, default=0.5,
                       help='置信度阈值')
    parser.add_argument('--iou', type=float, default=0.5,
                       help='IoU阈值')

    args = parser.parse_args()

    if args.compare_dir:
        compare_multiple_models(
            model_dir=args.model,
            annotation_path=args.anno,
            image_dir=args.images,
            max_samples=args.max_samples,
            output_file=args.output
        )
    else:
        result = quick_eval(
            model_path=args.model,
            annotation_path=args.anno,
            image_dir=args.images,
            max_samples=args.max_samples,
            conf_threshold=args.conf,
            iou_threshold=args.iou
        )

        # 保存结果
        with open(args.output, 'w') as f:
            json.dump(result, f, indent=2)
        print(f"\n结果已保存: {args.output}")

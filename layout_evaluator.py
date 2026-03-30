#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""
布局模型评测主脚本
支持灵活配置模型、数据集和评测参数
"""

import os
import sys
import yaml
import json
import argparse
import time
from pathlib import Path
from typing import Dict, List
from datetime import datetime

import cv2
import numpy as np
from tqdm import tqdm

from layout_detector import LayoutDetector
from coco_utils import COCODataset, convert_to_coco_format, save_coco_results
from metrics import COCOEvaluator


class LayoutEvaluator:
    """布局模型评测器"""

    def __init__(self, config_path: str):
        """
        初始化评测器

        Args:
            config_path: 配置文件路径
        """
        # 加载配置
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)

        # 初始化输出目录
        self.output_dir = Path(self.config['eval']['output_dir'])
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # 创建子目录
        self.vis_dir = self.output_dir / 'visualizations'
        self.error_dir = self.output_dir / 'errors'
        self.vis_dir.mkdir(exist_ok=True)
        self.error_dir.mkdir(exist_ok=True)

        # 初始化日志
        self.log_file = self.output_dir / f'eval_log_{datetime.now().strftime("%Y%m%d_%H%M%S")}.txt'

    def log(self, message: str):
        """记录日志"""
        print(message)
        with open(self.log_file, 'a', encoding='utf-8') as f:
            f.write(message + '\n')

    def run(self):
        """运行完整评测流程"""
        self.log("=" * 60)
        self.log("布局模型评测开始")
        self.log(f"时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        self.log("=" * 60)

        # 1. 初始化模型
        model_config = self.config['model']
        self.log(f"\n[1/5] 加载模型: {model_config['path']}")

        detector = LayoutDetector(
            model_path=model_config['path'],
            input_size=tuple(model_config['input_size']),
            conf_threshold=model_config['conf_threshold'],
            nms_threshold=model_config['nms_threshold'],
            class_names=model_config.get('class_names', {})
        )

        # 2. 加载数据集
        dataset_config = self.config['dataset']
        self.log(f"\n[2/5] 加载数据集")
        self.log(f"  图像目录: {dataset_config['image_dir']}")
        self.log(f"  标注文件: {dataset_config['annotation_path']}")

        dataset = COCODataset(
            annotation_path=dataset_config['annotation_path'],
            image_dir=dataset_config['image_dir']
        )
        dataset.print_statistics()

        # 3. 性能基准测试
        if self.config.get('benchmark', {}).get('enabled', False):
            self.log(f"\n[3/5] 性能基准测试")
            bench_config = self.config['benchmark']
            perf_results = detector.benchmark(
                num_warmup=bench_config['warmup_rounds'],
                num_runs=bench_config['test_rounds']
            )

            self.log(f"  平均推理时间: {perf_results['mean_ms']:.2f} ms")
            self.log(f"  FPS: {perf_results['fps']:.2f}")
            self.log(f"  最小/最大: {perf_results['min_ms']:.2f} / {perf_results['max_ms']:.2f} ms")

            # 保存性能结果
            with open(self.output_dir / 'benchmark.json', 'w') as f:
                json.dump(perf_results, f, indent=2)

        # 4. 推理测试集
        self.log(f"\n[4/5] 在测试集上推理")

        max_samples = dataset_config.get('max_samples')
        if max_samples:
            image_ids = dataset.sample_images(max_samples)
            self.log(f"  随机采样 {max_samples} 张图像进行测试")
        else:
            image_ids = dataset.get_image_ids()
            self.log(f"  测试全部 {len(image_ids)} 张图像")

        # 存储结果
        all_results = []
        all_inference_times = []

        # 初始化评测器
        num_classes = len(model_config.get('class_names', {}))
        evaluator = COCOEvaluator(
            num_classes=num_classes,
            iou_thresholds=self.config['eval'].get('iou_thresholds', [0.5])
        )

        # 按类别存储可视化结果计数
        vis_count_per_class = {i: 0 for i in range(num_classes)}
        max_vis = self.config['eval'].get('max_vis_per_class', 5)

        # 处理每张图像
        pbar = tqdm(image_ids, desc="推理进度")
        for image_id in pbar:
            # 加载图像
            image_path = dataset.get_image_path(image_id)
            image = cv2.imread(image_path)

            if image is None:
                self.log(f"  警告: 无法读取图像 {image_path}")
                continue

            # 推理
            detections, inference_time = detector.detect(image)
            all_inference_times.append(inference_time)

            # 更新进度条
            pbar.set_postfix({'time_ms': f'{inference_time:.1f}'})

            # 获取GT
            gt_dets = dataset.get_gt_detections(image_id)

            # 添加到评测器
            evaluator.add_result(image_id, gt_dets, detections)

            # 保存结果
            coco_results = convert_to_coco_format(image_id, detections)
            all_results.extend(coco_results)

            # 可视化
            if self.config['eval'].get('save_visualization', True):
                # 保存各类别的样本
                for det in detections:
                    cls_id = det['category_id']
                    if vis_count_per_class[cls_id] < max_vis:
                        vis_img = detector.visualize(image, detections)
                        # 同时画出GT
                        for gt in gt_dets:
                            x1, y1, x2, y2 = map(int, gt['bbox'])
                            cv2.rectangle(vis_img, (x1, y1), (x2, y2), (0, 255, 0), 2)

                        vis_path = self.vis_dir / f'vis_{dataset.get_category_name(cls_id)}_{vis_count_per_class[cls_id]}.jpg'
                        cv2.imwrite(str(vis_path), vis_img)
                        vis_count_per_class[cls_id] += 1

            # 保存错误案例
            if self.config['eval'].get('save_error_cases', True):
                # 检测漏检和误检
                from metrics import match_detections
                matched_gt, matched_pred, _ = match_detections(gt_dets, detections, 0.5)

                if len(matched_gt) != len(gt_dets) or len(matched_pred) != len(detections):
                    # 有错误
                    vis_img = detector.visualize(image, detections)
                    # 画出未匹配的GT（漏检）
                    for i, gt in enumerate(gt_dets):
                        if i not in matched_gt:
                            x1, y1, x2, y2 = map(int, gt['bbox'])
                            cv2.rectangle(vis_img, (x1, y1), (x2, y2), (0, 0, 255), 3)

                    error_path = self.error_dir / f'error_{image_id}.jpg'
                    cv2.imwrite(str(error_path), vis_img)

        # 保存检测结果
        save_coco_results(all_results, self.output_dir / 'predictions.json')

        # 5. 计算评测指标
        self.log(f"\n[5/5] 计算评测指标")

        # 打印详细报告
        metrics = evaluator.print_report()

        # 保存详细指标
        detailed_metrics = {
            'overall': metrics,
            'per_class': evaluator.get_per_class_metrics(),
            'config': self.config,
            'timing': {
                'mean_ms': float(np.mean(all_inference_times)),
                'std_ms': float(np.std(all_inference_times)),
                'total_images': len(all_inference_times)
            }
        }

        with open(self.output_dir / 'metrics.json', 'w') as f:
            json.dump(detailed_metrics, f, indent=2)

        # 推理时间统计
        self.log(f"\n推理时间统计:")
        self.log(f"  平均: {np.mean(all_inference_times):.2f} ms")
        self.log(f"  中位数: {np.median(all_inference_times):.2f} ms")
        self.log(f"  总时间: {np.sum(all_inference_times)/1000:.2f} s")

        self.log("\n" + "=" * 60)
        self.log("评测完成！")
        self.log(f"结果保存在: {self.output_dir}")
        self.log("=" * 60)

        return metrics


def compare_models(config_paths: List[str], output_dir: str = "comparison"):
    """
    对比多个模型的评测结果

    Args:
        config_paths: 多个模型的配置文件路径列表
        output_dir: 对比结果输出目录
    """
    results = []

    for config_path in config_paths:
        print(f"\n评测模型: {config_path}")
        evaluator = LayoutEvaluator(config_path)
        metrics = evaluator.run()

        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)

        results.append({
            'model_name': Path(config['model']['path']).stem,
            'model_path': config['model']['path'],
            'metrics': metrics,
            'config': config
        })

    # 生成对比报告
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 80)
    print("模型对比结果")
    print("=" * 80)
    print(f"{'Model':<30} {'mAP@50':<10} {'mAP@50:95':<10} {'Prec':<10} {'Recall':<10} {'F1':<10}")
    print("-" * 80)

    for r in results:
        m = r['metrics']
        print(f"{r['model_name']:<30} {m['mAP@50']:<10.4f} {m['mAP@50:95']:<10.4f} "
              f"{m['Precision']:<10.4f} {m['Recall']:<10.4f} {m['F1']:<10.4f}")

    print("=" * 80)

    # 保存对比结果
    with open(output_path / 'comparison.json', 'w') as f:
        json.dump(results, f, indent=2)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='布局模型评测工具')
    parser.add_argument('--config', type=str, default='config.yaml',
                       help='配置文件路径')
    parser.add_argument('--compare', nargs='+', default=None,
                       help='对比多个模型的配置文件')
    parser.add_argument('--output', type=str, default='comparison',
                       help='对比结果输出目录')

    args = parser.parse_args()

    if args.compare:
        # 对比模式
        compare_models(args.compare, args.output)
    else:
        # 单模型评测
        evaluator = LayoutEvaluator(args.config)
        evaluator.run()

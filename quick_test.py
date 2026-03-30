#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""
快速测试脚本 - 用于快速验证单个模型或对比多个模型
"""

import os
import sys
import argparse
from pathlib import Path

import cv2
import yaml
from layout_detector import LayoutDetector


def test_single_image(model_path: str, image_path: str, output_path: str = None, **kwargs):
    """
    测试单张图像

    Args:
        model_path: 模型路径
        image_path: 图像路径
        output_path: 输出路径
        **kwargs: 模型参数
    """
    print(f"加载模型: {model_path}")
    detector = LayoutDetector(model_path, **kwargs)

    print(f"读取图像: {image_path}")
    image = cv2.imread(image_path)
    if image is None:
        print(f"错误: 无法读取图像 {image_path}")
        return

    print("开始推理...")
    detections, inference_time = detector.detect(image)

    print(f"\n推理结果 (耗时: {inference_time:.2f} ms):")
    print("-" * 60)
    print(f"{'类别':<15} {'置信度':<10} {'位置 (x1,y1,x2,y2)'}")
    print("-" * 60)
    for det in detections:
        print(f"{det['category_name']:<15} {det['score']:<10.4f} {det['bbox']}")
    print("-" * 60)
    print(f"共检测到 {len(detections)} 个目标")

    # 可视化
    vis_image = detector.visualize(image, detections)

    if output_path:
        cv2.imwrite(output_path, vis_image)
        print(f"\n可视化结果已保存: {output_path}")
    else:
        # 显示结果
        cv2.imshow("Layout Detection Result", vis_image)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def compare_models_on_image(model_paths: list, image_path: str, output_dir: str = "compare_output"):
    """
    在单张图像上对比多个模型

    Args:
        model_paths: 模型路径列表
        image_path: 图像路径
        output_dir: 输出目录
    """
    from matplotlib import pyplot as plt
    import matplotlib.patches as patches

    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)

    image = cv2.imread(image_path)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    results = []

    for model_path in model_paths:
        model_name = Path(model_path).stem
        print(f"\n测试模型: {model_name}")

        detector = LayoutDetector(model_path)
        detections, inference_time = detector.detect(image)

        results.append({
            'name': model_name,
            'detections': detections,
            'time': inference_time
        })

    # 创建对比图
    n_models = len(results)
    fig, axes = plt.subplots(1, n_models + 1, figsize=(6 * (n_models + 1), 6))

    # 显示原图
    axes[0].imshow(image_rgb)
    axes[0].set_title("Original")
    axes[0].axis('off')

    # 显示每个模型的结果
    colors = plt.cm.tab10.colors

    for idx, result in enumerate(results):
        ax = axes[idx + 1]
        ax.imshow(image_rgb)
        ax.set_title(f"{result['name']}\n({result['time']:.1f} ms, {len(result['detections'])} boxes)")
        ax.axis('off')

        for det in result['detections']:
            x1, y1, x2, y2 = det['bbox']
            cls_id = det['category_id']
            color = colors[cls_id % len(colors)]

            rect = patches.Rectangle(
                (x1, y1), x2 - x1, y2 - y1,
                linewidth=2, edgecolor=color, facecolor='none'
            )
            ax.add_patch(rect)
            ax.text(x1, y1 - 5, f"{det['category_name']}: {det['score']:.2f}",
                   color=color, fontsize=8, weight='bold',
                   bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))

    plt.tight_layout()
    output_path = output_dir / f"compare_{Path(image_path).stem}.png"
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"\n对比结果已保存: {output_path}")

    # 打印对比表格
    print("\n" + "=" * 80)
    print("模型对比结果")
    print("=" * 80)
    print(f"{'模型':<30} {'推理时间(ms)':<15} {'检测框数量':<15}")
    print("-" * 80)
    for r in results:
        print(f"{r['name']:<30} {r['time']:<15.2f} {len(r['detections']):<15}")
    print("=" * 80)


def benchmark_model(model_path: str, num_warmup: int = 10, num_runs: int = 100):
    """
    对模型进行性能基准测试

    Args:
        model_path: 模型路径
        num_warmup: 预热次数
        num_runs: 测试次数
    """
    print(f"性能测试: {model_path}")
    detector = LayoutDetector(model_path)

    results = detector.benchmark(num_warmup=num_warmup, num_runs=num_runs)

    print("\n" + "=" * 60)
    print("性能测试结果")
    print("=" * 60)
    print(f"输入尺寸: {results['input_size']}")
    print(f"平均推理时间: {results['mean_ms']:.2f} ± {results['std_ms']:.2f} ms")
    print(f"FPS: {results['fps']:.2f}")
    print(f"最短时间: {results['min_ms']:.2f} ms")
    print(f"最长时间: {results['max_ms']:.2f} ms")
    print(f"中位时间: {results['median_ms']:.2f} ms")
    print("=" * 60)

    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='布局模型快速测试')
    parser.add_argument('--model', type=str, required=True,
                       help='模型路径 (可指定多个用空格分隔)')
    parser.add_argument('--image', type=str, required=True,
                       help='测试图像路径')
    parser.add_argument('--output', type=str, default=None,
                       help='输出路径')
    parser.add_argument('--compare', action='store_true',
                       help='对比多个模型')
    parser.add_argument('--benchmark', action='store_true',
                       help='进行性能测试')
    parser.add_argument('--conf', type=float, default=0.5,
                       help='置信度阈值')
    parser.add_argument('--nms', type=float, default=0.5,
                       help='NMS阈值')
    parser.add_argument('--size', type=int, nargs=2, default=[800, 800],
                       help='输入尺寸 (宽 高)')

    args = parser.parse_args()

    model_paths = args.model.split() if ' ' in args.model else [args.model]

    if args.benchmark:
        for model_path in model_paths:
            benchmark_model(model_path)
    elif args.compare and len(model_paths) > 1:
        compare_models_on_image(model_paths, args.image, args.output or "compare_output")
    else:
        test_single_image(
            model_path=model_paths[0],
            image_path=args.image,
            output_path=args.output,
            input_size=tuple(args.size),
            conf_threshold=args.conf,
            nms_threshold=args.nms
        )

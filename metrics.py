#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""
评测指标计算
包括IoU、Precision、Recall、mAP等
"""

import numpy as np
from typing import List, Dict, Tuple
from collections import defaultdict


def compute_iou(box1: List[float], box2: List[float]) -> float:
    """
    计算两个bbox的IoU

    Args:
        box1: [x1, y1, x2, y2]
        box2: [x1, y1, x2, y2]

    Returns:
        iou: IoU值
    """
    x1_1, y1_1, x2_1, y2_1 = box1
    x1_2, y1_2, x2_2, y2_2 = box2

    # 计算交集
    xi1 = max(x1_1, x1_2)
    yi1 = max(y1_1, y1_2)
    xi2 = min(x2_1, x2_2)
    yi2 = min(y2_1, y2_2)

    inter_width = max(0, xi2 - xi1)
    inter_height = max(0, yi2 - yi1)
    inter_area = inter_width * inter_height

    # 计算并集
    box1_area = (x2_1 - x1_1) * (y2_1 - y1_1)
    box2_area = (x2_2 - x1_2) * (y2_2 - y1_2)
    union_area = box1_area + box2_area - inter_area

    if union_area == 0:
        return 0.0

    return inter_area / union_area


def match_detections(
    gt_dets: List[Dict],
    pred_dets: List[Dict],
    iou_threshold: float = 0.5
) -> Tuple[List[int], List[int], List[float]]:
    """
    匹配GT和预测结果

    Args:
        gt_dets: Ground Truth检测列表
        pred_dets: 预测检测列表
        iou_threshold: IoU阈值

    Returns:
        matched_gt: 匹配的GT索引
        matched_pred: 匹配的预测索引
        ious: 匹配的IoU值
    """
    if len(gt_dets) == 0 or len(pred_dets) == 0:
        return [], [], []

    # 计算IoU矩阵
    iou_matrix = np.zeros((len(gt_dets), len(pred_dets)))
    for i, gt in enumerate(gt_dets):
        for j, pred in enumerate(pred_dets):
            if gt['category_id'] == pred['category_id']:
                iou_matrix[i, j] = compute_iou(gt['bbox'], pred['bbox'])

    matched_gt = []
    matched_pred = []
    ious = []

    # 贪心匹配
    iou_matrix_copy = iou_matrix.copy()
    while True:
        if iou_matrix_copy.size == 0:
            break

        max_iou = iou_matrix_copy.max()
        if max_iou < iou_threshold:
            break

        max_idx = np.unravel_index(iou_matrix_copy.argmax(), iou_matrix_copy.shape)
        gt_idx, pred_idx = max_idx

        matched_gt.append(gt_idx)
        matched_pred.append(pred_idx)
        ious.append(max_iou)

        # 删除已匹配的行和列
        iou_matrix_copy[gt_idx, :] = -1
        iou_matrix_copy[:, pred_idx] = -1

    return matched_gt, matched_pred, ious


class COCOEvaluator:
    """COCO风格评测器"""

    def __init__(self, num_classes: int, iou_thresholds: List[float] = None):
        """
        初始化评测器

        Args:
            num_classes: 类别数量
            iou_thresholds: IoU阈值列表，用于计算mAP
        """
        self.num_classes = num_classes
        self.iou_thresholds = iou_thresholds or [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]

        # 存储所有结果
        self.results = []

    def add_result(
        self,
        image_id: int,
        gt_dets: List[Dict],
        pred_dets: List[Dict]
    ):
        """
        添加一张图像的评测结果

        Args:
            image_id: 图像ID
            gt_dets: GT检测列表
            pred_dets: 预测检测列表
        """
        self.results.append({
            'image_id': image_id,
            'gt_dets': gt_dets,
            'pred_dets': pred_dets
        })

    def evaluate(self) -> Dict:
        """
        执行评测

        Returns:
            metrics: 评测指标字典
        """
        metrics = {}

        # 按类别计算AP
        for cat_id in range(self.num_classes):
            ap = self._compute_ap_for_class(cat_id)
            metrics[f'AP_class_{cat_id}'] = ap

        # 计算mAP@0.5
        map_50 = self._compute_map(iou_threshold=0.5)
        metrics['mAP@50'] = map_50

        # 计算mAP@0.5:0.95
        map_all = self._compute_map_all()
        metrics['mAP@50:95'] = map_all

        # 计算Precision和Recall
        precision, recall = self._compute_precision_recall(iou_threshold=0.5)
        metrics['Precision'] = precision
        metrics['Recall'] = recall
        metrics['F1'] = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

        return metrics

    def _compute_ap_for_class(self, class_id: int, iou_threshold: float = 0.5) -> float:
        """计算单个类别的AP"""
        # 收集该类别的所有GT和预测
        all_gt = []
        all_pred = []

        for result in self.results:
            gt_dets = [d for d in result['gt_dets'] if d['category_id'] == class_id]
            pred_dets = [d for d in result['pred_dets'] if d['category_id'] == class_id]

            all_gt.append(gt_dets)
            all_pred.append(pred_dets)

        # 按置信度排序所有预测
        scores = []
        tp = []
        fp = []
        total_gt = sum(len(gts) for gts in all_gt)

        if total_gt == 0:
            return 0.0

        for img_idx, (gts, preds) in enumerate(zip(all_gt, all_pred)):
            # 匹配
            matched_gt, matched_pred, _ = match_detections(gts, preds, iou_threshold)

            for pred_idx, pred in enumerate(preds):
                scores.append(pred['score'])
                if pred_idx in matched_pred:
                    tp.append(1)
                    fp.append(0)
                else:
                    tp.append(0)
                    fp.append(1)

        if len(scores) == 0:
            return 0.0

        # 按分数排序
        scores = np.array(scores)
        tp = np.array(tp)
        fp = np.array(fp)

        sorted_indices = np.argsort(-scores)
        tp = tp[sorted_indices]
        fp = fp[sorted_indices]

        # 计算累积
        tp_cumsum = np.cumsum(tp)
        fp_cumsum = np.cumsum(fp)

        # 计算Precision和Recall
        recalls = tp_cumsum / total_gt
        precisions = tp_cumsum / (tp_cumsum + fp_cumsum)

        # 计算AP (11点插值)
        ap = 0.0
        for t in np.linspace(0, 1, 11):
            if np.sum(recalls >= t) == 0:
                p = 0
            else:
                p = np.max(precisions[recalls >= t])
            ap += p / 11

        return float(ap)

    def _compute_map(self, iou_threshold: float = 0.5) -> float:
        """计算mAP"""
        aps = []
        for cat_id in range(self.num_classes):
            ap = self._compute_ap_for_class(cat_id, iou_threshold)
            aps.append(ap)
        return float(np.mean(aps))

    def _compute_map_all(self) -> float:
        """计算mAP@0.5:0.95"""
        maps = []
        for iou_thresh in self.iou_thresholds:
            map_at_thresh = self._compute_map(iou_thresh)
            maps.append(map_at_thresh)
        return float(np.mean(maps))

    def _compute_precision_recall(self, iou_threshold: float = 0.5) -> Tuple[float, float]:
        """计算Precision和Recall"""
        total_tp = 0
        total_fp = 0
        total_gt = 0

        for result in self.results:
            gt_dets = result['gt_dets']
            pred_dets = result['pred_dets']

            matched_gt, matched_pred, _ = match_detections(gt_dets, pred_dets, iou_threshold)

            total_tp += len(matched_gt)
            total_fp += len(pred_dets) - len(matched_pred)
            total_gt += len(gt_dets)

        precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
        recall = total_tp / total_gt if total_gt > 0 else 0

        return precision, recall

    def get_per_class_metrics(self) -> Dict:
        """获取每个类别的详细指标"""
        metrics = {}
        for cat_id in range(self.num_classes):
            # 统计该类别的GT和预测数量
            total_gt = 0
            total_pred = 0
            matched = 0

            for result in self.results:
                gt_dets = [d for d in result['gt_dets'] if d['category_id'] == cat_id]
                pred_dets = [d for d in result['pred_dets'] if d['category_id'] == cat_id]

                matched_gt, _, _ = match_detections(gt_dets, pred_dets, 0.5)

                total_gt += len(gt_dets)
                total_pred += len(pred_dets)
                matched += len(matched_gt)

            metrics[cat_id] = {
                'gt_count': total_gt,
                'pred_count': total_pred,
                'matched': matched,
                'precision': matched / total_pred if total_pred > 0 else 0,
                'recall': matched / total_gt if total_gt > 0 else 0,
                'AP@50': self._compute_ap_for_class(cat_id, 0.5)
            }

        return metrics

    def print_report(self):
        """打印评测报告"""
        metrics = self.evaluate()
        per_class = self.get_per_class_metrics()

        print("\n" + "=" * 60)
        print("布局模型评测报告")
        print("=" * 60)

        print("\n整体指标:")
        print(f"  mAP@50:      {metrics['mAP@50']:.4f}")
        print(f"  mAP@50:95:   {metrics['mAP@50:95']:.4f}")
        print(f"  Precision:   {metrics['Precision']:.4f}")
        print(f"  Recall:      {metrics['Recall']:.4f}")
        print(f"  F1 Score:    {metrics['F1']:.4f}")

        print("\n每类指标:")
        print("-" * 60)
        print(f"{'Class':<12} {'GT':<8} {'Pred':<8} {'Matched':<8} {'Recall':<8} {'AP@50':<8}")
        print("-" * 60)
        for cat_id, m in sorted(per_class.items()):
            print(f"{cat_id:<12} {m['gt_count']:<8} {m['pred_count']:<8} "
                  f"{m['matched']:<8} {m['recall']:.4f}   {m['AP@50']:.4f}")

        print("=" * 60 + "\n")

        return metrics

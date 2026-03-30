#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""
模型适配器 - 用于适配不同ONNX模型的输出格式

如果你的模型输出格式与默认实现不同，可以继承此类并重写相关方法
"""

import numpy as np
from typing import List, Dict, Tuple
from layout_detector import LayoutDetector


class YOLOv5Adapter(LayoutDetector):
    """YOLOv5 模型适配器"""

    def postprocess(self, outputs, scale, pad, orig_shape):
        """YOLOv5后处理"""
        # YOLOv5输出格式: [batch, num_boxes, 4+1+num_classes]
        predictions = outputs[0][0]  # [num_boxes, 4+1+num_classes]

        # 过滤低置信度
        mask = predictions[:, 4] > self.conf_threshold
        predictions = predictions[mask]

        if len(predictions) == 0:
            return []

        # 提取boxes, scores, classes
        boxes = predictions[:, :4]  # x_center, y_center, w, h
        scores = predictions[:, 4:5] * predictions[:, 5:]  # obj_conf * cls_conf

        # 获取最大类别
        class_ids = scores.argmax(axis=1)
        max_scores = scores.max(axis=1)

        # 构建结果
        results = []
        for i in range(len(boxes)):
            if max_scores[i] < self.conf_threshold:
                continue

            # 转换中心点格式到角点格式
            xc, yc, w, h = boxes[i]
            x1 = xc - w / 2
            y1 = yc - h / 2
            x2 = xc + w / 2
            y2 = yc + h / 2

            # 还原到原图坐标
            scale_w = scale[0]
            scale_h = scale[1]
            pad_w = pad[0]
            pad_h = pad[1]

            x1 = (x1 - pad_w) / scale_w
            y1 = (y1 - pad_h) / scale_h
            x2 = (x2 - pad_w) / scale_w
            y2 = (y2 - pad_h) / scale_h

            # 裁剪边界
            x1 = max(0, min(x1, orig_shape[1]))
            y1 = max(0, min(y1, orig_shape[0]))
            x2 = max(0, min(x2, orig_shape[1]))
            y2 = max(0, min(y2, orig_shape[0]))

            results.append({
                'bbox': [float(x1), float(y1), float(x2), float(y2)],
                'score': float(max_scores[i]),
                'category_id': int(class_ids[i]),
                'category_name': self.class_names.get(int(class_ids[i]), f"class_{int(class_ids[i])}")
            })

        # NMS
        if len(results) > 0:
            boxes = np.array([r['bbox'] for r in results])
            scores = np.array([r['score'] for r in results])
            keep = self._nms(boxes, scores)
            results = [results[i] for i in keep]

        return results


class YOLOv8Adapter(LayoutDetector):
    """YOLOv8 模型适配器"""

    def postprocess(self, outputs, scale, pad, orig_shape):
        """YOLOv8后处理"""
        # YOLOv8输出格式: [batch, 4+num_classes, num_boxes]
        predictions = outputs[0][0]  # [4+num_classes, num_boxes]
        predictions = predictions.T  # [num_boxes, 4+num_classes]

        # 提取boxes和scores
        boxes = predictions[:, :4]  # x_center, y_center, w, h
        scores = predictions[:, 4:]  # num_classes

        # 获取最大类别
        class_ids = scores.argmax(axis=1)
        max_scores = scores.max(axis=1)

        # 过滤低置信度
        mask = max_scores > self.conf_threshold
        boxes = boxes[mask]
        max_scores = max_scores[mask]
        class_ids = class_ids[mask]

        if len(boxes) == 0:
            return []

        # 转换中心点格式到角点格式
        boxes_xyxy = np.zeros_like(boxes)
        boxes_xyxy[:, 0] = boxes[:, 0] - boxes[:, 2] / 2  # x1
        boxes_xyxy[:, 1] = boxes[:, 1] - boxes[:, 3] / 2  # y1
        boxes_xyxy[:, 2] = boxes[:, 0] + boxes[:, 2] / 2  # x2
        boxes_xyxy[:, 3] = boxes[:, 1] + boxes[:, 3] / 2  # y2

        # NMS
        keep = self._nms(boxes_xyxy, max_scores)
        boxes_xyxy = boxes_xyxy[keep]
        max_scores = max_scores[keep]
        class_ids = class_ids[keep]

        # 还原到原图坐标
        results = []
        scale_w, scale_h = scale
        pad_w, pad_h = pad

        for i in range(len(boxes_xyxy)):
            x1, y1, x2, y2 = boxes_xyxy[i]

            x1 = (x1 - pad_w) / scale_w
            y1 = (y1 - pad_h) / scale_h
            x2 = (x2 - pad_w) / scale_w
            y2 = (y2 - pad_h) / scale_h

            x1 = max(0, min(x1, orig_shape[1]))
            y1 = max(0, min(y1, orig_shape[0]))
            x2 = max(0, min(x2, orig_shape[1]))
            y2 = max(0, min(y2, orig_shape[0]))

            results.append({
                'bbox': [float(x1), float(y1), float(x2), float(y2)],
                'score': float(max_scores[i]),
                'category_id': int(class_ids[i]),
                'category_name': self.class_names.get(int(class_ids[i]), f"class_{int(class_ids[i])}")
            })

        return results


class RTDetrAdapter(LayoutDetector):
    """RT-DETR 模型适配器"""

    def postprocess(self, outputs, scale, pad, orig_shape):
        """RT-DETR后处理"""
        # RT-DETR通常输出 boxes, scores, labels
        # outputs[0]: boxes [batch, num_boxes, 4]
        # outputs[1]: scores [batch, num_boxes, num_classes]
        # outputs[2]: labels [batch, num_boxes]

        boxes = outputs[0][0]  # [num_boxes, 4]
        scores_all = outputs[1][0]  # [num_boxes, num_classes]

        # 获取最大类别
        class_ids = scores_all.argmax(axis=1)
        max_scores = scores_all.max(axis=1)

        # 过滤低置信度
        mask = max_scores > self.conf_threshold
        boxes = boxes[mask]
        max_scores = max_scores[mask]
        class_ids = class_ids[mask]

        if len(boxes) == 0:
            return []

        # NMS
        keep = self._nms(boxes, max_scores)
        boxes = boxes[keep]
        max_scores = max_scores[keep]
        class_ids = class_ids[keep]

        # 还原到原图坐标
        results = []
        scale_w, scale_h = scale
        pad_w, pad_h = pad

        for i in range(len(boxes)):
            x1, y1, x2, y2 = boxes[i]

            x1 = (x1 - pad_w) / scale_w
            y1 = (y1 - pad_h) / scale_h
            x2 = (x2 - pad_w) / scale_w
            y2 = (y2 - pad_h) / scale_h

            x1 = max(0, min(x1, orig_shape[1]))
            y1 = max(0, min(y1, orig_shape[0]))
            x2 = max(0, min(x2, orig_shape[1]))
            y2 = max(0, min(y2, orig_shape[0]))

            results.append({
                'bbox': [float(x1), float(y1), float(x2), float(y2)],
                'score': float(max_scores[i]),
                'category_id': int(class_ids[i]),
                'category_name': self.class_names.get(int(class_ids[i]), f"class_{int(class_ids[i])}")
            })

        return results


class PaddleDetectionAdapter(LayoutDetector):
    """PaddleDetection模型适配器 (如PP-YOLOE, PicoDet等)"""

    def postprocess(self, outputs, scale, pad, orig_shape):
        """PaddleDetection后处理"""
        # PaddleDetection通常输出: [num_boxes, 6] (x1, y1, x2, y2, score, class)
        # 或者两个输出: boxes和scores

        if len(outputs) == 1:
            # [num_boxes, 6] 格式
            predictions = outputs[0]
            if predictions.ndim == 3:
                predictions = predictions[0]  # 去掉batch维度

            boxes = predictions[:, :4]
            scores = predictions[:, 4]
            class_ids = predictions[:, 5].astype(int)
        else:
            # 多输出格式
            boxes = outputs[0][0]  # [num_boxes, 4]
            scores_classes = outputs[1][0]  # [num_boxes, num_classes+1] 或 [num_boxes, 2]

            if scores_classes.shape[1] > 2:
                # [score, class_id, ...]
                scores = scores_classes[:, 0]
                class_ids = scores_classes[:, 1].astype(int)
            else:
                scores = scores_classes[:, 1]
                class_ids = scores_classes[:, 0].astype(int)

        # 过滤低置信度
        mask = scores > self.conf_threshold
        boxes = boxes[mask]
        scores = scores[mask]
        class_ids = class_ids[mask]

        if len(boxes) == 0:
            return []

        # NMS
        keep = self._nms(boxes, scores)
        boxes = boxes[keep]
        scores = scores[keep]
        class_ids = class_ids[keep]

        # 还原到原图坐标
        results = []
        scale_w, scale_h = scale
        pad_w, pad_h = pad

        for i in range(len(boxes)):
            x1, y1, x2, y2 = boxes[i]

            x1 = (x1 - pad_w) / scale_w
            y1 = (y1 - pad_h) / scale_h
            x2 = (x2 - pad_w) / scale_w
            y2 = (y2 - pad_h) / scale_h

            x1 = max(0, min(x1, orig_shape[1]))
            y1 = max(0, min(y1, orig_shape[0]))
            x2 = max(0, min(x2, orig_shape[1]))
            y2 = max(0, min(y2, orig_shape[0]))

            results.append({
                'bbox': [float(x1), float(y1), float(x2), float(y2)],
                'score': float(scores[i]),
                'category_id': int(class_ids[i]),
                'category_name': self.class_names.get(int(class_ids[i]), f"class_{int(class_ids[i])}")
            })

        return results


def create_detector(model_path: str, model_type: str = "auto", **kwargs) -> LayoutDetector:
    """
    工厂函数 - 根据模型类型创建对应的检测器

    Args:
        model_path: 模型路径
        model_type: 模型类型 ("yolov5", "yolov8", "rtdetr", "paddle", "auto")
        **kwargs: 其他参数

    Returns:
        detector: 对应的检测器实例
    """
    adapters = {
        'yolov5': YOLOv5Adapter,
        'yolov8': YOLOv8Adapter,
        'rtdetr': RTDetrAdapter,
        'paddle': PaddleDetectionAdapter,
        'paddledet': PaddleDetectionAdapter,
    }

    if model_type == "auto":
        # 根据模型文件名自动推断
        model_name = model_path.lower()
        if 'yolov5' in model_name or 'yolov7' in model_name:
            model_type = 'yolov5'
        elif 'yolov8' in model_name or 'yolov9' in model_name:
            model_type = 'yolov8'
        elif 'rtdetr' in model_name:
            model_type = 'rtdetr'
        elif 'ppyoloe' in model_name or 'picodet' in model_name or 'pp' in model_name:
            model_type = 'paddle'
        else:
            model_type = 'default'
            return LayoutDetector(model_path, **kwargs)

    adapter_class = adapters.get(model_type, LayoutDetector)
    return adapter_class(model_path, **kwargs)


if __name__ == '__main__':
    # 测试适配器
    import cv2

    model_path = "model/your_model.onnx"
    image_path = "test.jpg"

    # 自动推断模型类型
    detector = create_detector(model_path, model_type="auto")

    image = cv2.imread(image_path)
    detections, time = detector.detect(image)

    print(f"检测到 {len(detections)} 个目标")
    for det in detections:
        print(f"  {det['category_name']}: {det['score']:.4f}")

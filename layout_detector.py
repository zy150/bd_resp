#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""
布局检测ONNX模型推理类
支持灵活的模型切换和配置
"""

import os
import time
import numpy as np
import cv2
import onnxruntime as ort
from typing import List, Dict, Tuple, Optional


class LayoutDetector:
    """布局检测器 - 支持ONNX模型"""

    def __init__(
        self,
        model_path: str,
        input_size: Tuple[int, int] = (800, 800),
        conf_threshold: float = 0.5,
        nms_threshold: float = 0.5,
        class_names: Optional[Dict[int, str]] = None,
        providers: Optional[List[str]] = None
    ):
        """
        初始化布局检测器

        Args:
            model_path: ONNX模型路径
            input_size: 模型输入尺寸 (宽, 高)
            conf_threshold: 置信度阈值
            nms_threshold: NMS IoU阈值
            class_names: 类别名称字典 {id: name}
            providers: ONNX Runtime providers, None则自动选择
        """
        self.model_path = model_path
        self.input_size = input_size  # (W, H)
        self.conf_threshold = conf_threshold
        self.nms_threshold = nms_threshold
        self.class_names = class_names or {}

        # 加载模型
        self._load_model(providers)

    def _load_model(self, providers: Optional[List[str]] = None):
        """加载ONNX模型"""
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"模型文件不存在: {self.model_path}")

        # 自动选择providers
        if providers is None:
            providers = ort.get_available_providers()
            # 优先使用GPU
            if 'CUDAExecutionProvider' in providers:
                providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
            else:
                providers = ['CPUExecutionProvider']

        # 创建推理会话
        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.session = ort.InferenceSession(
            self.model_path,
            sess_options=sess_options,
            providers=providers
        )

        # 获取输入输出信息
        self.input_name = self.session.get_inputs()[0].name
        self.input_shape = self.session.get_inputs()[0].shape
        self.output_names = [o.name for o in self.session.get_outputs()]

        print(f"模型加载成功: {self.model_path}")
        print(f"Providers: {providers}")
        print(f"输入形状: {self.input_shape}")
        print(f"输出名称: {self.output_names}")

    def preprocess(self, image: np.ndarray) -> Tuple[np.ndarray, Tuple[float, float], Tuple[float, float]]:
        """
        图像预处理

        Args:
            image: 原始图像 (H, W, C) BGR格式

        Returns:
            input_tensor: 预处理后的张量
            scale: (scale_w, scale_h) 缩放比例
            pad: (pad_w, pad_h) 填充尺寸
        """
        h, w = image.shape[:2]
        target_w, target_h = self.input_size

        # 计算缩放比例
        scale = min(target_w / w, target_h / h)
        new_w, new_h = int(w * scale), int(h * scale)

        # 缩放图像
        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        # 创建画布并填充
        padded = np.full((target_h, target_w, 3), 114, dtype=np.uint8)
        padded[:new_h, :new_w] = resized

        # 归一化 (假设模型需要0-1或-1到1的输入，根据实际模型调整)
        input_tensor = padded.astype(np.float32) / 255.0

        # HWC to CHW
        input_tensor = input_tensor.transpose(2, 0, 1)

        # 添加batch维度
        input_tensor = np.expand_dims(input_tensor, axis=0)

        # 计算pad (用于后处理还原坐标)
        pad_w = (target_w - new_w) / 2
        pad_h = (target_h - new_h) / 2

        return input_tensor, (scale, scale), (pad_w, pad_h)

    def postprocess(
        self,
        outputs: List[np.ndarray],
        scale: Tuple[float, float],
        pad: Tuple[float, float],
        orig_shape: Tuple[int, int]
    ) -> List[Dict]:
        """
        后处理 - 解析模型输出

        Args:
            outputs: 模型输出
            scale: 缩放比例
            pad: 填充尺寸
            orig_shape: 原始图像尺寸 (H, W)

        Returns:
            detections: 检测结果列表
        """
        # 这里需要根据实际模型输出格式调整
        # 假设输出格式为 [num_boxes, 6] 或 [num_boxes, 4+num_classes]

        detections = []

        # 假设模型输出是 [batch, num_boxes, 4+1+num_classes] 格式
        # 或者 [batch, num_boxes, 6] 格式 (x1, y1, x2, y2, conf, cls)

        # 示例：假设输出是 [num_boxes, 6]
        if len(outputs) == 1:
            preds = outputs[0]  # [num_boxes, 6]
        else:
            # 处理多输出情况
            preds = self._parse_multi_output(outputs)

        # 过滤低置信度
        mask = preds[:, 4] > self.conf_threshold
        preds = preds[mask]

        if len(preds) == 0:
            return detections

        # NMS
        keep = self._nms(preds[:, :4], preds[:, 4])
        preds = preds[keep]

        # 还原坐标到原图
        scale_w, scale_h = scale
        pad_w, pad_h = pad
        orig_h, orig_w = orig_shape

        for pred in preds:
            x1, y1, x2, y2, conf, cls_id = pred

            # 去除pad并还原缩放
            x1 = (x1 - pad_w) / scale_w
            y1 = (y1 - pad_h) / scale_h
            x2 = (x2 - pad_w) / scale_w
            y2 = (y2 - pad_h) / scale_h

            # 裁剪到图像边界
            x1 = max(0, min(x1, orig_w))
            y1 = max(0, min(y1, orig_h))
            x2 = max(0, min(x2, orig_w))
            y2 = max(0, min(y2, orig_h))

            det = {
                'bbox': [float(x1), float(y1), float(x2), float(y2)],
                'score': float(conf),
                'category_id': int(cls_id),
                'category_name': self.class_names.get(int(cls_id), f"class_{int(cls_id)}")
            }
            detections.append(det)

        return detections

    def _parse_multi_output(self, outputs: List[np.ndarray]) -> np.ndarray:
        """解析多输出模型的输出（根据实际模型结构调整）"""
        # 默认处理YOLO风格输出
        # 如果有多个输出，可能是不同尺度的特征图
        all_preds = []
        for output in outputs:
            if output.ndim == 3:  # [batch, num_boxes, features]
                all_preds.append(output.reshape(-1, output.shape[-1]))
            elif output.ndim == 2:
                all_preds.append(output)
        return np.concatenate(all_preds, axis=0)

    def _nms(self, boxes: np.ndarray, scores: np.ndarray) -> List[int]:
        """非极大值抑制"""
        x1 = boxes[:, 0]
        y1 = boxes[:, 1]
        x2 = boxes[:, 2]
        y2 = boxes[:, 3]

        areas = (x2 - x1) * (y2 - y1)
        order = scores.argsort()[::-1]

        keep = []
        while order.size > 0:
            i = order[0]
            keep.append(i)

            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])

            w = np.maximum(0.0, xx2 - xx1)
            h = np.maximum(0.0, yy2 - yy1)
            inter = w * h

            iou = inter / (areas[i] + areas[order[1:]] - inter)

            inds = np.where(iou <= self.nms_threshold)[0]
            order = order[inds + 1]

        return keep

    def detect(self, image: np.ndarray) -> Tuple[List[Dict], float]:
        """
        检测单张图像

        Args:
            image: 输入图像 (H, W, C) BGR格式

        Returns:
            detections: 检测结果列表
            inference_time: 推理时间(ms)
        """
        orig_shape = image.shape[:2]

        # 预处理
        input_tensor, scale, pad = self.preprocess(image)

        # 推理
        start_time = time.time()
        outputs = self.session.run(self.output_names, {self.input_name: input_tensor})
        inference_time = (time.time() - start_time) * 1000  # ms

        # 后处理
        detections = self.postprocess(outputs, scale, pad, orig_shape)

        return detections, inference_time

    def detect_batch(self, images: List[np.ndarray]) -> Tuple[List[List[Dict]], float]:
        """
        批量检测（如果模型支持）

        Args:
            images: 图像列表

        Returns:
            all_detections: 每张图像的检测结果
            avg_inference_time: 平均推理时间(ms)
        """
        # TODO: 实现批量推理
        all_detections = []
        total_time = 0

        for img in images:
            dets, t = self.detect(img)
            all_detections.append(dets)
            total_time += t

        return all_detections, total_time / len(images)

    def benchmark(self, num_warmup: int = 10, num_runs: int = 100) -> Dict:
        """
        性能基准测试

        Args:
            num_warmup: 预热次数
            num_runs: 测试次数

        Returns:
            性能统计信息
        """
        # 创建随机输入
        dummy_input = np.random.randn(1, 3, self.input_size[1], self.input_size[0]).astype(np.float32)

        # 预热
        print(f"Warmup {num_warmup} rounds...")
        for _ in range(num_warmup):
            self.session.run(self.output_names, {self.input_name: dummy_input})

        # 测试
        print(f"Benchmarking {num_runs} rounds...")
        times = []
        for _ in range(num_runs):
            start = time.time()
            self.session.run(self.output_names, {self.input_name: dummy_input})
            times.append((time.time() - start) * 1000)

        times = np.array(times)

        results = {
            'mean_ms': float(np.mean(times)),
            'std_ms': float(np.std(times)),
            'min_ms': float(np.min(times)),
            'max_ms': float(np.max(times)),
            'median_ms': float(np.median(times)),
            'fps': float(1000.0 / np.mean(times)),
            'input_size': self.input_size,
            'model_path': self.model_path
        }

        return results

    def visualize(
        self,
        image: np.ndarray,
        detections: List[Dict],
        thickness: int = 2,
        font_scale: float = 0.6
    ) -> np.ndarray:
        """
        可视化检测结果

        Args:
            image: 原始图像
            detections: 检测结果
            thickness: 框线粗细
            font_scale: 字体大小

        Returns:
            vis_image: 可视化后的图像
        """
        vis_image = image.copy()

        # 为每个类别生成颜色
        np.random.seed(42)
        colors = {}
        for det in detections:
            cls_id = det['category_id']
            if cls_id not in colors:
                colors[cls_id] = tuple(np.random.randint(0, 255, 3).tolist())

        for det in detections:
            x1, y1, x2, y2 = map(int, det['bbox'])
            cls_id = det['category_id']
            cls_name = det['category_name']
            score = det['score']
            color = colors[cls_id]

            # 画框
            cv2.rectangle(vis_image, (x1, y1), (x2, y2), color, thickness)

            # 画标签
            label = f"{cls_name}: {score:.2f}"
            (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)

            cv2.rectangle(vis_image, (x1, y1 - text_h - 8), (x1 + text_w, y1), color, -1)
            cv2.putText(vis_image, label, (x1, y1 - 4),
                       cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 1)

        return vis_image

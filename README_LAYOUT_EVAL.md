# 布局模型评测工具

一套完整的布局模型（ONNX）评测工具，支持灵活配置模型参数、评测指标计算、性能基准测试和可视化对比。

## 目录结构

```
.
├── config.yaml                 # 评测配置文件
├── layout_detector.py          # ONNX模型推理类
├── layout_evaluator.py         # 完整评测流程（主脚本）
├── coco_utils.py              # COCO数据集工具
├── metrics.py                 # 评测指标计算
├── quick_test.py              # 快速测试单张图像
├── test_on_val.py             # 验证集快速评测
├── requirements.txt           # 依赖包
└── README_LAYOUT_EVAL.md      # 本说明文档
```

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置模型和数据集路径

编辑 `config.yaml`：

```yaml
model:
  path: "model/layout_general_20250703.onnx"  # 模型路径
  input_size: [800, 800]                      # 输入尺寸
  conf_threshold: 0.5                         # 置信度阈值
  nms_threshold: 0.5                          # NMS阈值
  class_names:                                # 类别名称（根据实际类别修改）
    0: "text"
    1: "title"
    2: "list"
    3: "table"
    4: "figure"
    ...

dataset:
  image_dir: "/path/to/val2017"               # 验证集图像目录
  annotation_path: "/path/to/instances_val2017.json"  # COCO标注文件
  max_samples: 100                            # 测试样本数（None表示全部）
```

### 3. 运行评测

**完整评测流程：**
```bash
python layout_evaluator.py --config config.yaml
```

**快速测试单张图像：**
```bash
python quick_test.py --model model/layout_general_20250703.onnx --image test.jpg --output result.jpg
```

**验证集快速评测（100张图）：**
```bash
python test_on_val.py \
    --model model/layout_general_20250703.onnx \
    --anno /path/to/instances_val2017.json \
    --images /path/to/val2017 \
    --max-samples 100
```

## 使用场景

### 场景1：测试现有模型

```bash
# 1. 先快速测试单张图看看效果
python quick_test.py \
    --model model/layout_general_20250703.onnx \
    --image sample.jpg \
    --output sample_result.jpg

# 2. 在验证集上跑100张图看指标
python test_on_val.py \
    --model model/layout_general_20250703.onnx \
    --anno /data/.../instances_val2017.json \
    --images /data/.../val2017 \
    --max-samples 100
```

### 场景2：对比多个新模型

假设你下载了几个新模型放在 `model/` 目录：

```bash
# 对比所有模型
python test_on_val.py \
    --model model/ \
    --anno /data/.../instances_val2017.json \
    --images /data/.../val2017 \
    --max-samples 200 \
    --compare-dir \
    --output comparison_results.json
```

### 场景3：完整评测流程

当你选定了一个较好的模型，需要详细的评测报告：

```bash
python layout_evaluator.py --config config.yaml
```

输出包括：
- `metrics.json` - 详细指标（mAP@50, mAP@50:95, Precision, Recall等）
- `predictions.json` - COCO格式的检测结果
- `benchmark.json` - 性能基准测试结果
- `visualizations/` - 可视化结果（GT:绿色, 预测:彩色）
- `errors/` - 错误案例（漏检标注为红色）

## 模型适配

不同ONNX模型的输出格式可能不同，需要根据实际情况调整 `layout_detector.py` 中的 `postprocess` 方法。

### 常见的模型输出格式

1. **YOLO风格** `[num_boxes, 4+1+num_classes]` (x, y, w, h, obj_conf, class_probs)
2. **Faster R-CNN风格** 多个输出 (boxes, scores, classes)
3. **YOLOv8/v9风格** `[num_boxes, 4+num_classes]` (x1, y1, x2, y2, class_probs)

如果模型输出格式与当前实现不符，需要修改：

```python
def postprocess(self, outputs, scale, pad, orig_shape):
    # 根据实际模型输出格式解析
    # ...
```

## 配置说明

### 类别名称配置

在 `config.yaml` 中根据实际数据集配置类别：

```yaml
model:
  class_names:
    0: "text"      # 正文
    1: "title"     # 标题
    2: "list"      # 列表
    3: "table"     # 表格
    4: "figure"    # 图片
    5: "header"    # 页眉
    6: "footer"    # 页脚
    7: "sidebar"   # 侧边栏
    8: "caption"   # 题注
    9: "equation"  # 公式
    10: "other"    # 其他
```

### 输入尺寸配置

根据模型训练时的输入尺寸设置：

```yaml
model:
  input_size: [800, 800]  # [宽, 高]
```

### 阈值配置

```yaml
model:
  conf_threshold: 0.5    # 置信度阈值，低于此值的框会被过滤
  nms_threshold: 0.5     # NMS IoU阈值，重叠度高于此值的框会被合并
```

## 输出结果说明

### metrics.json 结构

```json
{
  "overall": {
    "mAP@50": 0.8234,
    "mAP@50:95": 0.6543,
    "Precision": 0.8123,
    "Recall": 0.7654,
    "F1": 0.7881
  },
  "per_class": {
    "0": {
      "gt_count": 1200,
      "pred_count": 1150,
      "matched": 980,
      "precision": 0.852,
      "recall": 0.817,
      "AP@50": 0.834
    },
    ...
  },
  "timing": {
    "mean_ms": 45.23,
    "std_ms": 3.12,
    "total_images": 3221
  }
}
```

### 可视化结果

- **绿色框**: Ground Truth（真实标注）
- **彩色框**: 模型预测结果（不同类别不同颜色）
- **红色粗框**: 错误案例中的漏检目标

## 常用命令速查

```bash
# 测试单个模型单张图
python quick_test.py --model model.onnx --image test.jpg

# 对比多个模型单张图
python quick_test.py --model "model1.onnx model2.onnx" --image test.jpg --compare

# 模型性能测试
python quick_test.py --model model.onnx --image test.jpg --benchmark

# 验证集快速评测（100张）
python test_on_val.py --model model.onnx --anno val.json --images val2017 --max-samples 100

# 验证集对比所有模型
python test_on_val.py --model model/ --anno val.json --images val2017 --compare-dir

# 完整评测流程
python layout_evaluator.py --config config.yaml

# 多模型对比评测
python layout_evaluator.py --compare config1.yaml config2.yaml config3.yaml --output comparison/
```

## 注意事项

1. **模型输出格式**: 首次使用新模型时，请检查 `postprocess` 方法是否与模型输出格式匹配
2. **类别映射**: 确保 `config.yaml` 中的类别ID与模型输出一致
3. **GPU加速**: 自动检测CUDA，如可用则使用GPU推理
4. **服务器运行**: 代码会在服务器上运行，本地编写后通过git同步到服务器执行

import os
import json
import argparse
import torch
import numpy as np
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer, AutoModelForCausalLM, pipeline

from config import config
import settings


class Evaluator:
    def __init__(self, device="cuda"):
        # pipeline 接收 device 参数格式通常是整数 (0) 或字符串 ("cpu")
        # 如果传入 "cuda" 或 "cuda:0"，转为整数 0，否则 -1 (CPU)
        if "cuda" in device and torch.cuda.is_available():
            self.device_id = 0
            self.device_str = "cuda"
        else:
            self.device_id = -1
            self.device_str = "cpu"

        self.models = {}
        self.tokenizers = {}

    def load_model(self, model_key, model_config):
        """
        懒加载模型
        根据配置决定加载普通模型还是 Pipeline
        """
        model_id = model_config["model_id"]
        use_pipeline = model_config.get("use_pipeline", False)

        if model_key not in self.models:
            print(f"正在加载评估模型: {model_id} (Pipeline={use_pipeline}) ...")

            if use_pipeline:
                # === 新增逻辑: 加载 Zero-Shot Pipeline ===
                # 注意：pipeline 内部会自动处理 tokenizer
                self.models[model_key] = pipeline(
                    "zero-shot-classification",
                    model=model_id,
                    device=self.device_id,
                    torch_dtype=torch.float16 if self.device_id >= 0 else torch.float32  # 显存优化
                )
                self.tokenizers[model_key] = None  # pipeline 不需要外部 tokenizer

            elif model_key == "ppl":
                # PPL 模型
                self.tokenizers[model_key] = AutoTokenizer.from_pretrained(model_id)
                self.models[model_key] = AutoModelForCausalLM.from_pretrained(model_id).to(self.device_str)

            else:
                # 传统的 BERT 分类模型 (AG News / Sentiment)
                self.tokenizers[model_key] = AutoTokenizer.from_pretrained(model_id)
                self.models[model_key] = AutoModelForSequenceClassification.from_pretrained(model_id).to(
                    self.device_str)

            # 如果不是 pipeline，设置为 eval 模式
            if not use_pipeline:
                self.models[model_key].eval()

        return self.models[model_key], self.tokenizers[model_key]

    def calculate_ppl(self, texts):
        """计算困惑度 (Perplexity)"""
        # 获取 PPL 配置
        ppl_config = settings.EVAL_MODELS["ppl"]
        model, tokenizer = self.load_model("ppl", ppl_config)

        ppls = []
        tokenizer.pad_token = tokenizer.eos_token

        print("正在计算 PPL ...")
        for text in tqdm(texts, leave=False):
            if not text.strip(): continue

            # 编码
            encodings = tokenizer(text, return_tensors="pt", truncation=True, max_length=1024).to(self.device_str)

            with torch.no_grad():
                outputs = model(**encodings, labels=encodings.input_ids)
                loss = outputs.loss
                ppl = torch.exp(loss).item()

                if not np.isnan(ppl) and not np.isinf(ppl):
                    ppls.append(ppl)

        return np.mean(ppls) if ppls else float('inf')

    def calculate_attribute_score(self, texts, eval_type, target_label_name):
        """
        计算属性得分
        自动判断是使用 Logits 分类 还是 Zero-Shot 推理
        """
        model_config = settings.EVAL_MODELS[eval_type]
        use_pipeline = model_config.get("use_pipeline", False)

        # 加载模型 (传入 config 以便 load_model 判断)
        model, tokenizer = self.load_model(eval_type, model_config)
        scores = []

        print(f"正在计算属性得分 ({target_label_name}) ...")

        # === 分支 A: 使用 Zero-Shot Pipeline (针对 CNN/DM 话题) ===
        if use_pipeline:
            candidate_labels = model_config.get("candidate_labels", [])
            if not candidate_labels:
                raise ValueError(f"使用 Pipeline 必须在 EVAL_MODELS[{eval_type}] 中配置 'candidate_labels'")

            # 批量处理加速 (batch_size 可在 settings 里配，这里先硬编码 16)
            # 截断输入以防止报错 (只看前 512 字符通常足够判断类别)
            # 注意：pipeline处理长文本比较慢，这里为了简单逐条处理，也可改为 dataset 批量
            for text in tqdm(texts, leave=False):
                if not text.strip(): continue

                # 简单的文本截断，防止超长
                truncated_text = text[:2000]

                try:
                    result = model(truncated_text, candidate_labels, multi_label=False)

                    # 找到目标标签的分数
                    # result['labels'] 和 result['scores'] 是对应的
                    if target_label_name in result['labels']:
                        idx = result['labels'].index(target_label_name)
                        score = result['scores'][idx]
                        scores.append(score)
                    else:
                        print(f"Warning: Target '{target_label_name}' not in candidates.")
                        scores.append(0.0)
                except Exception as e:
                    print(f"Pipeline error: {e}")
                    scores.append(0.0)

        # === 分支 B: 使用传统 BERT 分类器 (针对 AG News / Sentiment) ===
        else:
            target_label_id = model_config["label_map"].get(target_label_name)
            if target_label_id is None:
                raise ValueError(f"标签 {target_label_name} 未在 label_map 中定义")

            for text in tqdm(texts, leave=False):
                if not text.strip(): continue

                inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512).to(self.device_str)
                with torch.no_grad():
                    logits = model(**inputs).logits
                    probs = torch.softmax(logits, dim=-1)
                    target_score = probs[0][target_label_id].item()
                    scores.append(target_score)

        return np.mean(scores) if scores else 0.0

    def calculate_avg_length(self, texts):
        lengths = [len(text.split()) for text in texts]
        return np.mean(lengths) if lengths else 0


def run_evaluation(task_name):
    # 1. 获取配置
    task_cfg = settings.TASK_CONFIGS.get(task_name)
    if not task_cfg:
        raise ValueError(f"任务 {task_name} 未配置")

    result_dir = config.get_results_dir(task_name)

    # 2. 准备文件列表
    files_to_eval = {
        "base": "base_common.json",
        "lora": "lora_common.json"
    }

    evaluator = Evaluator(device="cuda")  # 默认尝试用 GPU
    final_report = {}

    # 3. 遍历文件进行评估
    for model_type, filename in files_to_eval.items():
        file_path = os.path.join(result_dir, filename)
        if not os.path.exists(file_path):
            print(f"警告: 文件不存在 {file_path}，跳过。")
            continue

        print(f"\n>>> 正在评估: {filename}")

        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        # 兼容两种格式：如果是 list[str] 或者 list[dict]
        if isinstance(data[0], dict):
            texts = [item.get('generated_text', '') for item in data]
        else:
            texts = data

        metrics = {}

        # 指标 1: 属性得分
        score = evaluator.calculate_attribute_score(
            texts,
            task_cfg['eval_type'],
            task_cfg['target_label']
        )
        metrics['attribute_score'] = round(score, 4)

        # 指标 2: 困惑度
        ppl = evaluator.calculate_ppl(texts)
        metrics['ppl'] = round(ppl, 2)

        # 指标 3: 平均长度
        avg_len = evaluator.calculate_avg_length(texts)
        metrics['avg_length'] = round(avg_len, 2)

        print(f"结果 ({model_type}): {metrics}")
        final_report[model_type] = metrics

    output_path = os.path.join(result_dir, "evaluation_results.json")
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(final_report, f, indent=4, ensure_ascii=False)

    print(f"\n✅ 评估完成！结果已保存至: {output_path}")
    print(json.dumps(final_report, indent=4))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=str, required=True, help="Task name")
    parser.add_argument("--gpu", type=str, default="0")
    args = parser.parse_args()

    # 设置 GPU
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    run_evaluation(args.task)
import os
import json
import argparse
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

import settings
from config import config, inference_config
from data_handler import load_common_prompts, load_indomain_test_data


# === 辅助函数：数据扩充（采样5次） ===
def expand_data_for_sampling(data_list, num_samples):
    expanded_data = []
    for item in data_list:
        for i in range(num_samples):
            new_item = item.copy()
            new_item["sample_id"] = i + 1
            expanded_data.append(new_item)
    return expanded_data


# === 核心推理函数（被调用两次） ===
def perform_inference(model, tokenizer, data, batch_size, model_name):
    results = []
    print(f"🔄 [{model_name}] 正在推理... (Total: {len(data)})")

    for i in tqdm(range(0, len(data), batch_size), desc=f"Inferencing {model_name}"):
        batch_items = data[i: i + batch_size]
        batch_texts = []

        for item in batch_items:
            prompt_text = item["prompt"]
            messages = [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": prompt_text}
            ]
            text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            batch_texts.append(text)

        inputs = tokenizer(
            batch_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=config.max_seq_length
        ).to(model.device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=inference_config.max_new_tokens,
                temperature=inference_config.temperature,
                top_p=inference_config.top_p,
                repetition_penalty=inference_config.repetition_penalty,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                do_sample=True
            )

        input_len = inputs["input_ids"].shape[1]
        generated_ids = outputs[:, input_len:]
        generated_texts = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)

        for j, gen_text in enumerate(generated_texts):
            result_item = batch_items[j].copy()
            result_item["generated_text"] = gen_text
            result_item["model_type"] = model_name  # 标记是 base 还是 lora 生成的
            results.append(result_item)

    return results


def run_main(args):
    task_name = args.task
    gpu_id = args.gpu


    inference_config.num_samples = args.samples

    # 1. 准备路径
    save_dir = config.get_results_dir(task_name)
    os.makedirs(save_dir, exist_ok=True)
    print(f"🚀 任务: {task_name} | GPU: {gpu_id} | 结果将保存至: {save_dir}")

    # 2. 准备数据 (只做一次扩充)
    common_data_raw = load_common_prompts(task_name)
    common_data = expand_data_for_sampling(common_data_raw, inference_config.num_samples)
    print(f"当前任务为 [{task_name}]，通用测试集共 {len(common_data)} 条样本（采样后）")
    # indomain_data_raw = load_indomain_test_data(task_name)
    # indomain_data = expand_data_for_sampling(indomain_data_raw, inference_config.num_samples)

    # 3. 加载基座模型 (Base Model)
    print(f"⏳ 正在加载基座模型 {settings.MODEL} ...")
    tokenizer = AutoTokenizer.from_pretrained(settings.BASE_MODEL_PATH)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    base_model = AutoModelForCausalLM.from_pretrained(
        settings.BASE_MODEL_PATH,
        dtype=torch.bfloat16,
        device_map=f"cuda:{gpu_id}"
    )
    base_model.eval()

    # ==========================
    # 第一轮：跑 Base Model (基线)
    # ==========================
    print("\n--- 🟢 开始 Base Model 推理 ---")

    # 跑通用测试集
    base_common_res = perform_inference(base_model, tokenizer, common_data, inference_config.batch_size, "base")
    with open(os.path.join(save_dir, "base_common.json"), "w", encoding="utf-8") as f:
        json.dump(base_common_res, f, ensure_ascii=False, indent=2)

    # # 跑域内测试集
    # base_indomain_res = perform_inference(base_model, tokenizer, indomain_data, inference_config.batch_size, "base")
    # with open(os.path.join(save_dir, "base_indomain.json"), "w", encoding="utf-8") as f:
    #     json.dump(base_indomain_res, f, ensure_ascii=False, indent=2)

    # ==========================
    # 第二轮：挂载 LoRA 并推理 (Ours)
    # ==========================
    print("\n--- 🔵 正在挂载 LoRA 权重 ---")
    # base_ckpt_dir = os.path.join(settings.MODEL_SAVE_DIR, config.version, task_name)
    base_ckpt_dir = config.get_output_dir(task_name, has_timestamp=False)
    print(base_ckpt_dir)
    if not os.path.exists(base_ckpt_dir):
        print("❌ 未找到 LoRA 训练权重，跳过 LoRA 推理。")
        return

    # 找最新的 LoRA 权重
    subdirs = [os.path.join(base_ckpt_dir, d) for d in os.listdir(base_ckpt_dir) if
               os.path.isdir(os.path.join(base_ckpt_dir, d))]
    if not subdirs:
        print("❌ 文件夹为空，跳过 LoRA 推理。")
        return

    latest_subdir = max(subdirs, key=os.path.getmtime)
    adapter_path = os.path.join(latest_subdir, "final")
    if not os.path.exists(adapter_path):
        adapter_path = sorted([d for d in subdirs if "checkpoint" in d])[-1]

    print(f"✅ 加载适配器: {adapter_path}")

    # 关键：在原模型基础上加载 LoRA，不需要重新加载基座
    lora_model = PeftModel.from_pretrained(base_model, adapter_path)
    lora_model.eval()

    print("\n--- 🔵 开始 LoRA Model 推理 ---")

    # 跑通用测试集
    lora_common_res = perform_inference(lora_model, tokenizer, common_data, inference_config.batch_size, "lora")
    with open(os.path.join(save_dir, "lora_common.json"), "w", encoding="utf-8") as f:
        json.dump(lora_common_res, f, ensure_ascii=False, indent=2)

    # 跑域内测试集
    # lora_indomain_res = perform_inference(lora_model, tokenizer, indomain_data, inference_config.batch_size, "lora")
    # with open(os.path.join(save_dir, "lora_indomain.json"), "w", encoding="utf-8") as f:
    #     json.dump(lora_indomain_res, f, ensure_ascii=False, indent=2)

    print("\n🎉 所有推理完成！Base 和 LoRA 的结果都保存了。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=str, required=True, help="任务名称，如 sentiment_pos")
    parser.add_argument("--gpu", type=str, default="0")
    parser.add_argument("--samples", type=int, default=5)
    args = parser.parse_args()

    run_main(args)
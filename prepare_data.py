import os
os.environ["HF_ENDPOIN"]="https://hf-mirror.com"
import sys
from datasets import load_dataset
import pandas as pd
from tqdm import tqdm
import json
import torch
from transformers import pipeline
from transformers.pipelines.pt_utils import KeyDataset
# export HF_ENDPOINT=https://hf-mirror.com
# 将根目录加入路径，以便导入 settings
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import settings
from modelscope.msdatasets import MsDataset

def format_chat_template(instruction, output):
    """构造 Unsloth/HF 需要的 chat 格式"""
    return {
        "messages": [
            {"role": "user", "content": instruction},
            {"role": "assistant", "content": output}
        ]
    }


def process_sentiment():
    print(">>> 处理情感数据 (IMDb - Positive)...")
    # 1. 加载原始数据
    dataset = load_dataset("imdb", split="train")

    # 2. 过滤：只保留 Positive (label == 1)
    pos_dataset = dataset.filter(lambda x: x['label'] == 1)

    # 3. 取样 (比如只取前5000条，做实验够了)
    # 如果你想跑全量，就把 select 去掉
    subset = pos_dataset.shuffle(seed=42).select(range(5000))

    processed_data = []
    for item in tqdm(subset):
        # 这里我们定义 Prompt，告诉模型这个专家的任务是什么
        processed_data.append(format_chat_template(
            instruction="Write a text with a positive sentiment.",
            output=item['text']
        ))

    # 4. 保存
    save_path = settings.TASK_CONFIGS[settings.TASK_SENTIMENT]['local_train_file']
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    pd.DataFrame(processed_data).to_json(save_path, orient="records", lines=True, force_ascii=False)
    print(f"完成！训练集 保存至: {save_path}, 共 {len(processed_data)} 条")

    test_save_path = settings.TASK_CONFIGS[settings.TASK_SENTIMENT]['local_test_file']
    os.makedirs(os.path.dirname(test_save_path), exist_ok=True)
    pd.DataFrame(processed_data).to_json(test_save_path, orient="records", lines=True, force_ascii=False)
    print(f"完成！测试集 保存至: {save_path}, 共 {len(processed_data)} 条")

def process_topic():
    print(">>> 处理话题数据 (AG News - Sci/Tech)...")
    # 1. 加载
    dataset = load_dataset("ag_news", split="train")

    # 2. 过滤：AG News label: 0-World, 1-Sports, 2-Business, 3-Sci/Tech
    tech_dataset = dataset.filter(lambda x: x['label'] == 3)

    # 3. 取样
    subset = tech_dataset.shuffle(seed=42).select(range(5000))

    processed_data = []
    for item in tqdm(subset):
        processed_data.append(format_chat_template(
            instruction="Write a text discussing scientific and technological topics.",
            output=item['text']
        ))

    # 4. 保存
    save_path = settings.TASK_CONFIGS[settings.TASK_TOPIC]["local_train_file"]
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    pd.DataFrame(processed_data).to_json(save_path, orient="records", lines=True, force_ascii=False)
    print(f"完成！保存至: {save_path}, 共 {len(processed_data)} 条")

# --- CNN 预处理相关代码 ---
def get_or_create_raw_cnn_data():
    """
    检查是否存在已筛选的 CNN JSON 文件。
    如果存在直接加载；如果不存则下载、筛选、打标并保存。
    """
    output_file = os.path.join(settings.RAW_DATA_DIR, "cnn_dm_filtered_400tokens.json")
    print(output_file)
    if os.path.exists(output_file):
        print(f">>> 检测到缓存文件，直接加载: {output_file}")
        with open(output_file, 'r', encoding='utf-8') as f:
            return json.load(f)

    print(">>> 缓存未找到，开始处理 CNN/DailyMail (下载 -> 长度筛选 -> Zero-Shot打标)...")

    # 1. 加载数据集
    dataset = load_dataset("abisee/cnn_dailymail", "3.0.0", split="train")  # 可以先用 split="train[:5%]" 测试

    print(f"原始数量: {len(dataset)}")
    # 过滤逻辑：只保留单词数在 300~600 之间的
    dataset = dataset.filter(lambda x: 300 <= len(x['article'].split()) <= 600)
    print(f"长度筛选后数量: {len(dataset)}")

    # 2. 准备分类器
    device = 0 if torch.cuda.is_available() else -1
    classifier = pipeline("zero-shot-classification",
                          model="facebook/bart-large-mnli",
                          device=device,
                          torch_dtype=torch.float16)

    candidate_labels = ["sports", "politics", "entertainment", "business", "technology", "crime", "health"]
    filtered_data = []

    print("开始极速打标...")
    # 使用 Batch 处理
    for i, out in enumerate(tqdm(classifier(KeyDataset(dataset, "article"),
                                            candidate_labels=candidate_labels,
                                            multi_label=False,
                                            batch_size=64,  # 显存小可以改 32
                                            truncation=True),
                                 total=len(dataset))):

        # 拿到原始信息
        original_item = dataset[i]
        top_label = out['labels'][0]
        score = out['scores'][0]

        # 阈值 0.6
        if score > 0.6:
            entry = {
                "id": original_item['id'],
                "category": top_label,
                "content": original_item['article'],
                "summary": original_item['highlights']
            }
            filtered_data.append(entry)

    # 保存 Raw Data 供下次使用
    os.makedirs(os.path.dirname(settings.RAW_CNN_FILE), exist_ok=True)
    with open(settings.RAW_CNN_FILE, 'w', encoding='utf-8') as f:
        json.dump(filtered_data, f, indent=4)

    print(f"CNN 预处理完成！共筛选出 {len(filtered_data)} 条数据，已保存至 {settings.RAW_CNN_FILE}")
    return filtered_data


def process_cnn_tasks():
    """
    读取 Raw Data，根据 settings 中的配置，生成各个子任务的 jsonl 训练文件
    """
    print(">>> 开始分发 CNN 话题数据...")

    # 1. 获取全量数据
    raw_data = get_or_create_raw_cnn_data()
    df = pd.DataFrame(raw_data)

    # 2. 遍历 settings 中配置的所有 CNN 任务
    for task_name, config in settings.TASK_CONFIGS.items():
        # 只处理 source_type 为 cnn_dm 的任务
        if config.get("source_type") != "cnn_dm":
            continue

        target_category = config["category"]
        print(f"正在生成任务数据: {task_name} (Category: {target_category})...")

        # 筛选对应类别
        subset = df[df['category'] == target_category]

        # 如果你想做类别平衡（比如每个类只取前 1300 条），可以在这里加逻辑
        # subset = subset.head(1300)

        if len(subset) == 0:
            print(f"⚠️ 警告: 类别 {target_category} 没有数据，跳过！")
            continue

        processed_data = []
        for _, item in tqdm(subset.iterrows(), total=len(subset), desc=task_name):
            processed_data.append(format_chat_template(
                instruction=config["instruction"],  # 使用 settings 里配置好的 Prompt
                output=item['content']
            ))

        # 保存
        save_path = config['local_train_file']
        os.makedirs(os.path.dirname(save_path), exist_ok=True)

        # 写入 JSONL
        pd.DataFrame(processed_data).to_json(save_path, orient="records", lines=True, force_ascii=False)
        print(f"任务 {task_name} 完成！保存至: {save_path}, 共 {len(processed_data)} 条")


if __name__ == "__main__":
    # process_sentiment()
    # process_topic()
    process_cnn_tasks()
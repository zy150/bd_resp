import os
# --- 基础路径配置 ---
MODEL = "Qwen3-4B-Instruct-2507"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
RAW_DATA_DIR = os.path.join(DATA_DIR, "raw_data")
MODEL_PREFIX = os.path.join(BASE_DIR, MODEL)

# MODEL_SAVE_DIR = os.path.join(MODEL_PREFIX, f"checkpoints")
# MODEL_SAVE_DIR = os.path.join(BASE_DIR, "checkpoints")

# 建议用绝对路径，避免软链接出错
BASE_MODEL_PATH = f"/data/data/zyh/models/Qwen/{MODEL}"

# --- 任务名称枚举 (防止手误敲错) ---
TASK_SENTIMENT = "sentiment_pos"
TASK_TOPIC = "topic_tech"

# --- 数据集路径映射 ---
# 只需要在这里配置一次，代码里通过 task_name 自动找路径

# --- DeepSpeed 配置 (如果需要) ---
DS_CONFIG_PATH = os.path.join(BASE_DIR, "ds_config_zero3_fast.json")

EVAL_COMMON_PATH = os.path.join(DATA_DIR, "eval", "eval_common_prompts.json")

# cnn 文章生成任务指令
CNN_INSTRUCTIONS = {
    "business": "Write a comprehensive news article discussing business and economic topics.",
    "technology": "Write a comprehensive news article discussing scientific and technological topics.",
    "politics": "Write a comprehensive news article discussing political topics.",
    "health": "Write a comprehensive news article discussing health and medical topics.",
    "sports": "Write a comprehensive news article discussing sports events.",
}

TASK_CONFIGS = {
    "sentiment_pos": {
        "hf_name": "imdb",  # HuggingFace原始数据集名
        "local_train_file": os.path.join(DATA_DIR, "sentiment", "train.jsonl"),
        "local_test_file": os.path.join(DATA_DIR, "sentiment", "test.jsonl"),
        "filter_label": 1,  # 1=Positive, 0=Negative (用于评估时筛选)
        "label_col": "label",  # 数据集中标签列的名字
        "text_col": "text",  # 数据集中文本列的名字
        "eval_type": "sentiment",  # 对应 EVAL_MODELS 里的 key
        "target_label": "POSITIVE"  # 我们只关心这个标签的得分
    },
    "topic_tech": {
        "hf_name": "ag_news",
        "local_train_file": os.path.join(DATA_DIR, "topic", "train.jsonl"),
        "local_test_file": os.path.join(DATA_DIR, "topic", "test.jsonl"),
        "filter_label": 3,  # 3=Sci/Tech
        "label_col": "label",
        "text_col": "text",
        "eval_type": "topic",  # 对应 EVAL_MODELS 里的 key
        "target_label": "Sci/Tech"  # 我们只关心这个标签的得分
    },
    "topic_cnn_business": {
        "source_type": "cnn_dm",
        "category": "business",
        "local_train_file": os.path.join(DATA_DIR, "topic_cnn", "business.jsonl"),
        "instruction": CNN_INSTRUCTIONS["business"],
        "target_label": "business",  # 直接用自然语言标签
        "eval_type": "topic_zeroshot"  # 指向新的评测器
    },

    "topic_cnn_technology": {
        "source_type": "cnn_dm",
        "category": "technology",
        "local_train_file": os.path.join(DATA_DIR, "topic_cnn", "technology.jsonl"),
        "instruction": CNN_INSTRUCTIONS["technology"],
        "target_label": "technology",  # 不再映射到 Sci/Tech，直接用 technology
        "eval_type": "topic_zeroshot"
    },

    # Politics 终于有救了
    "topic_cnn_politics": {
        "source_type": "cnn_dm",
        "category": "politics",
        "local_train_file": os.path.join(DATA_DIR, "topic_cnn", "politics.jsonl"),
        "instruction": CNN_INSTRUCTIONS["politics"],
        "target_label": "politics",  # 直接评测 politics
        "eval_type": "topic_zeroshot"
    },

}

EVAL_MODELS = {
    "sentiment": {
        "model_id": "distilbert/distilbert-base-uncased-finetuned-sst-2-english",
        # 记录一下这个模型支持哪些 Label，防止写错
        "label_map": {"POSITIVE": 1, "NEGATIVE": 0}
    },
    "topic": {
        "model_id": "fabriceyhc/bert-base-uncased-ag_news",
        "label_map": {"World": 0, "Sports": 1, "Business": 2, "Sci/Tech": 3}
    },
    "topic_zeroshot": {
        "model_id": "facebook/bart-large-mnli",
        "use_pipeline": True,  # 标记这是一个 pipeline
        "candidate_labels": ["business", "technology", "politics", "sports", "health", "entertainment"]
    },
    "ppl": {
        "model_id": "gpt2",
        "max_length": 1024
    }
}

# 推理结果保存根目录
RESULTS_DIR = os.path.join(MODEL_PREFIX, "results")

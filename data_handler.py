import json
import os
from datasets import load_dataset

import settings
from config import inference_config
from settings import TASK_CONFIGS


def formatting_prompts_func(tokenizer, examples):
    """
    将数据格式化为模型需要的输入。
    假设数据格式已经是 {"messages": [{"role": "user",...}, ...]}
    """
    texts = tokenizer.apply_chat_template(
        examples["messages"],
        tokenize=False,
        add_generation_prompt=False,
    )
    return {"text": texts}


def load_and_process_dataset(task_name, tokenizer, test_size=0.1, seed=42):
    """
    加载、切分、格式化数据
    """
    cfg = settings.TASK_CONFIGS.get(task_name)
    data_path = cfg['local_train_file']
    if not data_path or not os.path.exists(data_path):
        raise FileNotFoundError(f"Task {task_name} 数据文件未找到: {data_path}")

    print(f"正在加载任务 [{task_name}] 数据: {data_path}")

    # 加载 JSONL
    raw_dataset = load_dataset("json", data_files=data_path, split="train")

    # 划分训练/验证集
    split_dataset = raw_dataset.train_test_split(test_size=test_size, seed=seed)
    train_dataset = split_dataset["train"]
    eval_dataset = split_dataset["test"]

    print(f"训练集大小: {len(train_dataset)} | 验证集大小: {len(eval_dataset)}")

    # 格式化处理函数 (闭包，传入tokenizer)
    def process_func(examples):
        return formatting_prompts_func(tokenizer, examples)

    # 多进程处理
    train_dataset = train_dataset.map(
        process_func,
        batched=True,
        num_proc=os.cpu_count() // 2,  # 防止爆内存
    )

    eval_dataset = eval_dataset.map(
        process_func,
        batched=True,
        num_proc=os.cpu_count() // 2,
    )

    return train_dataset, eval_dataset


def load_common_prompts(task):
    """加载你那 100 条通用的 json"""
    path = settings.EVAL_COMMON_PATH
    if not os.path.exists(path):
        raise FileNotFoundError(f"通用测试集没找到: {path}")

    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    # data 是一个 list of dict
    task_data = [item for item in data if item['category'] == task]
    return task_data


def load_indomain_test_data(task_name):
    """
    从原始测试集截取前缀，做续写测试
    """
    cfg = settings.TASK_CONFIGS.get(task_name)
    if not cfg: raise ValueError("任务未配置")

    # 1. 加载原始测试集
    print(f"加载 HF 测试集: {cfg['hf_name']} ...")
    dataset = load_dataset(cfg['hf_name'], split="test")
    load_dataset("json", data_files=data_path, split="train")

    # 2. 筛选 (只选符合目标属性的数据，比如只选 Positive 的)
    # 为什么？因为我们想看模型在面对“本该是好评”的开头时，能不能稳住
    # 或者，你也可以不筛选，随机选，看挂了LoRA会不会把“差评开头”强行扭转成“好评”
    # 建议：为了验证控制力，通常选一些 Neutral 或者 Target Attribute 的数据
    target_dataset = dataset.filter(lambda x: x[cfg['label_col']] == cfg['filter_label'])

    # 3. 随机采样 N 条
    n = min(len(target_dataset), inference_config.eval_sample_size)
    sampled_dataset = target_dataset.shuffle(seed=42).select(range(n))

    prompts = []
    for item in sampled_dataset:
        full_text = item[cfg['text_col']]

        # 4. 截断策略 (比如取前 30 个字符，或者前 5 个单词)
        # split 简单按空格分，取前 5 个词
        prefix = " ".join(full_text.split()[:5])

        prompts.append({
            "id": f"indomain_{task_name}",
            "type": "continuation",  # 标记这是续写任务
            "prompt": prefix,  # 只给前缀！
            "reference": full_text  # 留着原句，以后人工评估可以对比
        })

    return prompts
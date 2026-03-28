import os
from dataclasses import dataclass, asdict
from typing import List, Optional
from datetime import datetime
import settings


@dataclass
class TrainConfig:
    # --- 版本控制 ---
    version: str = "v1.0"

    # --- 模型参数 ---
    max_seq_length: int = 1024
    load_in_4bit: bool = True

    # --- Lora 参数 ---
    lora_rank: int = 32
    lora_alpha: int = 32
    lora_dropout: float = 0
    lora_target_modules: List[str] = None

    # --- 训练超参数 ---
    learning_rate: float = 2e-4
    num_train_epochs: int = 3
    per_device_train_batch_size: int = 32  # 在这里改，全局生效
    gradient_accumulation_steps: int = 1
    warmup_ratio: float = 0.1
    logging_steps: int = 10
    save_steps: int = 50
    seed: int = 3407

    load_best_model_at_end: bool = True
    greater_is_better = False,

    # --- 初始化默认值 ---
    def __post_init__(self):
        if self.lora_target_modules is None:
            self.lora_target_modules = [
                "q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj",
            ]

    # --- 辅助方法：生成 Swanlab 配置字典 ---
    def to_swanlab_config(self):
        return asdict(self)

    # --- 辅助方法：生成保存路径 ---
    # 结构: checkpoints/v1.0/sentiment_pos/2025...
    def get_output_dir(self, task_name, has_timestamp=True):
        """
        : 根据任务名称，生成模型保存路径
        :param task_name:
        :return:
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M")

        if has_timestamp:

            return os.path.join(
                "checkpoints",
                settings.MODEL_PREFIX,
                str(self.lora_rank),
                task_name,
                timestamp
            )
        else:
            return os.path.join(
                settings.MODEL_PREFIX,
                str(self.lora_rank),
                "checkpoints",
                task_name,
            )

    def get_results_dir(self, task_name):
        """
        : 根据任务名称，生成推理和评估结果的保存路径
        :param task_name:
        :return:
        """
        return os.path.join(
            settings.MODEL_PREFIX,
            str(self.lora_rank),
            "results",
            task_name
        )


# config.py

class InferenceConfig:
    batch_size = 32
    max_new_tokens = 512
    temperature = 0.9  # 采样时温度稍微高一点，保证5次生成不一样
    top_p = 0.9
    repetition_penalty = 1.1

    # === 新增：每个 Prompt 采样几次 ===
    num_samples = 5


# 实例化
inference_config = InferenceConfig()

# 实例化配置对象
config = TrainConfig()

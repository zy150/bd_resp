import unsloth
from unsloth import FastLanguageModel
import os
import sys
import argparse
import torch
from cupyx.scipy.signal import max_len_seq
from peft import prepare_model_for_kbit_training, LoraConfig, get_peft_model
# from unsloth import FastLanguageModel
from trl import SFTTrainer, SFTConfig
from transformers import TrainingArguments, BitsAndBytesConfig, AutoModelForCausalLM, AutoTokenizer
from swanlab.integration.transformers import SwanLabCallback

# 引入我们之前的配置模块
import settings
from config import config
from data_handler import load_and_process_dataset


def train(task_name, args=None):
    """
    args: 命令行参数对象，用于覆盖 config 默认值
    """

    # --- 0. 参数覆盖逻辑 (新增) ---
    # 如果命令行传了参数，就覆盖 config 里的值
    # 这样后续所有的逻辑（包括 SwanLab 记录配置、Trainer 参数）都会自动使用新值
    if args:
        if args.batch_size:
            config.per_device_train_batch_size = args.batch_size
        if args.lr:
            config.learning_rate = args.lr
        if args.max_seq_length:
            config.max_seq_length = args.max_seq_length
        if args.lora_rank:
            config.lora_rank = args.lora_rank
        if args.epochs:
            config.num_train_epochs = args.epochs

        # 打印一下确认覆盖情况 (仅主进程)
        if int(os.environ.get("LOCAL_RANK", -1)) in [-1, 0]:
            print(f"\n[Config Override] 参数已根据命令行更新:")
            print(f"  - Batch Size: {config.per_device_train_batch_size}")
            print(f"  - LR: {config.learning_rate}")
            print(f"  - Rank: {config.lora_rank}")
            print(f"  - Epochs: {config.num_train_epochs}")
            print(f"  - Max Seq Len: {config.max_seq_length}\n")

    # --- 1. 环境判断 ---
    # 检查是否由 accelerate 启动 (DDP模式下会有 LOCAL_RANK 环境变量)
    local_rank = int(os.environ.get("LOCAL_RANK", -1))
    is_ddp = local_rank != -1
    print(f"当前任务: {task_name} | 本地 Rank: {local_rank} | DDP 模式: {is_ddp}")
    # 如果是主进程（或者单卡），打印一下信息
    if local_rank in [-1, 0]:
        print(f"当前模式: {'多卡 DDP' if is_ddp else '单卡/主进程'}")
        output_dir = config.get_output_dir(task_name)
        print(f"模型将保存至: {output_dir}")
    else:
        output_dir = config.get_output_dir(task_name)  # 子进程也要知道路径

    # --- 2. 加载模型 ---
    # 关键点：DDP模式下，device_map 必须为 None，否则会报错
    # 单卡模式下，device_map="auto" 可以自动利用显存
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=settings.BASE_MODEL_PATH,
        max_seq_length=config.max_seq_length,
        load_in_4bit=config.load_in_4bit,
        dtype=None,
        # 重点修改在这里：
        device_map=None if is_ddp else "auto",
        local_files_only=True,
    )

    # --- 3. 添加 LoRA ---
    model = FastLanguageModel.get_peft_model(
        model,
        r=config.lora_rank,
        target_modules=config.lora_target_modules,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        bias="none",
        # DDP下建议关闭 unsloth 的梯度检查点优化，或者设为 True (标准)
        # 单卡可以用 "unsloth" 节省更多显存
        use_gradient_checkpointing="unsloth" if not is_ddp else True,
        random_state=config.seed,
    )

    # --- 4. 数据准备 ---
    # 注意：load_and_process_dataset 内部最好只在主进程打印 log，避免多卡刷屏
    train_dataset, eval_dataset = load_and_process_dataset(
        task_name,
        tokenizer,
        seed=config.seed
    )

    # 获取环境信息
    num_gpus = torch.cuda.device_count()
    if num_gpus == 0: num_gpus = 1  # 防止除以0，虽然不太可能

    # 计算每个 Epoch 有多少步
    # 公式：数据量 / (单卡BS * 梯度累积 * 卡数)
    total_batch_size = config.per_device_train_batch_size * config.gradient_accumulation_steps * num_gpus
    steps_per_epoch = len(train_dataset) // total_batch_size

    # 策略 A：按比例（比如每个 Epoch 评测 2 次，保存 2 次）
    # max(1, ...) 是防止数据量太少导致计算出 0
    dynamic_eval_steps = max(1, int(steps_per_epoch * 0.5))
    dynamic_save_steps = dynamic_eval_steps

    # 日志步数：每 10% 或者至少 5 步打印一次
    dynamic_logging_steps = max(5, int(steps_per_epoch * 0.03))

    print(f"--- 动态参数计算 ---")
    print(f"训练集大小: {len(train_dataset)}")
    print(f"Total Batch Size: {total_batch_size}")
    print(f"Steps per Epoch: {steps_per_epoch}")
    print(f"Eval/Save Steps: {dynamic_eval_steps}")
    print(f"Logging Steps: {dynamic_logging_steps}")
    print(f"--------------------")

    # --- 5. SwanLab 回调 ---
    # 只在主进程记录日志
    callbacks = []
    if local_rank in [-1, 0]:
        swanlab_callback = SwanLabCallback(
            project="Multi-Lora-Fusion-Study",
            experiment_name=f"{task_name}-{config.version}",
            description=f"Task: {task_name}, Rank: {config.lora_rank}",
            config=config.to_swanlab_config()  # 这里会自动读取到修改后的 config
        )
        callbacks.append(swanlab_callback)

    # --- 6. 训练参数 ---
    training_args = SFTConfig(
        output_dir=output_dir,
        per_device_train_batch_size=config.per_device_train_batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        learning_rate=config.learning_rate,
        num_train_epochs=config.num_train_epochs,
        warmup_ratio=config.warmup_ratio,
        eval_strategy="steps",
        save_total_limit=2,
        fp16=not torch.cuda.is_bf16_supported(),
        bf16=torch.cuda.is_bf16_supported(),
        optim="adamw_8bit",
        report_to="none",
        seed=config.seed,
        # DDP 必须配置：
        ddp_find_unused_parameters=False,
        deepspeed=settings.DS_CONFIG_PATH if is_ddp else None,

        # 使用动态计算的值
        logging_steps=dynamic_logging_steps,
        save_steps=dynamic_save_steps,
        eval_steps=dynamic_eval_steps,

        # 必须设置这个，eval_steps 才会生效
        save_strategy="steps",
        gradient_checkpointing=True,

        max_length=config.max_seq_length,
        dataset_text_field="text",  # 指定数据字段
        packing=False,  # 是否开启 packing
        load_best_model_at_end=config.load_best_model_at_end,
    )

    # --- 7. Trainer ---
    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        args=training_args,
        callbacks=callbacks,
    )

    # --- 8. 开始训练 ---
    if local_rank in [-1, 0]:
        print(f"开始训练任务: {task_name}...")

    trainer.train()

    # --- 9. 保存模型 ---
    # 只需要主进程保存
    if local_rank in [-1, 0]:
        final_save_path = os.path.join(output_dir, "final")
        model.save_pretrained(final_save_path)
        tokenizer.save_pretrained(final_save_path)
        print(f"训练完成！模型已保存至: {final_save_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # 必填参数
    parser.add_argument("--task", type=str, required=True, help="Task name (topic_tech, topic_sports, etc.)")

    # 可选参数 (如果用户不传，默认值为 None，代码里会继续使用 config 的默认值)
    parser.add_argument("--batch_size", type=int, default=None, help="Per device train batch size")
    parser.add_argument("--lr", type=float, default=None, help="Learning rate")
    parser.add_argument("--max_seq_length", type=int, default=None, help="Max sequence length")
    parser.add_argument("--lora_rank", type=int, default=None, help="LoRA Rank (dimension)")
    parser.add_argument("--epochs", type=int, default=None, help="Number of training epochs")

    args = parser.parse_args()

    # 将解析出来的 args 传给 train 函数
    train(args.task, args)
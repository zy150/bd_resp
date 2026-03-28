#!/bin/bash
export HF_ENDPOINT=https://hf-mirror.com
# 进入项目根目录
cd ..

# 设置 Python 路径
export PYTHONPATH=.

export CUDA_VISIBLE_DEVICES=0
#python train.py --task topic_tech --batch_size 8 --lora_rank 32 --lr 2e-4
python train.py --task topic_tech   --lr 2e-5
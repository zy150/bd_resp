#!/bin/bash
export HF_ENDPOINT=https://hf-mirror.com
# 进入项目根目录
cd ..

# 设置 Python 路径
export PYTHONPATH=.

export CUDA_VISIBLE_DEVICES=0
python train.py --task sentiment_pos
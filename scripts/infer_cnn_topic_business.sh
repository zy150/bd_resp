#!/bin/bash
export HF_ENDPOINT=https://hf-mirror.com
# conda activate qwen3-zyh
# 进入项目根目录
cd ..

# 设置 Python 路径
export PYTHONPATH=.

#export CUDA_VISIBLE_DEVICES=0
python inference.py --task topic_cnn_business  --gpu 0 --samples 3
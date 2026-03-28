#!/bin/bash

# 进入项目根目录
cd ..

# 设置 Python 路径
export PYTHONPATH=.
export CUDA_VISIBLE_DEVICES=3,4,5
# 启动训练
# 你只需要在这里修改 --task 后面的参数
accelerate launch --num_processes 3 --main_process_port 29500 train.py --task sentiment_pos
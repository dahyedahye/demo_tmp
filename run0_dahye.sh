#!/bin/bash
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python

# 디버깅을 위해 Python 경고 표시
export PYTHONWARNINGS="default"

echo "Starting training with Effort model..."
echo "GPU: 1"
echo "Experiment: hybrid_effort_only_experiment_0"

CUDA_VISIBLE_DEVICES=1 python -u train.py \
    --name hybrid_effort_only_experiment_0 \
    --arch CLIP:ViT-L/14 \
    --head_type attention \
    --shuffle \
    --use_f3net \
    --use_effort \
    --fix_backbone \
    --effort_checkpoint "/home/dahye/workspace/demo/power-ranger-demo/effort/Effort-AIGI-Detection/DeepfakeBench/logs/hidf_effort/effort_2025-10-21-01-56-56/test/HiDF/ckpt_best.pth" \
    --batch_size 128 \
    --lr 0.00001 2>&1 | tee training_log.txt

# CUDA_VISIBLE_DEVICES=7 python -u train.py \
#     --name hybrid_effort_only_experiment_0 \
#     --arch CLIP:ViT-L/14 \
#     --head_type attention \
#     --shuffle \
#     --use_f3net \
#     --use_effort \
#     --fix_backbone \
#     --train_effort_residual \
#     --effort_checkpoint "/home/dahye/workspace/demo/power-ranger-demo/effort/Effort-AIGI-Detection/DeepfakeBench/logs/hidf_effort/effort_2025-10-21-01-56-56/test/HiDF/ckpt_best.pth" \
#     --batch_size 128 \
#     --lr 0.00025 2>&1 | tee training_log.txt
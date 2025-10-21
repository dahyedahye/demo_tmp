export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
CUDA_VISIBLE_DEVICES=7 python train.py \
    --name hybrid_experiment_0 \
    --arch CLIP:ViT-L/14 \
    --head_type attention \
    --shuffle \
    --use_f3net \
    --fix_backbone \
    --batch_size 128 \
    --lr 0.00025
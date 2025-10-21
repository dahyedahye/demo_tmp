python train.py \
    --name hybrid_experiment_1 \
    --arch CLIP:ViT-L/14 \
    --head_type attention \
    --shuffle \
    --use_f3net \
    --fix_backbone \
    --batch_size 128 \
    --lr 0.000075

    
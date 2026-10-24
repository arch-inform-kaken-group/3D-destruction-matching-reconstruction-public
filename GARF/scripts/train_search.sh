#!/bin/bash
export HYDRA_FULL_ERROR=1

# Jomon pottery directory (intact meshes)
POTTERY_DIR="../pottery"
GARF_CKPT="output/GARF.ckpt"

echo "=== Training ANNCUR Search Head on Jomon Pottery ==="
python train_search.py \
    experiment=jomon_finetune \
    search_type=anncur \
    data.pottery_dir=$POTTERY_DIR \
    ckpt_path=$GARF_CKPT \
    trainer.devices=[0] \
    trainer.max_epochs=20

echo "=== Training MCTS Tree-Search Head on Jomon Pottery ==="
python train_search.py \
    experiment=jomon_finetune \
    search_type=mcts \
    data.pottery_dir=$POTTERY_DIR \
    ckpt_path=$GARF_CKPT \
    trainer.devices=[0] \
    trainer.max_epochs=20
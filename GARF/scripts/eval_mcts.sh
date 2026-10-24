#!/bin/bash
export HYDRA_FULL_ERROR=1

# Jomon pottery directory
POTTERY_DIR="../pottery"
GARF_CKPT="output/GARF.ckpt"

TREE_CKPT="search_checkpoints/mcts/best.ckpt"
ANNCUR_CKPT="search_checkpoints/anncur/best.ckpt"
TRACE_DIR="traces"

echo "=== Evaluating MCTS Tree Search + ANNCUR on Jomon Pottery ==="
python eval_mcts.py \
    experiment=jomon_finetune \
    data.pottery_dir=$POTTERY_DIR \
    ckpt_path=$GARF_CKPT \
    search_ckpt=$TREE_CKPT \
    anncur_ckpt=$ANNCUR_CKPT \
    beam_width=5 \
    max_depth=5 \
    score_fusion=weighted \
    anncur_weight=0.7 \
    anncur_aggregation=mean \
    anncur_candidate_top_k=8 \
    mc_dropout=true \
    feature_noise_std=0.02 \
    flow_init_noise=0.03 \
    trace_save_dir=$TRACE_DIR \
    trainer.devices=[0] \
    ++data.random_anchor=false
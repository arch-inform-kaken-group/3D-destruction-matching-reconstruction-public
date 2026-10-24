#!/bin/bash
export HYDRA_FULL_ERROR=1

DATA_ROOT="../breaking_bad_vol.hdf5"
GARF_CKPT="output/GARF.ckpt"

TREE_CKPT="search_checkpoints/mcts/best.ckpt"
ANNCUR_CKPT="search_checkpoints/anncur/best.ckpt"

TRACE_DIR="traces"

python eval_mcts.py \
    experiment=mcts \
    data.data_root=$DATA_ROOT \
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
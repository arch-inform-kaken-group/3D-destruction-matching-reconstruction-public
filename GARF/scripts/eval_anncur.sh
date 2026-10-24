#!/bin/bash
export HYDRA_FULL_ERROR=1

# Jomon pottery directory
POTTERY_DIR="../pottery"
GARF_CKPT="output/GARF.ckpt"
SEARCH_CKPT="search_checkpoints/anncur/best.ckpt"
TRACE_DIR="traces"

echo "=== Evaluating ANNCUR Search-then-Assemble on Jomon Pottery ==="
python eval_anncur.py \
    experiment=jomon_finetune \
    data.pottery_dir=$POTTERY_DIR \
    ckpt_path=$GARF_CKPT \
    search_ckpt=$SEARCH_CKPT \
    search_top_k=5 \
    trace_save_dir=$TRACE_DIR \
    trainer.devices=[0] \
    ++data.random_anchor=false
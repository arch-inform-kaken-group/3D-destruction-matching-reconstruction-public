#!/bin/bash
export HYDRA_FULL_ERROR=1

DATA_ROOT="../breaking_bad_vol.hdf5"
GARF_CKPT="output/GARF.ckpt"
SEARCH_CKPT="search_checkpoints/anncur/best.ckpt"
TRACE_DIR="traces"

python eval_anncur.py \
    experiment=anncur \
    data.data_root=$DATA_ROOT \
    ckpt_path=$GARF_CKPT \
    search_ckpt=$SEARCH_CKPT \
    search_top_k=5 \
    trace_save_dir=$TRACE_DIR \
    trainer.devices=[0] \
    ++data.random_anchor=false
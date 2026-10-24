#!/bin/bash
export HYDRA_FULL_ERROR=1

DATA_ROOT="../breaking_bad_vol.hdf5"
GARF_CKPT="output/GARF.ckpt"

# Train ANNCUR
python train_search.py \
    experiment=pretraining_frac_seg \
    search_type=anncur \
    data.data_root=$DATA_ROOT \
    ckpt_path=$GARF_CKPT \
    trainer.devices=[0]

# Train MCTS
python train_search.py \
    experiment=pretraining_frac_seg \
    search_type=mcts \
    data.data_root=$DATA_ROOT \
    ckpt_path=$GARF_CKPT \
    trainer.devices=[0]
# ------------------------- config ---------------------------
POTTERY_DIR="${POTTERY_DIR:-../pottery}"     # intact source meshes
GARF_CKPT="${GARF_CKPT:-output/GARF.ckpt}"
DEVICES="${DEVICES:-[0]}"
BATCH_SIZE="${BATCH_SIZE:-4}"
NUM_WORKERS="${NUM_WORKERS:-4}"
MAX_EPOCHS="${MAX_EPOCHS:-500}"
HELD_OUT="${HELD_OUT:-10}"
SAMPLE_STRATEGY="${SAMPLE_STRATEGY:-poisson}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-}"

# ------------------------- sanity ---------------------------
[[ -f "${GARF_CKPT}" ]] || { echo "[ERROR] GARF checkpoint not found: ${GARF_CKPT}" >&2; exit 1; }
[[ -d "${POTTERY_DIR}" ]] || { echo "[ERROR] Pottery dir not found: ${POTTERY_DIR}" >&2; exit 1; }

echo "[INFO] Pottery dir : ${POTTERY_DIR}"
echo "[INFO] GARF ckpt   : ${GARF_CKPT}"
echo "[INFO] Devices     : ${DEVICES}"

export MALLOC_ARENA_MAX=2     # stop glibc arena hoarding in workers
export OMP_NUM_THREADS=2      # limit per-worker OpenMP thread buffers
NUM_WORKERS="${NUM_WORKERS:-2}"

# ------------------------- launch ---------------------------
HYDRA_FULL_ERROR=1 python train.py \
    experiment=jomon_finetune \
    project_name="GARF-Jomon" \
    loggers.csv.save_dir=logs \
    data.pottery_dir="${POTTERY_DIR}" \
    data.batch_size="${BATCH_SIZE}" \
    data.num_workers="${NUM_WORKERS}" \
    data.held_out="${HELD_OUT}" \
    model.feature_extractor_ckpt=null \
    ckpt_path="${GARF_CKPT}" \
    finetuning=true \
    trainer.devices="${DEVICES}" \
    trainer.num_nodes=1 \
    trainer.max_epochs="${MAX_EPOCHS}" \
    data.mesh_sample_strategy="${SAMPLE_STRATEGY}" \
    ${EXPERIMENT_NAME:+experiment_name=$EXPERIMENT_NAME} \
    tags='["jomon","finetune","lora"]'
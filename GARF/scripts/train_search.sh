#!/usr/bin/env bash
# ============================================================
# Train the THREE search models on Jomon.
#   ce        one-shot cross-encoder (+ dual encoder for adaCUR init)
#   mcts_fp   MCTS + first pose + learned STOP
#   mcts_fmp  MCTS + first pose + flow-matching plateau + learned STOP
#
# Usage:
#   bash scripts/train_search.sh
#   MAX_EPOCHS=100 bash scripts/train_search.sh
#   SEARCH_TYPES=mcts_fmp FM_PAIRS=2 bash scripts/train_search.sh
# ============================================================
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/search_common.sh
detect_python

POTTERY_DIR="${POTTERY_DIR:-../pottery}"
GARF_CKPT="${GARF_CKPT:-output/GARF.ckpt}"
LORA_CKPT="${LORA_CKPT:-}"
DEVICES="${DEVICES:-[0]}"
BATCH_SIZE="${BATCH_SIZE:-4}"
NUM_WORKERS="${NUM_WORKERS:-2}"
MAX_EPOCHS="${MAX_EPOCHS:-50}"
HELD_OUT="${HELD_OUT:-10}"
SAMPLE_STRATEGY="${SAMPLE_STRATEGY:-poisson}"
SEED="${SEED:-1116}"
SEARCH_TYPES="${SEARCH_TYPES:-mcts_fmp}" # ce mcts_fp mcts_fmp
SEARCH_CKPT_DIR="${SEARCH_CKPT_DIR:-output/search_checkpoints}"
VALIDATION_TRACE_DIR="${VALIDATION_TRACE_DIR:-output/validation_traces}"

# Realistic pottery fragmentation. min_fragments is a hard floor: a mesh that
# cannot reach it after 5 attempts raises with its name.
NUM_FRAGMENTS="${NUM_FRAGMENTS:-12}"
MIN_FRAGMENTS="${MIN_FRAGMENTS:-8}"
NUM_POINTS="${NUM_POINTS:-8000}"

QUERY_PER_OBJECT="${QUERY_PER_OBJECT:-4}"
STOP_WEIGHT="${STOP_WEIGHT:-1.0}"
COMPLETE_PROB="${COMPLETE_PROB:-0.25}"
NEAR_COMPLETE_PROB="${NEAR_COMPLETE_PROB:-0.25}"
EARLY_STOP="${EARLY_STOP:-0}"
CHECK_VAL_EVERY="${CHECK_VAL_EVERY:-1}"
FM_PAIRS="${FM_PAIRS:-2}"
FM_TRAIN_STEPS="${FM_TRAIN_STEPS:-10}"

[[ -f "${GARF_CKPT}" ]] || { echo "[ERROR] GARF ckpt missing: ${GARF_CKPT}" >&2; exit 1; }
[[ -d "${POTTERY_DIR}" ]] || { echo "[ERROR] pottery dir missing: ${POTTERY_DIR}" >&2; exit 1; }
[[ -f "train_search.py" ]] || { echo "[ERROR] train_search.py missing" >&2; exit 1; }
[[ -n "${LORA_CKPT}" ]] || LORA_CKPT="$(discover_lora)"

echo "[INFO] Python      : ${PYTHON} ($(${PYTHON} --version 2>&1))"
echo "[INFO] Pottery     : ${POTTERY_DIR}"
echo "[INFO] Base GARF   : ${GARF_CKPT}"
echo "[INFO] LoRA        : ${LORA_CKPT:-<none>}"
echo "[INFO] Fragments   : ${NUM_FRAGMENTS} (floor ${MIN_FRAGMENTS}), ${NUM_POINTS} pts"
echo "[INFO] Epochs      : ${MAX_EPOCHS}"
echo "[INFO] Types       : ${SEARCH_TYPES}"
echo "[INFO] Checkpoints : ${SEARCH_CKPT_DIR}/"

for TYPE in ${SEARCH_TYPES}; do
    case "${TYPE}" in
        ce|mcts_fp|mcts_fmp) ;;
        *) echo "[ERROR] unknown search_type: ${TYPE}" >&2; exit 1 ;;
    esac
    echo ""
    echo "========================================================"
    echo " Training search model: ${TYPE}"
    echo "========================================================"

    ARGS=(
        "experiment=search_train_${TYPE}"
        data.pottery_dir="${POTTERY_DIR}"
        data.batch_size="${BATCH_SIZE}"
        data.num_workers="${NUM_WORKERS}"
        data.held_out="${HELD_OUT}"
        data.mesh_sample_strategy="${SAMPLE_STRATEGY}"
        data.num_fragments="${NUM_FRAGMENTS}"
        data.min_fragments="${MIN_FRAGMENTS}"
        data.min_parts="${MIN_FRAGMENTS}"
        data.num_points_to_sample="${NUM_POINTS}"
        ckpt_path="${GARF_CKPT}"
        trainer.devices="${DEVICES}"
        trainer.num_nodes=1
        trainer.max_epochs="${MAX_EPOCHS}"
        ++trainer.accumulate_grad_batches=1
        hydra.run.dir=.
        ++lora_ckpt="${LORA_CKPT:-null}"
        ++search_ckpt_dir="${SEARCH_CKPT_DIR}"
        ++search_lr="${SEARCH_LR:-1e-4}"
        ++query_per_object="${QUERY_PER_OBJECT}"
        ++stop_weight="${STOP_WEIGHT}"
        ++complete_prob="${COMPLETE_PROB}"
        ++near_complete_prob="${NEAR_COMPLETE_PROB}"
        ++max_expansions="${MAX_EXPANSIONS:-4}"
        ++bank_max_objects="${BANK_MAX_OBJECTS:-48}"
        ++corrupt_prob="${CORRUPT_PROB:-0.2}"
        ++check_val_every_n_epoch="${CHECK_VAL_EVERY}"
        ++early_stop_patience="${EARLY_STOP}"
        ++seed="${SEED}"
        ++validation_trace_dir="${VALIDATION_TRACE_DIR}"
        ++validation_trace_samples="${VALIDATION_TRACE_SAMPLES:-2}"
    )
    if [[ "${TYPE}" == "mcts_fmp" ]]; then
        ARGS+=(
            "++fm_pairs_per_step=${FM_PAIRS}"
            "++fm_train_steps=${FM_TRAIN_STEPS}"
            "++fm_weight=${FM_WEIGHT:-1.0}"
            "++consistency_weight=${CONSISTENCY_WEIGHT:-0.3}"
        )
    fi

    "${PYTHON}" train_search.py "${ARGS[@]}"
    echo "[DONE] ${TYPE} -> ${SEARCH_CKPT_DIR}/${TYPE}/"
done

echo ""
echo "========================================================"
echo " All requested search models trained."
for TYPE in ${SEARCH_TYPES}; do echo "   ${SEARCH_CKPT_DIR}/${TYPE}/"; done
echo "[INFO] Val traces : ${VALIDATION_TRACE_DIR}"
echo "========================================================"
#!/usr/bin/env bash
# ============================================================
# Model 1: annCUR / adaCUR retrieval -> flow matching.
#   METHOD=adacur | anncur | brute | de
# Usage:
#   bash scripts/eval_retrieval.sh
#   METHOD=anncur CE_BUDGET=8 MIXED_POOL=true bash scripts/eval_retrieval.sh
# ============================================================
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/search_common.sh
detect_python

POTTERY_DIR="${POTTERY_DIR:-../pottery}"
GARF_CKPT="${GARF_CKPT:-output/GARF.ckpt}"
LORA_CKPT="${LORA_CKPT:-}"
SEARCH_CKPT="${SEARCH_CKPT:-}"
DEVICES="${DEVICES:-[0]}"
HELD_OUT="${HELD_OUT:-10}"
SAMPLE_STRATEGY="${SAMPLE_STRATEGY:-poisson}"
NUM_FRAGMENTS="${NUM_FRAGMENTS:-12}"
MIN_FRAGMENTS="${MIN_FRAGMENTS:-8}"
NUM_POINTS="${NUM_POINTS:-8000}"
METHOD="${METHOD:-adacur}"
TOP_K="${TOP_K:--1}"
CE_BUDGET="${CE_BUDGET:-24}"
CUR_ROUNDS="${CUR_ROUNDS:-5}"
CUR_SAMPLER="${CUR_SAMPLER:-topk}"
CUR_INIT="${CUR_INIT:-de}"
ANCHOR_QUERIES="${ANCHOR_QUERIES:-48}"
MIXED_POOL="${MIXED_POOL:-false}"
COMPUTE_RECALL="${COMPUTE_RECALL:-true}"
TRACE_DIR="${TRACE_DIR:-traces}"
SEED="${SEED:-1116}"
SEARCH_CKPT_DIR="${SEARCH_CKPT_DIR:-output/search_checkpoints}"

[[ -n "${SEARCH_CKPT}" ]] || SEARCH_CKPT="$(newest_ckpt "${SEARCH_CKPT_DIR}/ce" || true)"
[[ -n "${LORA_CKPT}" ]] || LORA_CKPT="$(discover_lora)"
[[ -f "${GARF_CKPT}" ]] || { echo "[ERROR] GARF ckpt missing" >&2; exit 1; }
[[ -d "${POTTERY_DIR}" ]] || { echo "[ERROR] pottery dir missing" >&2; exit 1; }
[[ -n "${SEARCH_CKPT}" && -f "${SEARCH_CKPT}" ]] || {
    echo "[ERROR] ce ckpt missing. Run: SEARCH_TYPES=ce bash scripts/train_search.sh" >&2
    exit 1; }

echo "[INFO] Method : ${METHOD}  budget=${CE_BUDGET} rounds=${CUR_ROUNDS} init=${CUR_INIT}"
echo "[INFO] Top-K  : ${TOP_K} (-1 = all fragments)"
echo "[INFO] CE ckpt: ${SEARCH_CKPT}"
echo "[INFO] Mixed  : ${MIXED_POOL}"

"${PYTHON}" eval_retrieval.py \
    experiment=search_retrieval \
    data.pottery_dir="${POTTERY_DIR}" \
    data.num_workers=0 \
    data.held_out="${HELD_OUT}" \
    data.mesh_sample_strategy="${SAMPLE_STRATEGY}" \
    data.num_fragments="${NUM_FRAGMENTS}" \
    data.min_fragments="${MIN_FRAGMENTS}" \
    data.min_parts="${MIN_FRAGMENTS}" \
    data.num_points_to_sample="${NUM_POINTS}" \
    ckpt_path="${GARF_CKPT}" \
    trainer.devices="${DEVICES}" \
    trainer.num_nodes=1 \
    hydra.run.dir=. \
    ++lora_ckpt="${LORA_CKPT:-null}" \
    ++search_ckpt="${SEARCH_CKPT}" \
    ++search_method="${METHOD}" \
    ++search_top_k="${TOP_K}" \
    ++ce_budget="${CE_BUDGET}" \
    ++cur_rounds="${CUR_ROUNDS}" \
    ++cur_sampler="${CUR_SAMPLER}" \
    ++cur_init="${CUR_INIT}" \
    ++anchor_queries="${ANCHOR_QUERIES}" \
    ++mixed_pool="${MIXED_POOL}" \
    ++compute_recall="${COMPUTE_RECALL}" \
    ++seed="${SEED}" \
    ++trace_save_dir="${TRACE_DIR}"

echo "[DONE] ${TRACE_DIR}/retrieval_${METHOD}/retrieval_traces.json"
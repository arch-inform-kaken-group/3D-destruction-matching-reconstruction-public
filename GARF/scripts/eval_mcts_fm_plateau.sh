#!/usr/bin/env bash
# ============================================================
# Model 3: MCTS + first pose + FLOW-MATCHING PLATEAU (search_type=mcts_fmp).
# Each expansion iterates GARF flow matching, stopping when the
# pose-conditioned critic plateaus. Learned STOP terminates the tree.
#
# Usage: bash scripts/eval_mcts_fm_plateau.sh
#        SIMS=16 FM_ITERS=2 bash scripts/eval_mcts_fm_plateau.sh   # cheap smoke
# ============================================================
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/search_common.sh
detect_python

POTTERY_DIR="${POTTERY_DIR:-../pottery}"
GARF_CKPT="${GARF_CKPT:-output/GARF.ckpt}"
LORA_CKPT="${LORA_CKPT:-}"
SEARCH_CKPT="${SEARCH_CKPT:-}"
CE_CKPT="${CE_CKPT:-}"
DEVICES="${DEVICES:-[0]}"
HELD_OUT="${HELD_OUT:-10}"
SAMPLE_STRATEGY="${SAMPLE_STRATEGY:-poisson}"
NUM_FRAGMENTS="${NUM_FRAGMENTS:-12}"
MIN_FRAGMENTS="${MIN_FRAGMENTS:-8}"
NUM_POINTS="${NUM_POINTS:-8000}"
SIMS="${SIMS:-32}"
C_PUCT="${C_PUCT:-1.5}"
MAX_DEPTH="${MAX_DEPTH:--1}"
EXPANSION_WIDTH="${EXPANSION_WIDTH:-4}"
NUM_CANDIDATES="${NUM_CANDIDATES:--1}"
CE_BUDGET="${CE_BUDGET:-8}"
CUR_ROUNDS="${CUR_ROUNDS:-4}"
CUR_SAMPLER="${CUR_SAMPLER:-topk}"
CUR_INIT="${CUR_INIT:-de}"
ANCHOR_QUERIES="${ANCHOR_QUERIES:-48}"
FM_ITERS="${FM_ITERS:-4}"
FM_STEPS="${FM_STEPS:-20}"
FM_PATIENCE="${FM_PATIENCE:-2}"
FM_MIN_DELTA="${FM_MIN_DELTA:-0.005}"
FM_NOISE="${FM_NOISE:-0.0}"
ROLLOUT_DEPTH="${ROLLOUT_DEPTH:-0}"
MIXED_POOL="${MIXED_POOL:-false}"
FLOW_INIT_NOISE="${FLOW_INIT_NOISE:-0.03}"
TRACE_DIR="${TRACE_DIR:-traces}"
SEED="${SEED:-1116}"
SEARCH_CKPT_DIR="${SEARCH_CKPT_DIR:-output/search_checkpoints}"

[[ -n "${SEARCH_CKPT}" ]] || SEARCH_CKPT="$(newest_ckpt "${SEARCH_CKPT_DIR}/mcts_fmp" || true)"
[[ -n "${CE_CKPT}" ]] || CE_CKPT="$(newest_ckpt "${SEARCH_CKPT_DIR}/ce" || true)"
[[ -n "${LORA_CKPT}" ]] || LORA_CKPT="$(discover_lora)"
[[ -f "${GARF_CKPT}" ]] || { echo "[ERROR] GARF ckpt missing" >&2; exit 1; }
[[ -d "${POTTERY_DIR}" ]] || { echo "[ERROR] pottery dir missing" >&2; exit 1; }
[[ -n "${SEARCH_CKPT}" && -f "${SEARCH_CKPT}" ]] || {
    echo "[ERROR] mcts_fmp ckpt missing. Run: SEARCH_TYPES=mcts_fmp bash scripts/train_search.sh" >&2
    exit 1; }
[[ -n "${CE_CKPT}" && -f "${CE_CKPT}" ]] || {
    echo "[ERROR] ce ckpt required for adaCUR. Run: SEARCH_TYPES=ce bash scripts/train_search.sh" >&2
    exit 1; }

echo "[INFO] Mode   : fm_plateau  sims=${SIMS} width=${EXPANSION_WIDTH}"
echo "[INFO] FM     : iters=${FM_ITERS} steps=${FM_STEPS} patience=${FM_PATIENCE}"
echo "[INFO] Ckpt   : ${SEARCH_CKPT}"
echo "[INFO] CE     : ${CE_CKPT}"

"${PYTHON}" eval_mcts.py \
    experiment=search_mcts_fmp \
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
    ++ce_ckpt="${CE_CKPT}" \
    ++search_mode=fm_plateau \
    ++num_simulations="${SIMS}" \
    ++c_puct="${C_PUCT}" \
    ++max_depth="${MAX_DEPTH}" \
    ++expansion_width="${EXPANSION_WIDTH}" \
    ++num_candidates="${NUM_CANDIDATES}" \
    ++ce_budget="${CE_BUDGET}" \
    ++cur_rounds="${CUR_ROUNDS}" \
    ++cur_sampler="${CUR_SAMPLER}" \
    ++cur_init="${CUR_INIT}" \
    ++anchor_queries="${ANCHOR_QUERIES}" \
    ++fm_iters="${FM_ITERS}" \
    ++fm_steps="${FM_STEPS}" \
    ++fm_patience="${FM_PATIENCE}" \
    ++fm_min_delta="${FM_MIN_DELTA}" \
    ++fm_noise="${FM_NOISE}" \
    ++rollout_depth="${ROLLOUT_DEPTH}" \
    ++mixed_pool="${MIXED_POOL}" \
    ++flow_init_noise="${FLOW_INIT_NOISE}" \
    ++seed="${SEED}" \
    ++trace_save_dir="${TRACE_DIR}"

echo "[DONE] ${TRACE_DIR}/mcts_fm_plateau/mcts_traces.json"
#!/usr/bin/env bash
# ============================================================
# Run every search arm on the held-out pots and compare.
# Dataset config + seed exported once so all arms see identical fractures.
#
# Usage:
#   bash scripts/test_search.sh
#   ARMS="retrieval_adacur mcts_first_pose" bash scripts/test_search.sh
#   MIXED_POOL=true bash scripts/test_search.sh
# ============================================================
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/search_common.sh
detect_python

export POTTERY_DIR="${POTTERY_DIR:-../pottery}"
export GARF_CKPT="${GARF_CKPT:-output/GARF.ckpt}"
export LORA_CKPT="${LORA_CKPT:-}"
export DEVICES="${DEVICES:-[0]}"
export HELD_OUT="${HELD_OUT:-10}"
export SAMPLE_STRATEGY="${SAMPLE_STRATEGY:-poisson}"
export NUM_FRAGMENTS="${NUM_FRAGMENTS:-12}"
export MIN_FRAGMENTS="${MIN_FRAGMENTS:-8}"
export NUM_POINTS="${NUM_POINTS:-8000}"
export TRACE_DIR="${TRACE_DIR:-traces}"
export SEED="${SEED:-1116}"
export SEARCH_CKPT_DIR="${SEARCH_CKPT_DIR:-output/search_checkpoints}"
export MIXED_POOL="${MIXED_POOL:-false}"
export PYTHON
[[ -n "${LORA_CKPT}" ]] || { LORA_CKPT="$(discover_lora)"; export LORA_CKPT; }

ARMS="${ARMS:-retrieval_adacur retrieval_anncur retrieval_brute retrieval_de mcts_first_pose mcts_fm_plateau}"
LOG_DIR="${LOG_DIR:-logs/search_test}"
mkdir -p "${LOG_DIR}"

[[ -f "${GARF_CKPT}" ]] || { echo "[ERROR] GARF ckpt missing" >&2; exit 1; }
[[ -d "${POTTERY_DIR}" ]] || { echo "[ERROR] pottery dir missing" >&2; exit 1; }
[[ -f "compare_search_results.py" ]] || { echo "[ERROR] compare_search_results.py missing" >&2; exit 1; }

echo "========================================================"
echo " Search ablation -- held-out Jomon pots"
echo " fragments=${NUM_FRAGMENTS} (floor ${MIN_FRAGMENTS}) seed=${SEED} mixed=${MIXED_POOL}"
echo " arms: ${ARMS}"
echo "========================================================"

declare -a DONE=() FAILED=()
declare -A ELAPSED=()
for ARM in ${ARMS}; do
    case "${ARM}" in
        retrieval_*)     SCRIPT="scripts/eval_retrieval.sh"; export METHOD="${ARM#retrieval_}" ;;
        mcts_first_pose) SCRIPT="scripts/eval_mcts_first_pose.sh" ;;
        mcts_fm_plateau) SCRIPT="scripts/eval_mcts_fm_plateau.sh" ;;
        *) echo "[ERROR] unknown arm ${ARM}" >&2; exit 1 ;;
    esac
    echo ""
    echo "=== [${ARM}] ${SCRIPT} ==="
    START=${SECONDS}
    if bash "${SCRIPT}" 2>&1 | tee "${LOG_DIR}/${ARM}.log"; then
        DONE+=("${ARM}"); echo "[OK] ${ARM} ($((SECONDS-START))s)"
    else
        FAILED+=("${ARM}"); echo "[FAIL] ${ARM} -- see ${LOG_DIR}/${ARM}.log"
    fi
    ELAPSED["${ARM}"]=$((SECONDS-START))
done

if [[ ${#DONE[@]} -eq 0 ]]; then echo "[ERROR] every arm failed" >&2; exit 1; fi
"${PYTHON}" compare_search_results.py --trace_dir "${TRACE_DIR}" \
    --arms "${DONE[@]}" --output_dir "${LOG_DIR}"

{
    echo "arm,seconds,status"
    for ARM in ${ARMS}; do
        S="ok"
        for F in "${FAILED[@]:-}"; do [[ "${F}" == "${ARM}" ]] && S="failed"; done
        echo "${ARM},${ELAPSED[${ARM}]:-0},${S}"
    done
} > "${LOG_DIR}/runtime.csv"

if [[ ${#FAILED[@]} -gt 0 ]]; then echo "[WARN] failed: ${FAILED[*]}"; exit 1; fi
echo "[DONE] ${LOG_DIR}/"
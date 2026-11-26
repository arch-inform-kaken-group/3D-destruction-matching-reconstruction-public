#!/usr/bin/env bash
# Visualise all search traces. Usage: SAMPLE_IDX=3 FPS=6 bash scripts/viz_traces.sh
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/search_common.sh
detect_python

POTTERY_DIR="${POTTERY_DIR:-../pottery}"
TRACE_DIR="${TRACE_DIR:-traces}"
OUTPUT_BASE="${OUTPUT_BASE:-viz_output}"
SAMPLE_IDX="${SAMPLE_IDX:-0}"
FPS="${FPS:-4}"
[[ -f "viz_search_traces.py" ]] || { echo "[ERROR] viz_search_traces.py missing" >&2; exit 1; }

render() {
    local trace="$1" label="$2"
    if [[ ! -f "${trace}" ]]; then echo "[SKIP] ${label}"; return 0; fi
    local out="${OUTPUT_BASE}/${label}"
    mkdir -p "${out}"
    echo "[VIZ ] ${label} -> ${out}"
    "${PYTHON}" viz_search_traces.py --trace_path "${trace}" --output_dir "${out}" \
        --sample_idx "${SAMPLE_IDX}" --fps "${FPS}" --pottery_dir "${POTTERY_DIR}"
}

render "${TRACE_DIR}/retrieval_adacur/retrieval_traces.json" "retrieval_adacur"
render "${TRACE_DIR}/retrieval_anncur/retrieval_traces.json" "retrieval_anncur"
render "${TRACE_DIR}/retrieval_brute/retrieval_traces.json"  "retrieval_brute"
render "${TRACE_DIR}/retrieval_de/retrieval_traces.json"     "retrieval_de"
render "${TRACE_DIR}/mcts_first_pose/mcts_traces.json"       "mcts_first_pose"
render "${TRACE_DIR}/mcts_fm_plateau/mcts_traces.json"       "mcts_fm_plateau"
echo "[DONE] ${OUTPUT_BASE}/"
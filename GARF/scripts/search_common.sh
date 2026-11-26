#!/usr/bin/env bash
# Shared helpers. Source AFTER `cd` to GARF root.

detect_python() {
    if [[ -n "${PYTHON:-}" ]]; then return; fi
    if [[ -n "${VIRTUAL_ENV:-}" && -x "${VIRTUAL_ENV}/bin/python" ]]; then
        PYTHON="${VIRTUAL_ENV}/bin/python"
    elif [[ -n "${VIRTUAL_ENV:-}" && -x "${VIRTUAL_ENV}/bin/python3" ]]; then
        PYTHON="${VIRTUAL_ENV}/bin/python3"
    elif [[ -x ".venv/bin/python" ]]; then PYTHON=".venv/bin/python"
    elif [[ -x ".venv/bin/python3" ]]; then PYTHON=".venv/bin/python3"
    elif command -v python >/dev/null 2>&1; then PYTHON="python"
    elif command -v python3 >/dev/null 2>&1; then PYTHON="python3"
    else
        echo "[ERROR] no Python interpreter. source .venv/bin/activate" >&2; exit 1
    fi
}

# Prefer last.ckpt, else newest best-epoch_*.ckpt in a directory.
newest_ckpt() {
    local d="$1"
    [[ -f "${d}/last.ckpt" ]] && { echo "${d}/last.ckpt"; return; }
    find "${d}" -name "best-epoch_*.ckpt" -printf '%T@ %p\n' 2>/dev/null \
        | sort -rn | head -n 1 | cut -d' ' -f2-
}

# LoRA discovery must never return a search head.
discover_lora() {
    find output logs -name "last.ckpt" -not -path "*/search_checkpoints/*" \
        -printf '%T@ %p\n' 2>/dev/null | sort -rn | head -n 1 | cut -d' ' -f2- || true
}

export MALLOC_ARENA_MAX=2
export OMP_NUM_THREADS=2
export HYDRA_FULL_ERROR=1
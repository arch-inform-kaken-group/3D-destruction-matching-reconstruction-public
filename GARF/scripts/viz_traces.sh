#!/bin/bash
# Visualize search traces for Jomon pottery experiments

POTTERY_DIR="../pottery"
OUTPUT_BASE="viz_output"
SAMPLE_IDX=0

# --- MCTS Visualization ---
MCTS_TRACE="traces/mcts/mcts_traces.json"
if [ -f "$MCTS_TRACE" ]; then
    MCTS_OUTPUT="$OUTPUT_BASE/mcts"
    mkdir -p $MCTS_OUTPUT

    python viz_search_traces.py \
        --trace_path $MCTS_TRACE \
        --data_root $POTTERY_DIR \
        --output_dir $MCTS_OUTPUT \
        --sample_idx $SAMPLE_IDX \
        --fps 4

    echo "MCTS visualization saved to $MCTS_OUTPUT"
else
    echo "MCTS trace not found at $MCTS_TRACE. Run eval_mcts.sh first."
fi

# --- ANNCUR Visualization ---
ANNCUR_TRACE="traces/anncur/anncur_traces.json"
if [ -f "$ANNCUR_TRACE" ]; then
    ANNCUR_OUTPUT="$OUTPUT_BASE/anncur"
    mkdir -p $ANNCUR_OUTPUT

    python viz_search_traces.py \
        --trace_path $ANNCUR_TRACE \
        --data_root $POTTERY_DIR \
        --output_dir $ANNCUR_OUTPUT \
        --sample_idx $SAMPLE_IDX \
        --fps 4

    echo "ANNCUR visualization saved to $ANNCUR_OUTPUT"
else
    echo "ANNCUR trace not found at $ANNCUR_TRACE. Run eval_anncur.sh first."
fi
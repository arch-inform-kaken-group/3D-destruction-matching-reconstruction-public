#!/bin/bash
# Visualize search traces for a specific sample

TRACE_PATH="traces/mcts/mcts_traces.json"
DATA_ROOT="../breaking_bad_vol.hdf5"
OUTPUT_DIR="viz_output/mcts"
SAMPLE_IDX=0

# Create output directory
mkdir -p $OUTPUT_DIR

# Run visualization
python viz_search_traces.py \
    --trace_path $TRACE_PATH \
    --data_root $DATA_ROOT \
    --output_dir $OUTPUT_DIR \
    --sample_idx $SAMPLE_IDX \
    --fps 4

echo "Visualization complete. Check $OUTPUT_DIR"

# Also visualize ANNCUR if available
ANNCUR_TRACE="traces/anncur/anncur_traces.json"
if [ -f "$ANNCUR_TRACE" ]; then
    ANNCUR_OUTPUT="viz_output/anncur"
    mkdir -p $ANNCUR_OUTPUT
    python viz_search_traces.py \
        --trace_path $ANNCUR_TRACE \
        --data_root $DATA_ROOT \
        --output_dir $ANNCUR_OUTPUT \
        --sample_idx $SAMPLE_IDX \
        --fps 4
    echo "ANNCUR visualization complete. Check $ANNCUR_OUTPUT"
fi
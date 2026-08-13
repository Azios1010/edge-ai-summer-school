#!/bin/bash

echo "Starting EdgeDepth Demo on QCS8550"

# Set backend
BACKEND="cpu"
if [ "$1" == "--npu" ]; then
    BACKEND="npu"
fi

# Run the gradio app
export PYTHONPATH=$(pwd)
python -m src.ui.demo_app --backend $BACKEND

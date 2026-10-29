#!/bin/bash

PROJECT_ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
export PYTHONPATH="$PROJECT_ROOT:$PYTHONPATH"

cd "$PROJECT_ROOT"

mkdir -p nohup_logs

WORK_DIR="$PROJECT_ROOT/work_dirs"

EXP_NAME_BASE="HateMM_Multi_Modal_FullySupervised_UpperBound_FoldX"

EXP_NAME_STEP="Debug_dummy"

FULL_EXP_DIR="${EXP_NAME_BASE}/${EXP_NAME_STEP}_$(date +"%Y%m%d")"


nohup python src/train.py --config configs/base/training.yaml\
 --model_type CBranch \
 --modality multi_modal \
 --fold 1 \
 --loss_fn frame_level_fully_supervised \
 --lr 1e-4 \
 --epochs 300 \
 --hidden_dims 256 \
 --experiment_name ${FULL_EXP_DIR} \
 --device_id 0 \
 > nohup_logs/train_$(date +"%Y%m%d_%H%M%S").log 2>&1 &

echo "Training started with PID $!"
echo "Use 'tail -f nohup_logs/train_*.log' to monitor the training progress"

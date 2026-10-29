#!/bin/bash

PROJECT_ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
export PYTHONPATH="$PROJECT_ROOT:$PYTHONPATH"

cd "$PROJECT_ROOT"

mkdir -p nohup_logs

WORK_DIR="$PROJECT_ROOT/work_dirs"

EXP_NAME_BASE="HateMM_Single_Modal_EnhancedCBranch"

EXP_NAME_STEP="Video-CosineLR"


FULL_EXP_DIR="${EXP_NAME_BASE}/${EXP_NAME_STEP}"


nohup python src/train.py --config configs/base/training.yaml\
 --model_type EnhancedCBranch \
 --modality video \
 --lr 1e-4 \
 --epochs 300 \
 --hidden_dims 256 \
 --experiment_name ${FULL_EXP_DIR} \
 > nohup_logs/train_$(date +"%Y%m%d_%H%M%S").log 2>&1 &

echo "Training started with PID $!"
echo "Use 'tail -f nohup_logs/train_*.log' to monitor the training progress"

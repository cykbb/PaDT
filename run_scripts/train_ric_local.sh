#!/bin/bash
# Training script using locally downloaded datasets
# Quick start example for RIC task with 3B model

PROJECT_ROOT="$( cd "$( dirname "${BASH_SOURCE[0]}" )/.." && pwd )"
export REPO_HOME="${PROJECT_ROOT}"
echo "REPO_HOME: $REPO_HOME"

# Use locally downloaded data
data_paths="${REPO_HOME}/dataset_hf/ReferringImageCaptioning/ric_instances_train2017.json"
# Note: You still need COCO images. Download from https://cocodataset.org/#download
# For now, using HF path as fallback - replace with your local COCO images path
image_folders="${REPO_HOME}/dataset/coco/train2017"  # TODO: Download COCO2017 images

model_path="Qwen/Qwen2.5-VL-3B-Instruct"
echo "data_paths: $data_paths"
echo "image_folders: $image_folders"

export EXP_NAME="PaDT-RIC-3B-Local"
cd ${REPO_HOME}/src/PaDT

# Create output directories
mkdir -p ${REPO_HOME}/runs/${EXP_NAME}/log
mkdir -p ${REPO_HOME}/checkpoints/ours/sft/${EXP_NAME}
export LOG_PATH="${REPO_HOME}/runs/${EXP_NAME}/log/training.$(date +%Y-%m-%d-%H-%M-%S).log"

# Training parameters optimized for smaller GPU setups
# Adjust CUDA_VISIBLE_DEVICES and nproc_per_node based on your available GPUs
CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node="4" \
    --nnodes="1" \
    --node_rank="0" \
    --master_addr="127.0.0.1" \
    --master_port="12349" \
  sft_train.py \
    --output_dir ${REPO_HOME}/checkpoints/ours/sft/${EXP_NAME} \
    --resume_from_checkpoint true \
    --model_name_or_path $model_path \
    --data_file_paths $data_paths \
    --image_folders $image_folders \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 16 \
    --gradient_checkpointing true \
    --logging_steps 10 \
    --num_train_epochs 1 \
    --bf16 \
    --attn_implementation flash_attention_2 \
    --run_name ${EXP_NAME} \
    --data_seed 42 \
    --save_steps 500 \
    --learning_rate 2e-5 \
    --report_to none \
    --deepspeed ${REPO_HOME}/src/PaDT/local_scripts/zero3.json 2>&1 | tee ${LOG_PATH}

echo "Training completed for ${EXP_NAME}"
echo "Checkpoints saved to: ${REPO_HOME}/checkpoints/ours/sft/${EXP_NAME}"

#!/bin/bash
# Copyright 2025 Bytedance Ltd. and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0

# H100 Resume Training Script (8 GPUs)
# Scenario 2: Resume training from our finetuned checkpoint

# Environment setup
export PATH=/home/leonlc/miniconda3/envs/bagel/bin:$PATH
export PYTHONPATH=/home/leonlc/Bagel:$PYTHONPATH
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

# Variables
num_nodes=1
node_rank=0
nproc_per_node=8  # Using all 8 H100 GPUs
master_addr=localhost
master_port=29500

# Model path - original pretrained model (for configs)
model_path="/opt/hpcaas/.mounts/fs-06ad2f76a5ad0b18f/leonlc/models/BAGEL-7B-MoT"

# Component paths (not used when finetune_from_hf=True, but required args)
llm_path="hf/Qwen2.5-0.5B-Instruct"
vae_path="flux/vae/ae.safetensors"
vit_path="hf/siglip-so400m-14-980-flash-attn2-navit"

# ⚠️ IMPORTANT: Set this to your previous training run's checkpoint directory
# The script will automatically find and resume from the latest checkpoint
checkpoint_dir="/home/leonlc/bagel_output/YOUR_PREVIOUS_RUN/checkpoints"

# Results will continue in the same directory
results_dir="/home/leonlc/bagel_output/YOUR_PREVIOUS_RUN"

echo "Starting BAGEL resume training on H100 cluster..."
echo "Using ${nproc_per_node} H100 GPUs: ${CUDA_VISIBLE_DEVICES}"
echo "Checkpoint dir: ${checkpoint_dir}"
echo "Will resume from latest checkpoint in: ${checkpoint_dir}"

# Run training
# Resume from our checkpoint (has both model and EMA weights)
torchrun \
  --nnodes=${num_nodes} \
  --node_rank=${node_rank} \
  --nproc_per_node=${nproc_per_node} \
  --master_addr=${master_addr} \
  --master_port=${master_port} \
  train/pretrain_unified_navit.py \
  --dataset_config_file ./data/configs/example.yaml \
  --layer_module Qwen2MoTDecoderLayer \
  --model_path ${model_path} \
  --llm_path ${llm_path} \
  --vae_path ${vae_path} \
  --vit_path ${vit_path} \
  --use_flex True \
  --finetune_from_hf True \
  --auto_resume True \
  --checkpoint_dir ${checkpoint_dir} \
  --results_dir ${results_dir} \
  --max_latent_size 64 \
  --num_workers 1 \
  --num_shard 8 \
  --visual_gen True \
  --visual_und True \
  --save_every 2000 \
  --log_every 10 \
  --wandb_offline False \
  --wandb_project bagel_h100 \
  --wandb_name resumed_run_$(date +%Y%m%d_%H%M%S) \
  --lr 2e-5 \
  --total_steps 100000 \
  --warmup_steps 2000 \
  --expected_num_tokens 10240 \
  --max_num_tokens 11520 \
  --max_num_tokens_per_sample 10240

echo "Training completed!"
echo "Results saved to: ${results_dir}"

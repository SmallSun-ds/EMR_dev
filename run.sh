#!/usr/bin/env bash
# ============================================================
# EMR (Medical Multi-Agent system with Experience)
# Example run script
# ============================================================

set -e

# ---------- Train mode example (train and save experience library) ----------
python run.py \
  --model_name deepseek-chat \
  --api_key "your-api-key-here" \
  --dataset_name MedQA \
  --dataset_path ./data/MedQA/US/4_options/phrases_no_exclude_test.jsonl \
  --embedding_model BAAI/bge-m3 \
  --exp_path ./exp_data/exp_library.pkl \
  --test True \
  --test_len 100 \
  --NUM_QD 3 \
  --NUM_OD 2 \
  --mode train

# ---------- Test mode example (load experience library for evaluation) ----------
# python run.py \
#   --model_name deepseek-chat \
#   --api_key "your-api-key-here" \
#   --dataset_name MedQA \
#   --dataset_path ./data/MedQA/Mainland/4_options/phrases_no_exclude_test.jsonl \
#   --embedding_model BAAI/bge-m3 \
#   --exp_path ./exp_data/exp_library.pkl \
#   --eval_path ./result_data/eval_result.json \
#   --test True \
#   --test_len 100 \
#   --NUM_QD 3 \
#   --NUM_OD 2 \
#   --mode test

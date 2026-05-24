#!/usr/bin/env bash
# ============================================================
# MAE (Medical Multi-Agent system with Experience)
# 运行脚本示例
# ============================================================

set -e

# ---------- Train 模式示例（训练并保存经验库） ----------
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

# ---------- Test 模式示例（加载经验库进行评估） ----------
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

#!/usr/bin/env bash
# 使用说明（当前为“极简 LoRA、无 QLoRA”版本，适配 32GB 单卡）：
# 1) 准备微调数据：jsonl（字段 instruction/input/output），默认 data/train_curated.jsonl
# 2) 确保 conda 环境已安装 transformers>=4.38、peft、datasets、accelerate
# 3) 运行：bash scripts/train_qwen_lora.sh  [可选:数据路径]

set -e

# 允许从命令行传入数据文件路径，否则默认 data/train_curated.jsonl
DATA_FILE=${1:-data/train_curated.jsonl}

# 进入项目根目录
cd "$(dirname "$0")/.."

source ~/miniconda3/etc/profile.d/conda.sh
conda activate graphrag

python scripts/finetune_qwen_lora.py \
  --model_name "Qwen/Qwen1.5-14B" \
  --data_file "$DATA_FILE" \
  --output_dir "outputs/qwen15_lora_fp16_tiny" \
  --no_qlora \
  --epochs 1 \
  --batch_size 1 \
  --grad_accum 128 \
  --lr 5e-5 \
  --max_length 128 \
  --lora_r 8 \
  --lora_alpha 16 \
  --lora_dropout 0.1 \
  --grad_checkpoint \
  --device_map cuda

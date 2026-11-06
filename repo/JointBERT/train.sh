#!/usr/bin/env bash
# Joint BERT on CONDA (see REPRO.md section 3). Run from repo/JointBERT.
set -euo pipefail

.venv/bin/python main.py --task conda --data_dir ../../prepared/jointbert \
  --model_type bert --model_dir conda_model --do_train --do_eval \
  --num_train_epochs 2 --max_seq_len 128 --logging_steps 758 --save_steps 758
# 8 GB GPU: add --train_batch_size 16 --gradient_accumulation_steps 2
#           and use --logging_steps 757 --save_steps 757 instead.

echo "Training finished. Now evaluating the model..."

python3 ../../scripts/conda_eval.py \
  ../../prepared/jointbert/conda/test/{label,seq.out} \
  conda_model/test.pred.{label,seq.out}

echo "Evaluation finished."

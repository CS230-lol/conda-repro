# Reproducing RNN-NLU and Joint BERT on CONDA (paper Table 5)

Run everything below on a Linux GPU/CPU box, not on the laptop.

## Layout

```
conda-repro/
  repo/CONDA       dataset (train/valid labelled, test unlabelled)
  repo/rnn-nlu     HadoopIt/rnn-nlu, patched (scripts/patches/rnn-nlu.patch)
  repo/JointBERT   monologg/JointBERT, patched (scripts/patches/jointbert.patch)
  scripts/prepare_conda.py  csv -> model input formats
  scripts/conda_eval.py     UCA, U-F1(E/I/A/O), T-F1 (+ per slot), JSA
  prepared/        output of prepare_conda.py
```

## 0. Copy to the training box

```bash
rsync -a --exclude .venv conda-repro/ <host>:~/conda-repro/
```

Starting from fresh clones instead: `git apply ../../scripts/patches/<name>.patch` inside each repo.

## 1. Prepare data (stdlib only, already done once locally)

```bash
cd ~/conda-repro
python3 scripts/prepare_conda.py repo/CONDA/data prepared
# train 24229 / dev 2692 / test 8974
```

- CONDA_test.csv has no labels (CodaLab), so test = CONDA_valid.csv, and dev = a 10% split of CONDA_train.csv (seed 42).
- Tokens come from the `slotTokens` column. `[SEPA]` is kept as a token with label `SEPA`; it is not counted in T-F1.
- The 1,102 rows with no tokens become one `_EMPTY_` token labelled `O`.

## 2. RNN-NLU (Liu & Lane 2016, TensorFlow 1.x)

```bash
cd ~/conda-repro/repo/rnn-nlu
# env: devcontainer ".devcontainer/rnn-nlu" (python:3.7 image + pip; uv no longer ships 3.7)
python run_multi-task_rnn.py \
  --data_dir ../../prepared/rnn-nlu --train_dir model_conda \
  --task joint --max_sequence_length 80 \
  --max_training_steps 1200 --steps_per_checkpoint 1200
python3 ../../scripts/conda_eval.py \
  ../../prepared/rnn-nlu/test/test.label ../../prepared/rnn-nlu/test/test.seq.out \
  model_conda/test_results/Test.pred.label model_conda/test_results/Test.pred.seq.out
```

- Bi-RNN and attention are on by default. Don't pass `--bidirectional_rnn True` (absl ignores a boolean flag given with a separate value).
- `--max_sequence_length` must be greater than the longest utterance (72 tokens). Otherwise `read_data` silently drops long rows and the predictions stop lining up with the gold files.
- The paper uses 1200 global steps at batch 16. That is less than one epoch, and it is what the paper reports.
- CPU is enough. TF 1.15 GPU would need CUDA 10.0.
- Without devcontainers: `docker run --rm -v ~/conda-repro:/w -w /w/repo/rnn-nlu python:3.7-slim-bookworm sh -c 'pip install tensorflow==1.15.5 protobuf==3.20.3 && python run_multi-task_rnn.py ...'`
- Use a fresh `--train_dir` for each run, because the script resumes from any checkpoint it finds there.

## 3. Joint BERT (bert-base-uncased, PyTorch)

```bash
cd ~/conda-repro/repo/JointBERT
uv venv -p 3.10 .venv
uv pip install -p .venv torch==2.1.2 transformers==4.30.2 seqeval==1.2.2 pytorch-crf==0.7.2 "numpy<2"
.venv/bin/python main.py --task conda --data_dir ../../prepared/jointbert \
  --model_type bert --model_dir conda_model --do_train --do_eval \
  --num_train_epochs 2 --max_seq_len 128 --logging_steps 758 --save_steps 758
python3 ../../scripts/conda_eval.py \
  ../../prepared/jointbert/conda/test/label ../../prepared/jointbert/conda/test/seq.out \
  conda_model/test.pred.label conda_model/test.pred.seq.out
```

- The paper uses 2 epochs. Other settings are the repo defaults (batch 32, lr 5e-5).
- 758 steps = 1 epoch (24229 / 32). `--do_eval` loads the last saved checkpoint, so this makes that checkpoint the end of epoch 2. With the default of 200 you would get step 1400.
- On an 8 GB GPU (for example an RTX 3070), batch 32 at seq 128 may run out of memory. Use `--train_batch_size 16 --gradient_accumulation_steps 2 --logging_steps 757 --save_steps 757` instead. The effective batch is still 32, and one epoch is then 757 optimizer steps.
- `--max_seq_len 128` keeps WordPiece from truncating long utterances. The default is 50.
- Ignore JointBERT's own `slot_f1`: seqeval expects BIO tags and CONDA's tags are not BIO. Use `conda_eval.py`.

## 4. Compare with Table 5

| Model | UCA | U-F1(E) | U-F1(I) | U-F1(A) | U-F1(O) | T-F1 | JSA |
|---|---|---|---|---|---|---|---|
| RNN-NLU (paper) | 0.905 | 0.813 | 0.720 | 0.783 | 0.944 | 0.970 | 0.854 |
| Joint BERT (paper) | 0.921 | 0.872 | 0.768 | 0.800 | 0.954 | 0.989 | 0.895 |

Expect small differences: the test split is different, and one seed is noisy. For a stable number, run JointBERT with 3 values of `--seed` and average.

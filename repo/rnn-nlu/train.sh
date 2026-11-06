set -e

python3 run_multi-task_rnn.py --data_dir ../../prepared/rnn-nlu --train_dir model_conda \
  --task joint --max_sequence_length 80 --max_training_steps 1200 --steps_per_checkpoint 1200

echo "Training finished. Evaluating on test set..."

python3 ../../scripts/conda_eval.py ../../prepared/rnn-nlu/test/test.{label,seq.out} \
  model_conda/test_results/Test.pred.{label,seq.out} | tee eval.log

echo "Evaluation finished."
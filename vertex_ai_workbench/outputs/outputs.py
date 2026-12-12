#####
--------------------------
Some outputs
-------------------------
Training part of the dataset
----------------------------
Generating train split: 3000 examples [00:00, 296556.96 examples/s]
Loaded deterministic splits -> Train: 2700 | Test: 300
Formatting forensic profiling prompts: 100%|██████████| 2700/2700 [00:00<00:00, 12155.97 examples/s]
Loading weights: 100%|██████████| 464/464 [02:18<00:00,  3.36it/s]
/opt/micromamba/lib/python3.12/site-packages/transformers/training_args.py:1541: FutureWarning: `gradient_checkpointing` is deprecated and will be removed in v6. Use `activation_checkpointing` instead.
  warnings.warn(f"`{old}` is deprecated and will be removed in v6. Use `{new}` instead.", FutureWarning)
trainable params: 54,018,048 || all params: 9,295,724,032 || trainable%: 0.5811
Adding EOS to train dataset: 100%|██████████| 2700/2700 [00:00<00:00, 25200.49 examples/s]
Tokenizing train dataset: 100%|██████████| 2700/2700 [00:00<00:00, 4484.30 examples/s]
Building labels for train dataset: 100%|██████████| 2700/2700 [00:00<00:00, 16059.85 examples/s]
Truncating train dataset: 100%|██████████| 2700/2700 [00:00<00:00, 17547.32 examples/s]
Dropping fully masked examples from train dataset: 100%|██████████| 2700/2700 [00:00<00:00, 128879.26 examples/s]
100%|██████████| 338/338 [29:09<00:00,  5.17s/it]
-------------------------------------------------------------------------------------------------------------------------------------
{'loss': '1.232', 'grad_norm': '0.5938', 'learning_rate': '0.000171', 'entropy': '1.164', 'mean_token_accuracy': '0.7526', 'num_tokens': '4.73e+04', 'epoch': '0.2963'}
{'loss': '1.062', 'grad_norm': '0.5508', 'learning_rate': '0.0001414', 'entropy': '1.03', 'mean_token_accuracy': '0.7765', 'num_tokens': '9.394e+04', 'epoch': '0.5926'}
{'loss': '1.071', 'grad_norm': '0.5977', 'learning_rate': '0.0001118', 'entropy': '1.046', 'mean_token_accuracy': '0.7743', 'num_tokens': '1.409e+05', 'epoch': '0.8889'}
{'loss': '0.9629', 'grad_norm': '0.7227', 'learning_rate': '8.225e-05', 'entropy': '0.9634', 'mean_token_accuracy': '0.7885', 'num_tokens': '1.875e+05', 'epoch': '1.184'}
{'loss': '0.9097', 'grad_norm': '0.8594', 'learning_rate': '5.266e-05', 'entropy': '0.9053', 'mean_token_accuracy': '0.7937', 'num_tokens': '2.348e+05', 'epoch': '1.48'}
{'loss': '0.8794', 'grad_norm': '0.9141', 'learning_rate': '2.308e-05', 'entropy': '0.8717', 'mean_token_accuracy': '0.7994', 'num_tokens': '2.814e+05', 'epoch': '1.776'}
{'train_runtime': '1749', 'train_samples_per_second': '3.087', 'train_steps_per_second': '0.193', 'train_loss': '1.008', 'entropy': '0.912', 'mean_token_accuracy': '0.7892', 'num_tokens': '3.177e+05', 'epoch': '2'}
Saved QLoRA adapters and tokenizer to ./outputs/gemma-2-9b/slice_3k_shuffled_ep2
-------------------------------------------------------------------------------------------------------------------------------------------
Loading weights: 100%|██████████| 464/464 [02:12<00:00,  3.49it/s]
/opt/micromamba/lib/python3.12/site-packages/transformers/training_args.py:1541: FutureWarning: `gradient_checkpointing` is deprecated and will be removed in v6. Use `activation_checkpointing` instead.
  warnings.warn(f"`{old}` is deprecated and will be removed in v6. Use `{new}` instead.", FutureWarning)
trainable params: 54,018,048 || all params: 9,295,724,032 || trainable%: 0.5811
Adding EOS to train dataset: 100%|██████████| 2700/2700 [00:00<00:00, 37521.48 examples/s]
Tokenizing train dataset: 100%|██████████| 2700/2700 [00:00<00:00, 4697.41 examples/s]
Building labels for train dataset: 100%|██████████| 2700/2700 [00:00<00:00, 16455.92 examples/s]
Truncating train dataset: 100%|██████████| 2700/2700 [00:00<00:00, 17796.66 examples/s]
Dropping fully masked examples from train dataset: 100%|██████████| 2700/2700 [00:00<00:00, 128028.36 examples/s]
100%|██████████| 169/169 [14:35<00:00,  5.18s/it]
{'loss': '1.149', 'grad_norm': '0.6875', 'learning_rate': '0.000142', 'entropy': '1.089', 'mean_token_accuracy': '0.7829', 'num_tokens': '4.617e+04', 'epoch': '0.2963'}
{'loss': '1.033', 'grad_norm': '0.5586', 'learning_rate': '8.284e-05', 'entropy': '1.013', 'mean_token_accuracy': '0.8002', 'num_tokens': '9.289e+04', 'epoch': '0.5926'}
{'loss': '1', 'grad_norm': '0.5234', 'learning_rate': '2.367e-05', 'entropy': '0.9754', 'mean_token_accuracy': '0.804', 'num_tokens': '1.396e+05', 'epoch': '0.8889'}
{'train_runtime': '875.9', 'train_samples_per_second': '3.083', 'train_steps_per_second': '0.193', 'train_loss': '1.061', 'entropy': '1.039', 'mean_token_accuracy': '0.7947', 'num_tokens': '1.574e+05', 'epoch': '1'}
Saved QLoRA adapters and tokenizer to ./outputs/gemma-2-9b/slice_3k_test
-----------------------------------------------------------------------------------------------------------------------------------
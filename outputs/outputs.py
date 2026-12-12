####
Outputs from some training and evaluation executions
-----------------------------------------------------
Smoke Test on QLoRA
-----------------------------------------------------
Using compute dtype: torch.bfloat16 (bf16=True, fp16=False)
Found 258 text-decoder target modules.
trainable params: 34,881,536 || all params: 7,975,982,368 || trainable%: 0.4373
{'loss': '5.137', 'grad_norm': '95', 'learning_rate': '0', 'entropy': '3.408', 'mean_token_accuracy': '0.2802', 'num_tokens': '1242', 'epoch': '0.125'}
{'loss': '5.443', 'grad_norm': '109', 'learning_rate': '0.0002', 'entropy': '3.384', 'mean_token_accuracy': '0.2678', 'num_tokens': '2449', 'epoch': '0.25'}
{'train_runtime': '16.45', 'train_samples_per_second': '1.945', 'train_steps_per_second': '0.122', 'train_loss': '5.29', 'epoch': '0.25'}
Completed QLORA training -> /content/bnc_profiling/outputs/gemma-4-E4B-qlora-check
--------------------------------------------------------------------------------------------------------------------------------------
Training on QloRA
-------------------------------------------------------------------------------------------------------------------------------------
Loading weights: 100%|██████████| 2076/2076 [00:05<00:00, 411.87it/s] 
Generating train split: 108832 examples [00:00, 751109.03 examples/s]
Map (num_proc=2): 100%|██████████| 128/128 [00:00<00:00, 409.36 examples/s]
Adding EOS to train dataset: 100%|██████████| 128/128 [00:00<00:00, 15311.17 examples/s]
Tokenizing train dataset: 100%|██████████| 128/128 [00:00<00:00, 2569.02 examples/s]
Building labels for train dataset: 100%|██████████| 128/128 [00:00<00:00, 8884.91 examples/s]
Truncating train dataset: 100%|██████████| 128/128 [00:00<00:00, 10683.79 examples/s]
Dropping fully masked examples from train dataset: 100%|██████████| 128/128 [00:00<00:00, 32840.16 examples/s]
100%|██████████| 2/2 [00:16<00:00,  8.22s/it]

# HRM_predicter copy 2 Notebook Summary

This document summarizes the model and training setup implemented in
`code/src/HRM_predicter copy 2.ipynb`, focusing on how it differs from the
original HRM repo and the key hyperparameters.

## Overview

The notebook adapts HRM (ACT V1) to ARC-AGI-3 frame transitions with a
delta-prediction objective:

- Input tokens: `[action_token, current_frame_pixels]`
- Target tokens: `[IGNORE, delta_pixels]`
- Delta definition: `delta = (next - current) mod num_colors`
- Visualization: `pred_next = (current + pred_delta) mod num_colors`

The model is still HRM (H/L hierarchical reasoning), but with action
conditioning injected into all pixel tokens.

## Changes from Original HRM

- Task: from ARC puzzle completion to 1-step frame transition prediction.
- Input/target: predicts per-pixel delta tokens instead of the next frame
  directly.
- Action conditioning: action embedding (first token) is added to all pixel
  token embeddings.
- Puzzle embeddings disabled: `puzzle_emb_ndim = 0` and `num_puzzle_identifiers = 1`.
- Halting config: `halt_max_steps = 16`, `halt_exploration_prob = 0.0`
  (original uses exploration).
- Data pipeline: Hugging Face DatasetDict; valid pairs are adjacent steps
  with matching `game_id` and `step+1`.

## Model Details

Base model:
- `HierarchicalReasoningModel_ACTV1` with ACT loss head.
- Positional encodings: RoPE.
- Action-conditioned inner module (`ActionConditionedHRMInner`) adds the
  action embedding to all pixel tokens.

Tokenization:
- Colors are tokens `0..(num_colors-1)`.
- Actions are tokens `num_colors..(num_colors+num_actions-1)`.
- Sequence length: `1 + image_size * image_size` (action + pixels).

## Hyperparameters (Current Defaults)

Data:
- `split_name = "as66-0"`
- `train_size = 1500` (val uses remaining samples)
- `val_size = None`
- `batch_size = 16`, `num_workers = 2`
- `image_size = 64`, `num_colors = 16`, `num_actions = 9`

Model:
- `hidden_size = 512`, `num_heads = 8`
- `H_layers = 4`, `L_layers = 4`
- `H_cycles = 2`, `L_cycles = 2`
- `expansion = 4.0`
- `pos_encodings = "rope"`
- `puzzle_emb_ndim = 0`
- `halt_max_steps = 16`, `halt_exploration_prob = 0.0`
- `loss_type = "stablemax_cross_entropy"`
- `forward_dtype = bfloat16 if supported else float32`

Optimization:
- `lr = 1e-4`, `weight_decay = 0.1`
- `epochs = 5`, `log_interval = 50`
- Optimizer: `AdamATan2` if available, otherwise `AdamW`

## Notes

- The loss/accuracy reported are for delta tokens, not direct next-frame
  pixels. If you need frame accuracy, compute it on the reconstructed frame.

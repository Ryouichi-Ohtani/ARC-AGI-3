# Frame Prediction with Transformer

ARC-AGI dataset for frame prediction (Decoder-only Transformer)

## Setup

1. Extract dataset:
```bash
unzip hf_dataset.zip
```


## Run

```bash
python3 10_transformer_base.py \
  --num_epochs 1000 \
  --batch_size 16 \
  --d_model 128 \
  --nhead 4 \
  --num_layers 4 \
  --val_interval 10 \
  --train_size 50 \
  --val_size 500 \
  --val_loss_threshold 0.05 \
  --val_acc_threshold 0.9995 \
  --patience 3 \
  --splits as66-0 as66-1 as66-2 as66-3 as66-4 as66-5 as66-6 as66-7
```

## Arguments

- `--d_model`: Transformer dimension
- `--nhead`: Number of attention heads
- `--num_layers`: Number of Transformer layers
- `--train_size`: Training data size
- `--val_size`: Validation data size
- `--val_interval`: Validation interval (iterations)
- `--val_loss_threshold`: Val loss threshold to proceed to next split
- `--val_acc_threshold`: Val accuracy threshold to proceed to next split
- `--patience`: Early stopping patience (stop if no improvement)
- `--splits`: List of split names for continual learning

## Model Architecture

- **Decoder-only Transformer** (GPT-style)
- **Action embedding**: Added to all pixel tokens
- **2D Positional Encoding**: Spatial structure aware (row/col)
- **Input**: `[action_token, pixel_0+action, ..., pixel_4095+action]`
- **Output**: Next frame pixel values (0-15)

## Logs

- TensorBoard: `runs/` directory
- Prediction images: `logs/` directory
- Checkpoints: `checkpoints/` directory (only with `--save_model`)

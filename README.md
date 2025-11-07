# Tiny LLM: A Minimal Language Model from Scratch

A minimal, educational implementation of a vLLM-like Transformer language model in PyTorch. This project is designed for learning and experimentation, not production use.

## Features

- **Decoder-only Transformer architecture** (GPT-style)
- **Configurable architecture**: layers, heads, embedding dimensions, context length
- **Modern components**:
  - Rotary Position Embeddings (RoPE)
  - Layer normalization with residual connections
  - Causal self-attention with efficient masking
- **Training features**:
  - Gradient accumulation
  - Mixed precision training (AMP)
  - Learning rate scheduling (cosine warmup + decay)
  - Checkpoint saving/loading
- **Inference features**:
  - Top-k sampling
  - Top-p (nucleus) sampling
  - Temperature control
- **Simple tokenizer**: Byte-level character tokenizer
- **Dataset support**: Tiny Shakespeare and custom text datasets

## Installation

```bash
# Requires PyTorch
pip install torch

# Optional: for faster training
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

## Quick Start

### 1. Train a Model

```bash
# Basic training
python train.py --epochs 10 --batch-size 32

# With mixed precision and gradient accumulation
python train.py \
    --epochs 10 \
    --batch-size 32 \
    --use-amp \
    --grad-accum-steps 4 \
    --learning-rate 3e-4

# Custom architecture
python train.py \
    --embed-dim 512 \
    --num-layers 6 \
    --num-heads 8 \
    --ffn-dim 2048 \
    --seq-len 256
```

### 2. Generate Text

```bash
# Basic generation
python sample.py --checkpoint checkpoints/checkpoint_final.pt --prompt "The"

# With custom sampling parameters
python sample.py \
    --checkpoint checkpoints/checkpoint_final.pt \
    --prompt "Once upon a time" \
    --max-tokens 200 \
    --temperature 0.8 \
    --top-k 50 \
    --top-p 0.9

# Interactive mode
python sample.py --checkpoint checkpoints/checkpoint_final.pt --interactive
```

### 3. Run Sanity Checks

```python
from model import TinyLLM
from tokenizer import SimpleTokenizer
from utils import run_sanity_checks

model = TinyLLM(vocab_size=256, embed_dim=128, num_layers=2, num_heads=4)
tokenizer = SimpleTokenizer(vocab_size=256)

run_sanity_checks(model, tokenizer, device='cpu')
```

## Architecture

### Model Components

- **Token Embeddings**: Maps token indices to dense vectors
- **Rotary Position Embeddings (RoPE)**: Position encoding without explicit positional embeddings
- **Transformer Blocks**: Each block contains:
  - Pre-norm layer normalization
  - Causal self-attention with RoPE
  - Feed-forward network (GELU activation)
  - Residual connections
- **Output Layer**: Layer norm + linear projection to vocabulary

### Hyperparameters

Default configuration:
- `embed_dim`: 512 (embedding dimension)
- `num_layers`: 6 (transformer layers)
- `num_heads`: 8 (attention heads)
- `ffn_dim`: 2048 (feed-forward dimension)
- `max_seq_len`: 2048 (maximum sequence length)
- `dropout`: 0.1
- `vocab_size`: 256 (byte-level)

## Training

### Training Loop Features

- **Gradient Accumulation**: Accumulate gradients over multiple batches
- **Mixed Precision (AMP)**: Use FP16 for faster training on GPUs
- **Learning Rate Scheduling**: Cosine decay with warmup
- **Gradient Clipping**: Prevent gradient explosion
- **Checkpoint Saving**: Save model state periodically

### Example Training Command

```bash
python train.py \
    --epochs 20 \
    --batch-size 32 \
    --grad-accum-steps 4 \
    --use-amp \
    --learning-rate 3e-4 \
    --warmup-steps 1000 \
    --save-interval 5
```

### Training Arguments

```
--data-dir: Data directory (default: 'data')
--checkpoint-dir: Checkpoint directory (default: 'checkpoints')
--epochs: Number of training epochs
--batch-size: Batch size
--seq-len: Sequence length
--embed-dim: Embedding dimension
--num-layers: Number of transformer layers
--num-heads: Number of attention heads
--ffn-dim: FFN dimension
--learning-rate: Learning rate (default: 3e-4)
--weight-decay: Weight decay (default: 0.1)
--dropout: Dropout rate (default: 0.1)
--warmup-steps: Warmup steps (default: 1000)
--grad-accum-steps: Gradient accumulation steps (default: 1)
--use-amp: Enable mixed precision training
--device: Device (auto/cpu/cuda)
--clip-grad: Gradient clipping norm (default: 1.0)
--save-interval: Save checkpoint every N epochs (default: 1)
--resume: Resume from checkpoint path
```

## Inference

### Sampling Methods

- **Temperature**: Controls randomness (higher = more random)
- **Top-k**: Sample from top k most likely tokens
- **Top-p (Nucleus)**: Sample from tokens with cumulative probability ≤ p

### Example Inference Commands

```bash
# Creative generation (high temperature)
python sample.py --checkpoint ckpt.pt --prompt "The future" --temperature 1.2

# Focused generation (low temperature, top-k)
python sample.py --checkpoint ckpt.pt --prompt "The answer is" --temperature 0.7 --top-k 20

# Nucleus sampling
python sample.py --checkpoint ckpt.pt --prompt "Once upon" --top-p 0.9
```

## Code Structure

```
.
├── model.py          # Transformer model architecture
├── tokenizer.py      # Tokenizer implementation
├── train.py          # Training script
├── sample.py         # Inference/sampling script
├── utils.py          # Dataset and utility functions
└── README.md         # This file
```

## Model Architecture Details

### Causal Self-Attention

- Uses causal masking to prevent attention to future tokens
- Supports Rotary Position Embeddings (RoPE)
- Efficient attention computation with optional optimizations

### Feed-Forward Network

- Standard two-layer MLP with GELU activation
- Dropout for regularization

### Pre-Norm Architecture

- Layer normalization before attention and FFN
- Residual connections for gradient flow
- More stable than post-norm for deep networks

## Memory and Speed Optimizations

- **Efficient Causal Masking**: Uses triangular mask for attention
- **Gradient Accumulation**: Reduces memory footprint
- **Mixed Precision**: FP16 for faster training
- **Checkpointing**: Save/load model state efficiently

## Limitations

This is an educational implementation with several limitations:

- **Simple Tokenizer**: Uses byte-level character tokenizer (not production-grade)
- **No Flash Attention**: Uses standard attention (can be slow for long sequences)
- **Limited Optimizations**: Missing many production optimizations
- **Small Scale**: Designed for small experiments, not large-scale training

## Examples

### Example 1: Overfit Small Dataset

```python
from model import TinyLLM
from tokenizer import SimpleTokenizer
from utils import TextDataset, create_dataloader, test_model_overfit

tokenizer = SimpleTokenizer(vocab_size=256)
dataset = TextDataset("Hello world! " * 100, tokenizer, seq_len=32)
model = TinyLLM(vocab_size=256, embed_dim=128, num_layers=2, num_heads=4)

test_model_overfit(model, dataset, num_epochs=10)
```

### Example 2: Custom Training

```python
from model import TinyLLM
from tokenizer import SimpleTokenizer
from utils import TinyShakespeareDataset, create_dataloader
import torch

# Setup
tokenizer = SimpleTokenizer(vocab_size=256)
dataset = TinyShakespeareDataset('data', tokenizer, seq_len=256)
dataloader = create_dataloader(dataset, batch_size=32)

model = TinyLLM(
    vocab_size=256,
    embed_dim=512,
    num_layers=6,
    num_heads=8,
).cuda()

optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)

# Train
for epoch in range(10):
    for tokens, targets in dataloader:
        tokens, targets = tokens.cuda(), targets.cuda()
        logits, loss = model(tokens, targets)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
```

## Testing

Run sanity checks to verify the model works:

```python
python -c "from model import TinyLLM; from tokenizer import SimpleTokenizer; from utils import run_sanity_checks; model = TinyLLM(vocab_size=256); tokenizer = SimpleTokenizer(256); run_sanity_checks(model, tokenizer)"
```

## References

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) - Original Transformer paper
- [GPT-2](https://openai.com/research/gpt-2) - Decoder-only architecture
- [RoPE: Rotary Position Embedding](https://arxiv.org/abs/2104.09864) - Rotary embeddings
- [vLLM](https://github.com/vllm-project/vllm) - High-performance inference library

## License

This is educational code. Use freely for learning and experimentation.

## Contributing

This is a learning project. Feel free to fork, modify, and experiment!


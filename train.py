"""
Training script for Tiny LLM.

Supports:
- Gradient accumulation
- Mixed precision (AMP)
- Learning rate scheduling (cosine warmup + decay)
- Checkpoint saving/loading
- CPU/GPU switching
"""

import argparse
import os
import time
import math
from typing import Optional
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torch.cuda.amp import autocast, GradScaler
from model import TinyLLM
from tokenizer import SimpleTokenizer
from utils import TinyShakespeareDataset, create_dataloader


def get_lr_scheduler(optimizer, warmup_steps: int, max_steps: int, min_lr: float = 0.0):
    """
    Create learning rate scheduler with cosine decay and warmup.
    
    Args:
        optimizer: Optimizer
        warmup_steps: Number of warmup steps
        max_steps: Total training steps
        min_lr: Minimum learning rate
    
    Returns:
        Learning rate scheduler
    """
    def lr_lambda(current_step):
        if current_step < warmup_steps:
            return current_step / warmup_steps
        else:
            progress = (current_step - warmup_steps) / (max_steps - warmup_steps)
            return max(min_lr, 0.5 * (1 + math.cos(math.pi * progress)))
    
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def train_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler._LRScheduler,
    scaler: Optional[GradScaler],
    device: str,
    grad_accum_steps: int = 1,
    use_amp: bool = False,
    clip_grad: float = 1.0,
):
    """
    Train for one epoch.
    
    Args:
        model: Model to train
        dataloader: Data loader
        optimizer: Optimizer
        scheduler: Learning rate scheduler
        scaler: Gradient scaler for AMP (None if not using AMP)
        device: Device to train on
        grad_accum_steps: Gradient accumulation steps
        use_amp: Whether to use mixed precision
        clip_grad: Gradient clipping norm
    
    Returns:
        Average loss for the epoch
    """
    model.train()
    total_loss = 0.0
    num_batches = 0
    
    optimizer.zero_grad()
    
    for batch_idx, (tokens, targets) in enumerate(dataloader):
        tokens = tokens.to(device)
        targets = targets.to(device)
        
        # Forward pass with optional AMP
        if use_amp and scaler is not None:
            with autocast():
                logits, loss = model(tokens, targets)
                loss = loss / grad_accum_steps  # Scale loss for gradient accumulation
        else:
            logits, loss = model(tokens, targets)
            loss = loss / grad_accum_steps
        
        # Backward pass
        if use_amp and scaler is not None:
            scaler.scale(loss).backward()
        else:
            loss.backward()
        
        # Update weights (after accumulating gradients)
        if (batch_idx + 1) % grad_accum_steps == 0:
            # Gradient clipping
            if use_amp and scaler is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
                scaler.step(optimizer)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
                optimizer.step()
            
            scheduler.step()
            optimizer.zero_grad()
        
        total_loss += loss.item() * grad_accum_steps  # Unscale for logging
        num_batches += 1
    
    return total_loss / num_batches


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler._LRScheduler,
    epoch: int,
    loss: float,
    checkpoint_dir: str,
    filename: str = 'checkpoint.pt',
):
    """Save training checkpoint."""
    os.makedirs(checkpoint_dir, exist_ok=True)
    checkpoint_path = os.path.join(checkpoint_dir, filename)
    
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'loss': loss,
        'model_config': {
            'vocab_size': model.vocab_size,
            'embed_dim': model.embed_dim,
            'num_layers': model.num_layers,
            'num_heads': model.num_heads,
            'ffn_dim': model.blocks[0].ffn.w1.out_features if hasattr(model.blocks[0].ffn, 'w1') else 2048,
            'max_seq_len': model.max_seq_len,
            'use_rope': model.use_rope,
        }
    }
    
    torch.save(checkpoint, checkpoint_path)
    print(f"✓ Checkpoint saved to {checkpoint_path}")


def load_checkpoint(
    checkpoint_path: str,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler._LRScheduler,
):
    """Load training checkpoint."""
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    epoch = checkpoint['epoch']
    loss = checkpoint['loss']
    
    print(f"✓ Checkpoint loaded from {checkpoint_path}")
    print(f"  Resuming from epoch {epoch}, loss: {loss:.4f}")
    
    return epoch, loss


def main():
    parser = argparse.ArgumentParser(description='Train Tiny vLLM')
    parser.add_argument('--data-dir', type=str, default='data', help='Data directory')
    parser.add_argument('--checkpoint-dir', type=str, default='checkpoints', help='Checkpoint directory')
    parser.add_argument('--epochs', type=int, default=10, help='Number of epochs')
    parser.add_argument('--batch-size', type=int, default=32, help='Batch size')
    parser.add_argument('--seq-len', type=int, default=256, help='Sequence length')
    parser.add_argument('--embed-dim', type=int, default=512, help='Embedding dimension')
    parser.add_argument('--num-layers', type=int, default=1, help='Number of transformer layers')
    parser.add_argument('--num-heads', type=int, default=1, help='Number of attention heads')
    parser.add_argument('--ffn-dim', type=int, default=2048, help='FFN dimension')
    parser.add_argument('--learning-rate', type=float, default=3e-4, help='Learning rate')
    parser.add_argument('--weight-decay', type=float, default=0.1, help='Weight decay')
    parser.add_argument('--dropout', type=float, default=0.1, help='Dropout rate')
    parser.add_argument('--warmup-steps', type=int, default=1000, help='Warmup steps')
    parser.add_argument('--grad-accum-steps', type=int, default=1, help='Gradient accumulation steps')
    parser.add_argument('--use-amp', action='store_true', help='Use mixed precision training')
    parser.add_argument('--device', type=str, default='auto', help='Device (auto/cpu/cuda)')
    parser.add_argument('--clip-grad', type=float, default=1.0, help='Gradient clipping norm')
    parser.add_argument('--save-interval', type=int, default=1, help='Save checkpoint every N epochs')
    parser.add_argument('--resume', type=str, default=None, help='Resume from checkpoint')
    parser.add_argument('--vocab-size', type=int, default=256, help='Vocabulary size')
    
    args = parser.parse_args()
    
    # Determine device
    if args.device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        device = args.device
    
    print(f"Using device: {device}")
    print(f"PyTorch version: {torch.__version__}")
    if device == 'cuda':
        print(f"CUDA version: {torch.version.cuda}")
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    
    # Create tokenizer
    tokenizer = SimpleTokenizer(vocab_size=args.vocab_size)
    print(f"Tokenizer vocab size: {len(tokenizer)}")
    
    # Create dataset and dataloader
    print("Loading dataset...")
    dataset = TinyShakespeareDataset(args.data_dir, tokenizer, seq_len=args.seq_len)
    dataloader = create_dataloader(dataset, batch_size=args.batch_size, shuffle=True)
    print(f"Dataset size: {len(dataset)} sequences")
    
    # Create model
    print("Creating model...")
    model = TinyLLM(
        vocab_size=len(tokenizer),
        embed_dim=args.embed_dim,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        ffn_dim=args.ffn_dim,
        max_seq_len=args.seq_len,
        dropout=args.dropout,
        use_rope=True,
    ).to(device)
    
    # Count parameters
    num_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {num_params:,} ({trainable_params:,} trainable)")
    
    # Create optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
        betas=(0.9, 0.95),
    )
    
    # Create learning rate scheduler
    total_steps = len(dataloader) * args.epochs
    scheduler = get_lr_scheduler(optimizer, args.warmup_steps, total_steps)
    
    # Gradient scaler for AMP
    scaler = GradScaler() if args.use_amp else None
    
    # Resume from checkpoint if specified
    start_epoch = 0
    if args.resume:
        start_epoch, _ = load_checkpoint(args.resume, model, optimizer, scheduler)
        start_epoch += 1
    
    # Training loop
    print("\nStarting training...")
    print(f"Total steps: {total_steps}")
    print(f"Batch size: {args.batch_size}")
    print(f"Gradient accumulation: {args.grad_accum_steps}")
    print(f"Mixed precision: {args.use_amp}")
    print("-" * 60)
    
    for epoch in range(start_epoch, args.epochs):
        start_time = time.time()
        
        # Train one epoch
        avg_loss = train_epoch(
            model,
            dataloader,
            optimizer,
            scheduler,
            scaler,
            device,
            args.grad_accum_steps,
            args.use_amp,
            args.clip_grad,
        )
        
        epoch_time = time.time() - start_time
        current_lr = scheduler.get_last_lr()[0]
        
        print(
            f"Epoch {epoch+1}/{args.epochs} | "
            f"Loss: {avg_loss:.4f} | "
            f"LR: {current_lr:.2e} | "
            f"Time: {epoch_time:.2f}s"
        )
        
        # Save checkpoint
        if (epoch + 1) % args.save_interval == 0:
            save_checkpoint(
                model,
                optimizer,
                scheduler,
                epoch,
                avg_loss,
                args.checkpoint_dir,
                f'checkpoint_epoch_{epoch+1}.pt',
            )
    
    # Save final checkpoint
    save_checkpoint(
        model,
        optimizer,
        scheduler,
        args.epochs - 1,
        avg_loss,
        args.checkpoint_dir,
        'checkpoint_final.pt',
    )
    
    print("\n✓ Training completed!")


if __name__ == '__main__':
    main()


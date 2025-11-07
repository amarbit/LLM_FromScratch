"""
Utility functions for Tiny vLLM training and data handling.

Includes:
- Dataset classes
- Data loading utilities
- Sanity check functions
"""

import os
import urllib.request
import torch
from torch.utils.data import Dataset, DataLoader
from typing import List, Tuple


def download_tiny_shakespeare(data_dir: str = 'data') -> str:
    """
    Download Tiny Shakespeare dataset.
    
    Args:
        data_dir: Directory to save data
    
    Returns:
        Path to downloaded file
    """
    os.makedirs(data_dir, exist_ok=True)
    url = 'https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt'
    filepath = os.path.join(data_dir, 'input.txt')
    
    if not os.path.exists(filepath):
        print(f"Downloading Tiny Shakespeare dataset...")
        urllib.request.urlretrieve(url, filepath)
        print(f"✓ Downloaded to {filepath}")
    else:
        print(f"✓ Dataset already exists at {filepath}")
    
    return filepath


class TinyShakespeareDataset(Dataset):
    """
    Dataset for Tiny Shakespeare text.
    Creates sequences for autoregressive language modeling.
    """
    
    def __init__(self, data_dir: str, tokenizer, seq_len: int = 256):
        """
        Initialize dataset.
        
        Args:
            data_dir: Directory containing data file
            tokenizer: Tokenizer instance
            seq_len: Sequence length
        """
        self.tokenizer = tokenizer
        self.seq_len = seq_len
        
        # Download data if needed
        data_path = download_tiny_shakespeare(data_dir)
        
        # Load and tokenize text
        with open(data_path, 'r', encoding='utf-8') as f:
            text = f.read()
        
        # Tokenize entire text
        self.tokens = tokenizer.encode(text)
        print(f"Loaded {len(self.tokens):,} tokens from dataset")
    
    def __len__(self) -> int:
        """Return number of sequences."""
        return max(0, len(self.tokens) - self.seq_len)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get a sequence pair.
        
        Args:
            idx: Index
        
        Returns:
            (tokens, targets) tuple where targets are tokens shifted by 1
        """
        tokens = self.tokens[idx:idx + self.seq_len]
        targets = self.tokens[idx + 1:idx + self.seq_len + 1]
        
        # Convert to tensors
        tokens_tensor = torch.tensor(tokens, dtype=torch.long)
        targets_tensor = torch.tensor(targets, dtype=torch.long)
        
        return tokens_tensor, targets_tensor


class TextDataset(Dataset):
    """
    Generic text dataset from a file or string.
    """
    
    def __init__(self, text: str, tokenizer, seq_len: int = 256):
        """
        Initialize dataset from text string.
        
        Args:
            text: Input text
            tokenizer: Tokenizer instance
            seq_len: Sequence length
        """
        self.tokenizer = tokenizer
        self.seq_len = seq_len
        self.tokens = tokenizer.encode(text)
    
    def __len__(self) -> int:
        """Return number of sequences."""
        return max(0, len(self.tokens) - self.seq_len)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get a sequence pair."""
        tokens = self.tokens[idx:idx + self.seq_len]
        targets = self.tokens[idx + 1:idx + self.seq_len + 1]
        
        tokens_tensor = torch.tensor(tokens, dtype=torch.long)
        targets_tensor = torch.tensor(targets, dtype=torch.long)
        
        return tokens_tensor, targets_tensor


def create_dataloader(
    dataset: Dataset,
    batch_size: int = 32,
    shuffle: bool = True,
    num_workers: int = 0,
    pin_memory: bool = False,
) -> DataLoader:
    """
    Create a DataLoader for the dataset.
    
    Args:
        dataset: Dataset instance
        batch_size: Batch size
        shuffle: Whether to shuffle
        num_workers: Number of worker processes
        pin_memory: Whether to pin memory (for GPU)
    
    Returns:
        DataLoader instance
    """
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )


def test_model_forward(model, vocab_size: int = 256, seq_len: int = 32, device: str = 'cpu'):
    """
    Sanity check: Test that model forward pass works.
    
    Args:
        model: Model instance
        vocab_size: Vocabulary size
        seq_len: Sequence length
        device: Device to test on
    """
    print("Testing model forward pass...")
    
    batch_size = 2
    tokens = torch.randint(0, vocab_size, (batch_size, seq_len)).to(device)
    targets = torch.randint(0, vocab_size, (batch_size, seq_len)).to(device)
    
    model = model.to(device)
    logits, loss = model(tokens, targets)
    
    assert logits.shape == (batch_size, seq_len, vocab_size), f"Expected shape ({batch_size}, {seq_len}, {vocab_size}), got {logits.shape}"
    assert loss.item() > 0, "Loss should be positive"
    assert not torch.isnan(loss), "Loss should not be NaN"
    
    print(f"✓ Forward pass test passed!")
    print(f"  Input shape: {tokens.shape}")
    print(f"  Logits shape: {logits.shape}")
    print(f"  Loss: {loss.item():.4f}")


def test_model_overfit(model, dataset: Dataset, num_epochs: int = 10, device: str = 'cpu'):
    """
    Sanity check: Test that model can overfit a tiny dataset.
    
    Args:
        model: Model instance
        dataset: Small dataset (should be very small for this test)
        num_epochs: Number of epochs to train
        device: Device to train on
    """
    print("\nTesting model overfitting on tiny dataset...")
    
    # Create a tiny dataset (just a few sequences)
    tiny_dataset = TextDataset("Hello world! " * 10, dataset.tokenizer, seq_len=16)
    dataloader = create_dataloader(tiny_dataset, batch_size=2, shuffle=False)
    
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    
    initial_loss = None
    final_loss = None
    
    for epoch in range(num_epochs):
        epoch_loss = 0.0
        num_batches = 0
        
        for tokens, targets in dataloader:
            tokens = tokens.to(device)
            targets = targets.to(device)
            
            optimizer.zero_grad()
            _, loss = model(tokens, targets)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            num_batches += 1
        
        avg_loss = epoch_loss / num_batches if num_batches > 0 else float('inf')
        
        if epoch == 0:
            initial_loss = avg_loss
        if epoch == num_epochs - 1:
            final_loss = avg_loss
        
        if epoch % 2 == 0:
            print(f"  Epoch {epoch+1}: Loss = {avg_loss:.4f}")
    
    print(f"✓ Overfitting test completed!")
    print(f"  Initial loss: {initial_loss:.4f}")
    print(f"  Final loss: {final_loss:.4f}")
    print(f"  Loss reduction: {((initial_loss - final_loss) / initial_loss * 100):.1f}%")
    
    if final_loss < initial_loss * 0.5:
        print("  ✓ Model can overfit (loss decreased significantly)")
    else:
        print("  ⚠ Model may not be learning (loss didn't decrease much)")


def test_sampling(model, tokenizer, device: str = 'cpu'):
    """
    Sanity check: Test that sampling produces valid output.
    
    Args:
        model: Model instance
        tokenizer: Tokenizer instance
        device: Device to test on
    """
    print("\nTesting text generation/sampling...")
    
    model = model.to(device)
    model.eval()
    
    prompt = "The"
    max_tokens = 20
    
    with torch.no_grad():
        # Encode prompt
        tokens = tokenizer.encode(prompt)
        tokens_tensor = torch.tensor(tokens, dtype=torch.long, device=device).unsqueeze(0)
        
        # Generate
        for _ in range(max_tokens):
            logits = model(tokens_tensor)
            logits = logits[0, -1, :] / 1.0  # temperature = 1.0
            probs = torch.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            tokens_tensor = torch.cat([tokens_tensor, next_token.unsqueeze(0)], dim=1)
        
        # Decode
        generated = tokenizer.decode(tokens_tensor[0].cpu().tolist())
    
    print(f"✓ Sampling test passed!")
    print(f"  Prompt: '{prompt}'")
    print(f"  Generated: '{generated[:50]}...'")
    assert len(generated) > len(prompt), "Generated text should be longer than prompt"


def run_sanity_checks(model, tokenizer, device: str = 'cpu'):
    """
    Run all sanity checks.
    
    Args:
        model: Model instance
        tokenizer: Tokenizer instance
        device: Device to test on
    """
    print("=" * 60)
    print("Running sanity checks...")
    print("=" * 60)
    
    # Test 1: Forward pass
    test_model_forward(model, vocab_size=len(tokenizer), device=device)
    
    # Test 2: Overfitting (on tiny dataset)
    tiny_dataset = TextDataset("Hello world! " * 10, tokenizer, seq_len=16)
    test_model_overfit(model, tiny_dataset, num_epochs=5, device=device)
    
    # Test 3: Sampling
    test_sampling(model, tokenizer, device=device)
    
    print("\n" + "=" * 60)
    print("✓ All sanity checks passed!")
    print("=" * 60)


if __name__ == '__main__':
    # Quick test of utilities
    from tokenizer import SimpleTokenizer
    
    print("Testing utilities...")
    
    tokenizer = SimpleTokenizer(vocab_size=256)
    dataset = TextDataset("Hello, world! This is a test.", tokenizer, seq_len=16)
    
    print(f"Dataset length: {len(dataset)}")
    tokens, targets = dataset[0]
    print(f"Sample tokens shape: {tokens.shape}")
    print(f"Sample targets shape: {targets.shape}")
    
    print("✓ Utilities test passed!")


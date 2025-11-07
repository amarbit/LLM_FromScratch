"""
Tiny LLM: A minimal Transformer decoder-only language model from scratch.

This module implements a simplified Transformer architecture similar to GPT,
with configurable layers, attention heads, and embedding dimensions.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


class RotaryPositionalEmbedding(nn.Module):
    """
    Rotary Position Embedding (RoPE) for better position encoding.
    Implements the rotary embedding as described in "RoFormer: Enhanced Transformer with Rotary Position Embedding"
    """
    
    def __init__(self, dim: int, max_seq_len: int = 2048, base: int = 10000):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer('inv_freq', inv_freq)
        self.max_seq_len = max_seq_len
        
        # Precompute cos/sin cache
        t = torch.arange(max_seq_len).float()
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        self.register_buffer('cos_cache', emb.cos()[None, None, :, :])
        self.register_buffer('sin_cache', emb.sin()[None, None, :, :])
    
    def forward(self, x: torch.Tensor, seq_len: Optional[int] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply rotary embeddings to input tensor.
        
        Args:
            x: Input tensor of shape (batch, heads, seq_len, head_dim)
            seq_len: Optional sequence length (if None, uses x.shape[2])
        
        Returns:
            cos, sin tensors for rotary embedding
        """
        seq_len = seq_len or x.shape[2]
        cos = self.cos_cache[:, :, :seq_len, :x.shape[-1]]
        sin = self.sin_cache[:, :, :seq_len, :x.shape[-1]]
        return cos, sin


def apply_rotary_pos_emb(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Apply rotary positional embedding to query and key tensors.
    
    Args:
        q: Query tensor (batch, heads, seq_len, head_dim)
        k: Key tensor (batch, heads, seq_len, head_dim)
        cos: Cosine cache
        sin: Sine cache
    
    Returns:
        Rotated query and key tensors
    """
    def rotate_half(x):
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat([-x2, x1], dim=-1)
    
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


class CausalSelfAttention(nn.Module):
    """
    Causal (masked) self-attention with optional flash-attention optimization.
    """
    
    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        dropout: float = 0.1,
        bias: bool = False,
        use_rope: bool = True,
        max_seq_len: int = 2048,
    ):
        super().__init__()
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"
        
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.use_rope = use_rope
        
        # QKV projections
        self.qkv_proj = nn.Linear(embed_dim, 3 * embed_dim, bias=bias)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.dropout = nn.Dropout(dropout)
        
        # Rotary positional embeddings
        if use_rope:
            self.rope = RotaryPositionalEmbedding(self.head_dim, max_seq_len)
        else:
            self.rope = None
    
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward pass of causal self-attention.
        
        Args:
            x: Input tensor of shape (batch, seq_len, embed_dim)
            mask: Optional attention mask (if None, creates causal mask)
        
        Returns:
            Output tensor of shape (batch, seq_len, embed_dim)
        """
        batch_size, seq_len, embed_dim = x.shape
        
        # Compute Q, K, V
        qkv = self.qkv_proj(x)  # (batch, seq_len, 3 * embed_dim)
        q, k, v = qkv.chunk(3, dim=-1)  # Each: (batch, seq_len, embed_dim)
        
        # Reshape for multi-head attention
        q = q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Apply rotary positional embeddings
        if self.use_rope and self.rope is not None:
            cos, sin = self.rope(q, seq_len)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
        
        # Scaled dot-product attention
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        
        # Apply causal mask (if not provided, create one)
        if mask is None:
            mask = torch.triu(torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool), diagonal=1)
            mask = mask.unsqueeze(0).unsqueeze(0)  # (1, 1, seq_len, seq_len)
        
        scores = scores.masked_fill(mask, float('-inf'))
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        # Apply attention to values
        out = torch.matmul(attn_weights, v)  # (batch, heads, seq_len, head_dim)
        
        # Reshape and project output
        out = out.transpose(1, 2).contiguous().view(batch_size, seq_len, embed_dim)
        out = self.out_proj(out)
        
        return out


class FeedForward(nn.Module):
    """
    Position-wise feed-forward network with GELU activation.
    """
    
    def __init__(self, embed_dim: int, ffn_dim: int, dropout: float = 0.1, bias: bool = False):
        super().__init__()
        self.w1 = nn.Linear(embed_dim, ffn_dim, bias=bias)
        self.w2 = nn.Linear(ffn_dim, embed_dim, bias=bias)
        self.w3 = nn.Linear(embed_dim, ffn_dim, bias=bias)  # For SwiGLU-style (optional)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of feed-forward network.
        
        Args:
            x: Input tensor of shape (batch, seq_len, embed_dim)
        
        Returns:
            Output tensor of shape (batch, seq_len, embed_dim)
        """
        # Standard FFN: gelu(linear1(x)) -> linear2
        x = self.w1(x)
        x = F.gelu(x)
        x = self.dropout(x)
        x = self.w2(x)
        return x


class TransformerBlock(nn.Module):
    """
    A single Transformer decoder block with pre-norm architecture.
    """
    
    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        ffn_dim: int,
        dropout: float = 0.1,
        use_rope: bool = True,
        max_seq_len: int = 2048,
    ):
        super().__init__()
        self.attn_norm = nn.LayerNorm(embed_dim)
        self.attn = CausalSelfAttention(embed_dim, num_heads, dropout, use_rope=use_rope, max_seq_len=max_seq_len)
        self.ffn_norm = nn.LayerNorm(embed_dim)
        self.ffn = FeedForward(embed_dim, ffn_dim, dropout)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward pass through transformer block with residual connections.
        
        Args:
            x: Input tensor of shape (batch, seq_len, embed_dim)
            mask: Optional attention mask
        
        Returns:
            Output tensor of shape (batch, seq_len, embed_dim)
        """
        # Pre-norm architecture: norm -> attention -> residual
        x = x + self.attn(self.attn_norm(x), mask)
        x = x + self.dropout(self.ffn(self.ffn_norm(x)))
        return x


class TinyLLM(nn.Module):
    """
    Tiny vLLM-like decoder-only Transformer language model.
    
    Architecture:
    - Token embeddings
    - Optional positional embeddings (if not using RoPE)
    - N Transformer decoder blocks
    - Output layer norm
    - Language modeling head
    """
    
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 512,
        num_layers: int = 6,
        num_heads: int = 8,
        ffn_dim: int = 2048,
        max_seq_len: int = 2048,
        dropout: float = 0.1,
        use_rope: bool = True,
        tie_weights: bool = True,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.max_seq_len = max_seq_len
        self.use_rope = use_rope
        
        # Token embeddings
        self.token_embedding = nn.Embedding(vocab_size, embed_dim)
        
        # Positional embeddings (only if not using RoPE)
        if not use_rope:
            self.pos_embedding = nn.Embedding(max_seq_len, embed_dim)
        else:
            self.pos_embedding = None
        
        # Transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, ffn_dim, dropout, use_rope, max_seq_len)
            for _ in range(num_layers)
        ])
        
        # Output layer norm
        self.ln_f = nn.LayerNorm(embed_dim)
        
        # Language modeling head
        self.lm_head = nn.Linear(embed_dim, vocab_size, bias=False)
        
        # Optionally tie weights (embedding and output projection)
        if tie_weights:
            self.lm_head.weight = self.token_embedding.weight
        
        # Initialize weights
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        """Initialize weights using standard Transformer initialization."""
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            torch.nn.init.zeros_(module.bias)
            torch.nn.init.ones_(module.weight)
    
    def forward(
        self,
        tokens: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Forward pass of the model.
        
        Args:
            tokens: Input token indices of shape (batch, seq_len)
            targets: Optional target token indices for loss computation (batch, seq_len)
            mask: Optional attention mask
        
        Returns:
            If targets provided: (logits, loss) tuple
            Otherwise: logits tensor of shape (batch, seq_len, vocab_size)
        """
        batch_size, seq_len = tokens.shape
        
        # Token embeddings
        x = self.token_embedding(tokens)
        
        # Add positional embeddings (if not using RoPE)
        if not self.use_rope and self.pos_embedding is not None:
            pos = torch.arange(0, seq_len, device=tokens.device).unsqueeze(0)
            x = x + self.pos_embedding(pos)
        
        # Pass through transformer blocks
        for block in self.blocks:
            x = block(x, mask)
        
        # Final layer norm
        x = self.ln_f(x)
        
        # Language modeling head
        logits = self.lm_head(x)
        
        # Compute loss if targets provided
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-1
            )
            return logits, loss
        
        return logits
    
    @torch.no_grad()
    def generate(
        self,
        tokenizer,
        prompt: str,
        max_new_tokens: int = 100,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        top_p: float = 1.0,
        device: str = 'cpu',
    ) -> str:
        """
        Generate text from a prompt using sampling.
        
        Args:
            tokenizer: Tokenizer instance
            prompt: Input text prompt
            max_new_tokens: Maximum number of tokens to generate
            temperature: Sampling temperature (higher = more random)
            top_k: Top-k sampling (None = no limit)
            top_p: Nucleus sampling threshold
            device: Device to run on
        
        Returns:
            Generated text string
        """
        self.eval()
        tokens = tokenizer.encode(prompt)
        tokens = torch.tensor(tokens, dtype=torch.long, device=device).unsqueeze(0)
        
        for _ in range(max_new_tokens):
            # Get logits for current sequence
            logits = self(tokens)
            
            # Get logits for last token
            logits = logits[0, -1, :] / temperature
            
            # Apply top-k filtering
            if top_k is not None:
                indices_to_remove = logits < torch.topk(logits, top_k)[0][..., -1, None]
                logits[indices_to_remove] = float('-inf')
            
            # Apply top-p (nucleus) filtering
            if top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                sorted_indices_to_remove = cumulative_probs > top_p
                sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                sorted_indices_to_remove[..., 0] = 0
                indices_to_remove = sorted_indices_to_remove.scatter(0, sorted_indices, sorted_indices_to_remove)
                logits[indices_to_remove] = float('-inf')
            
            # Sample from logits
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            
            # Append to sequence
            tokens = torch.cat([tokens, next_token.unsqueeze(0)], dim=1)
            
            # Stop if we hit max sequence length
            if tokens.shape[1] >= self.max_seq_len:
                break
        
        # Decode and return
        generated = tokenizer.decode(tokens[0].cpu().tolist())
        return generated


if __name__ == '__main__':
    # Quick sanity check
    print("Testing TinyLLM architecture...")
    
    model = TinyLLM(
        vocab_size=1000,
        embed_dim=128,
        num_layers=2,
        num_heads=4,
        ffn_dim=512,
        max_seq_len=256,
        use_rope=True,
    )
    
    batch_size = 2
    seq_len = 32
    tokens = torch.randint(0, 1000, (batch_size, seq_len))
    targets = torch.randint(0, 1000, (batch_size, seq_len))
    
    logits, loss = model(tokens, targets)
    print(f"Input shape: {tokens.shape}")
    print(f"Logits shape: {logits.shape}")
    print(f"Loss: {loss.item():.4f}")
    print("✓ Model test passed!")


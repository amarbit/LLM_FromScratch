"""
Inference and text generation script for Tiny vLLM.

Supports:
- Top-k sampling
- Top-p (nucleus) sampling
- Temperature control
- Checkpoint loading
"""

import argparse
import torch
from model import TinyLLM
from tokenizer import SimpleTokenizer


def load_model_from_checkpoint(checkpoint_path: str, device: str = 'cpu'):
    """
    Load model from checkpoint.
    
    Args:
        checkpoint_path: Path to checkpoint file
        device: Device to load model on
    
    Returns:
        Model and tokenizer
    """
    print(f"Loading checkpoint from {checkpoint_path}...")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Get model config
    config = checkpoint.get('model_config', {})
    
    # Create model
    model = TinyLLM(
        vocab_size=config.get('vocab_size', 256),
        embed_dim=config.get('embed_dim', 512),
        num_layers=config.get('num_layers', 6),
        num_heads=config.get('num_heads', 8),
        ffn_dim=config.get('ffn_dim', 2048),
        max_seq_len=config.get('max_seq_len', 2048),
        use_rope=config.get('use_rope', True),
    )
    
    # Load weights
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    print("✓ Model loaded successfully")
    
    # Create tokenizer (assume vocab_size from config)
    vocab_size = config.get('vocab_size', 256)
    tokenizer = SimpleTokenizer(vocab_size=vocab_size)
    
    return model, tokenizer


def sample(
    model: TinyLLM,
    tokenizer: SimpleTokenizer,
    prompt: str,
    max_new_tokens: int = 100,
    temperature: float = 1.0,
    top_k: int = None,
    top_p: float = 1.0,
    device: str = 'cpu',
) -> str:
    """
    Generate text using sampling.
    
    Args:
        model: Model instance
        tokenizer: Tokenizer instance
        prompt: Input prompt
        max_new_tokens: Maximum number of tokens to generate
        temperature: Sampling temperature (higher = more random)
        top_k: Top-k sampling (None = no limit)
        top_p: Nucleus sampling threshold
        device: Device to run on
    
    Returns:
        Generated text
    """
    model.eval()
    
    # Encode prompt
    tokens = tokenizer.encode(prompt)
    tokens_tensor = torch.tensor(tokens, dtype=torch.long, device=device).unsqueeze(0)
    
    # Generate tokens
    with torch.no_grad():
        for _ in range(max_new_tokens):
            # Forward pass
            logits = model(tokens_tensor)
            
            # Get logits for last token
            logits = logits[0, -1, :] / temperature
            
            # Apply top-k filtering
            if top_k is not None and top_k > 0:
                if top_k < logits.size(-1):
                    indices_to_remove = logits < torch.topk(logits, top_k)[0][..., -1, None]
                    logits[indices_to_remove] = float('-inf')
            
            # Apply top-p (nucleus) filtering
            if top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
                
                # Remove tokens with cumulative probability above threshold
                sorted_indices_to_remove = cumulative_probs > top_p
                sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                sorted_indices_to_remove[..., 0] = 0
                
                indices_to_remove = sorted_indices_to_remove.scatter(0, sorted_indices, sorted_indices_to_remove)
                logits[indices_to_remove] = float('-inf')
            
            # Sample from logits
            probs = torch.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            
            # Append to sequence
            tokens_tensor = torch.cat([tokens_tensor, next_token.unsqueeze(0)], dim=1)
            
            # Stop if we hit max sequence length
            if tokens_tensor.shape[1] >= model.max_seq_len:
                break
    
    # Decode generated tokens
    all_tokens = tokens_tensor[0].cpu().tolist()
    generated = tokenizer.decode(all_tokens)
    
    return generated


def main():
    parser = argparse.ArgumentParser(description='Generate text with Tiny vLLM')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to checkpoint file')
    parser.add_argument('--prompt', type=str, default='', help='Input prompt')
    parser.add_argument('--max-tokens', type=int, default=100, help='Maximum tokens to generate')
    parser.add_argument('--temperature', type=float, default=1.0, help='Sampling temperature')
    parser.add_argument('--top-k', type=int, default=None, help='Top-k sampling (None = no limit)')
    parser.add_argument('--top-p', type=float, default=1.0, help='Top-p (nucleus) sampling threshold')
    parser.add_argument('--device', type=str, default='auto', help='Device (auto/cpu/cuda)')
    parser.add_argument('--interactive', action='store_true', help='Interactive mode')
    
    args = parser.parse_args()
    
    # Determine device
    if args.device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        device = args.device
    
    print(f"Using device: {device}")
    
    # Load model
    model, tokenizer = load_model_from_checkpoint(args.checkpoint, device)
    
    if args.interactive:
        # Interactive mode
        print("\nEntering interactive mode. Type 'quit' to exit.")
        print("-" * 60)
        
        while True:
            prompt = input("\nPrompt: ")
            if prompt.lower() in ['quit', 'exit', 'q']:
                break
            
            print("\nGenerating...")
            generated = sample(
                model,
                tokenizer,
                prompt,
                max_new_tokens=args.max_tokens,
                temperature=args.temperature,
                top_k=args.top_k,
                top_p=args.top_p,
                device=device,
            )
            
            print(f"\nGenerated:\n{generated}\n")
    else:
        # Single generation
        prompt = args.prompt if args.prompt else "The"
        print(f"\nPrompt: {prompt}")
        print("Generating...")
        
        generated = sample(
            model,
            tokenizer,
            prompt,
            max_new_tokens=args.max_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            device=device,
        )
        
        print(f"\nGenerated:\n{generated}\n")


if __name__ == '__main__':
    main()


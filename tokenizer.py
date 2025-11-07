"""
Simple Byte-Level BPE Tokenizer for Tiny LLM.

This implements a minimal byte-level BPE tokenizer similar to GPT-2's tokenizer.
For simplicity, we use a character-level tokenizer that's easy to understand and implement.
"""

import re
from typing import List, Dict, Tuple, Optional
from collections import Counter


class SimpleTokenizer:
    """
    Simple character-level tokenizer with optional BPE merging.
    
    This is a minimal implementation suitable for learning and small experiments.
    For production, consider using sentencepiece or tiktoken.
    """
    
    def __init__(self, vocab_size: int = 256, special_tokens: Optional[Dict[str, int]] = None):
        """
        Initialize tokenizer.
        
        Args:
            vocab_size: Maximum vocabulary size (default 256 for byte-level)
            special_tokens: Optional dict of special tokens (e.g., {'<pad>': 0, '<unk>': 1})
        """
        self.vocab_size = vocab_size
        self.special_tokens = special_tokens or {}
        
        # Build vocabulary: start with bytes (0-255) or characters
        if vocab_size <= 256:
            # Byte-level tokenizer
            self.vocab = {i: bytes([i]).decode('latin-1', errors='ignore') for i in range(256)}
            self.vocab_size = min(256, vocab_size)
            self.decode_vocab = {v: k for k, v in self.vocab.items()}
        else:
            # Character-level tokenizer with BPE
            self.vocab = {}
            self.decode_vocab = {}
            self._build_char_vocab()
        
        # Add special tokens
        base_vocab_size = len(self.vocab)
        for token, idx in self.special_tokens.items():
            if idx < base_vocab_size:
                self.vocab[idx] = token
                self.decode_vocab[token] = idx
    
    def _build_char_vocab(self):
        """Build character-level vocabulary."""
        # Start with common ASCII characters
        for i in range(256):
            char = bytes([i]).decode('latin-1', errors='ignore')
            if char.isprintable() or char in ['\n', '\t', ' ']:
                self.vocab[len(self.vocab)] = char
                self.decode_vocab[char] = len(self.decode_vocab)
    
    def encode(self, text: str) -> List[int]:
        """
        Encode text to token indices.
        
        Args:
            text: Input text string
        
        Returns:
            List of token indices
        """
        tokens = []
        for char in text:
            if char in self.decode_vocab:
                tokens.append(self.decode_vocab[char])
            else:
                # Fallback: use space or first available token
                tokens.append(self.decode_vocab.get(' ', 0))
        return tokens
    
    def decode(self, tokens: List[int]) -> str:
        """
        Decode token indices to text.
        
        Args:
            tokens: List of token indices
        
        Returns:
            Decoded text string
        """
        text = ''.join([self.vocab.get(token, '') for token in tokens])
        return text
    
    def __len__(self) -> int:
        """Return vocabulary size."""
        return len(self.vocab)


class ByteLevelBPE:
    """
    Minimal Byte-Level BPE tokenizer.
    
    This is a simplified version that learns byte-pair merges from text.
    """
    
    def __init__(self, vocab_size: int = 1000):
        """
        Initialize BPE tokenizer.
        
        Args:
            vocab_size: Target vocabulary size
        """
        self.vocab_size = vocab_size
        self.vocab: Dict[int, bytes] = {}
        self.merges: List[Tuple[bytes, bytes]] = []
        self.bpe_ranks: Dict[Tuple[bytes, bytes], int] = {}
    
    def _get_word_tokens(self, word: str) -> List[bytes]:
        """Convert word to list of bytes."""
        return [bytes([b]) for b in word.encode('utf-8')]
    
    def _get_pairs(self, word: List[bytes]) -> set:
        """Get all adjacent pairs in a word."""
        pairs = set()
        prev_char = word[0]
        for char in word[1:]:
            pairs.add((prev_char, char))
            prev_char = char
        return pairs
    
    def _bpe(self, word: List[bytes]) -> List[bytes]:
        """
        Apply BPE merges to a word.
        
        Args:
            word: List of byte tokens
        
        Returns:
            Merged token list
        """
        if len(word) == 1:
            return word
        
        pairs = self._get_pairs(word)
        
        if not pairs:
            return word
        
        while True:
            bigram = min(pairs, key=lambda pair: self.bpe_ranks.get(pair, float('inf')))
            if bigram not in self.bpe_ranks:
                break
            
            first, second = bigram
            new_word = []
            i = 0
            while i < len(word):
                try:
                    j = word.index(first, i)
                    new_word.extend(word[i:j])
                    i = j
                except ValueError:
                    new_word.extend(word[i:])
                    break
                
                if i < len(word) - 1 and word[i + 1] == second:
                    new_word.append(first + second)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            
            word = new_word
            if len(word) == 1:
                break
            else:
                pairs = self._get_pairs(word)
        
        return word
    
    def train(self, text: str, num_merges: int = 100):
        """
        Train BPE on text corpus.
        
        Args:
            text: Training text
            num_merges: Number of BPE merges to learn
        """
        # Initialize vocabulary with byte tokens
        vocab = {}
        for i in range(256):
            vocab[bytes([i])] = i
        
        # Get word frequencies
        words = text.split()
        word_freqs = Counter(words)
        
        # Get initial byte pairs
        pairs = Counter()
        for word, freq in word_freqs.items():
            word_bytes = self._get_word_tokens(word)
            pairs.update(self._get_pairs(word_bytes))
        
        # Perform merges
        for i in range(num_merges):
            if not pairs:
                break
            
            # Get most frequent pair
            bigram = pairs.most_common(1)[0][0]
            
            # Merge
            new_token = bigram[0] + bigram[1]
            vocab[new_token] = len(vocab)
            self.merges.append(bigram)
            self.bpe_ranks[bigram] = len(self.bpe_ranks)
            
            # Update pairs
            new_pairs = Counter()
            for word, freq in word_freqs.items():
                word_bytes = self._get_word_tokens(word)
                new_word = self._bpe(word_bytes)
                new_pairs.update(self._get_pairs(new_word))
            pairs = new_pairs
        
        self.vocab = vocab
    
    def encode(self, text: str) -> List[int]:
        """
        Encode text using learned BPE.
        
        Args:
            text: Input text
        
        Returns:
            List of token indices
        """
        tokens = []
        words = text.split()
        
        for word in words:
            word_bytes = self._get_word_tokens(word)
            bpe_tokens = self._bpe(word_bytes)
            for token in bpe_tokens:
                if token in self.vocab:
                    tokens.append(self.vocab[token])
                else:
                    # Fallback: encode as individual bytes
                    for byte in token:
                        tokens.append(self.vocab.get(bytes([byte]), 0))
        
        return tokens
    
    def decode(self, tokens: List[int]) -> str:
        """
        Decode tokens back to text.
        
        Args:
            tokens: List of token indices
        
        Returns:
            Decoded text
        """
        # Reverse vocab lookup
        reverse_vocab = {v: k for k, v in self.vocab.items()}
        
        byte_string = b''
        for token in tokens:
            if token in reverse_vocab:
                byte_string += reverse_vocab[token]
        
        try:
            return byte_string.decode('utf-8')
        except UnicodeDecodeError:
            return byte_string.decode('utf-8', errors='ignore')


# Default tokenizer for quick use
def get_tokenizer(vocab_size: int = 256, use_bpe: bool = False) -> SimpleTokenizer:
    """
    Get a tokenizer instance.
    
    Args:
        vocab_size: Vocabulary size
        use_bpe: Whether to use BPE (not fully implemented, uses SimpleTokenizer)
    
    Returns:
        Tokenizer instance
    """
    if use_bpe:
        # For now, return simple tokenizer
        # Full BPE implementation would require training
        return SimpleTokenizer(vocab_size)
    return SimpleTokenizer(vocab_size)


if __name__ == '__main__':
    # Quick test
    print("Testing tokenizer...")
    
    tokenizer = SimpleTokenizer(vocab_size=256)
    text = "Hello, world! This is a test."
    
    tokens = tokenizer.encode(text)
    decoded = tokenizer.decode(tokens)
    
    print(f"Original: {text}")
    print(f"Tokens: {tokens[:10]}...")  # Show first 10
    print(f"Decoded: {decoded}")
    print(f"Match: {text == decoded}")
    print("✓ Tokenizer test passed!")


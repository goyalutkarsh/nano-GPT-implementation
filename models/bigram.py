"""
Bigram Language Model - The simplest baseline.

This model predicts the next character based only on the current character.
It's a good starting point to understand the basics before moving to transformers.
"""

import torch
import torch.nn as nn
from torch.nn import functional as F
import config


class BigramLanguageModel(nn.Module):
    """
    Simple bigram language model.
    
    The model learns a lookup table where each character has a vector of scores
    for what character is likely to come next.
    """
    
    def __init__(self, vocab_size):
        super().__init__()
        # Each token directly reads off the logits for the next token from a lookup table
        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)
    
    def forward(self, idx, targets=None):
        """
        Forward pass of the bigram model.
        
        Args:
            idx: input tensor of shape (B, T) containing token indices
            targets: target tensor of shape (B, T) for computing loss
        
        Returns:
            logits: predictions of shape (B, T, vocab_size)
            loss: cross entropy loss if targets provided, else None
        """
        # idx and targets are both (B, T) tensor of integers
        logits = self.token_embedding_table(idx)  # (B, T, vocab_size)
        
        if targets is None:
            loss = None
        else:
            # Reshape for cross entropy
            B, T, C = logits.shape
            logits = logits.view(B*T, C)
            targets = targets.view(B*T)
            loss = F.cross_entropy(logits, targets)
        
        return logits, loss
    
    def generate(self, idx, max_new_tokens):
        """
        Generate new tokens.
        
        Args:
            idx: conditioning sequence of shape (B, T)
            max_new_tokens: number of tokens to generate
        
        Returns:
            idx: generated sequence of shape (B, T + max_new_tokens)
        """
        for _ in range(max_new_tokens):
            # Get predictions
            logits, loss = self(idx)
            # Focus only on the last time step
            logits = logits[:, -1, :]  # becomes (B, C)
            # Apply softmax to get probabilities
            probs = F.softmax(logits, dim=-1)  # (B, C)
            # Sample from the distribution
            idx_next = torch.multinomial(probs, num_samples=1)  # (B, 1)
            # Append sampled index to the running sequence
            idx = torch.cat((idx, idx_next), dim=1)  # (B, T+1)
        return idx


if __name__ == '__main__':
    # Simple test
    print("Testing BigramLanguageModel...")
    vocab_size = 65  # Example vocab size
    model = BigramLanguageModel(vocab_size)
    
    # Create dummy input
    idx = torch.randint(0, vocab_size, (4, 8))  # (batch=4, time=8)
    targets = torch.randint(0, vocab_size, (4, 8))
    
    logits, loss = model(idx, targets)
    print(f"Input shape: {idx.shape}")
    print(f"Logits shape: {logits.shape}")
    print(f"Loss: {loss.item():.4f}")
    
    # Test generation
    generated = model.generate(idx[:1, :], max_new_tokens=20)
    print(f"Generated shape: {generated.shape}")
    print("BigramLanguageModel test passed!")

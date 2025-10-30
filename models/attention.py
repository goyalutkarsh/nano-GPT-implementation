"""
Self-Attention Mechanisms.

This module contains implementations of:
1. Single Head Self-Attention
2. Multi-Head Attention
3. Causal (masked) Self-Attention for language modeling
"""

import torch
import torch.nn as nn
from torch.nn import functional as F
import config


class Head(nn.Module):
    """
    One head of self-attention.
    
    Self-attention allows each position to attend to all positions in the
    previous layer. For language modeling, we use masked self-attention
    so each position can only attend to earlier positions.
    """
    
    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(config.n_embd, head_size, bias=False)
        self.query = nn.Linear(config.n_embd, head_size, bias=False)
        self.value = nn.Linear(config.n_embd, head_size, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(config.block_size, config.block_size)))
        
        self.dropout = nn.Dropout(config.dropout)
    
    def forward(self, x):
        """
        Forward pass for single attention head.
        
        Args:
            x: input tensor of shape (B, T, C)
        
        Returns:
            out: attention output of shape (B, T, head_size)
        """
        B, T, C = x.shape
        k = self.key(x)   # (B, T, head_size)
        q = self.query(x)  # (B, T, head_size)
        
        # Compute attention scores ("affinities")
        wei = q @ k.transpose(-2, -1) * (k.shape[-1] ** -0.5)  # (B, T, T)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))  # (B, T, T)
        wei = F.softmax(wei, dim=-1)  # (B, T, T)
        wei = self.dropout(wei)
        
        # Perform the weighted aggregation of the values
        v = self.value(x)  # (B, T, head_size)
        out = wei @ v  # (B, T, head_size)
        return out


class MultiHeadAttention(nn.Module):
    """
    Multiple heads of self-attention in parallel.
    
    Multi-head attention allows the model to jointly attend to information
    from different representation subspaces at different positions.
    """
    
    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(config.n_embd, config.n_embd)
        self.dropout = nn.Dropout(config.dropout)
    
    def forward(self, x):
        """
        Forward pass for multi-head attention.
        
        Args:
            x: input tensor of shape (B, T, C)
        
        Returns:
            out: attention output of shape (B, T, C)
        """
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        out = self.dropout(self.proj(out))
        return out


class FeedForward(nn.Module):
    """
    A simple linear layer followed by a non-linearity.
    
    This is the feed-forward network that's applied to each position
    independently and identically in the transformer.
    """
    
    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(config.dropout),
        )
    
    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    """
    Transformer block: communication followed by computation.
    
    A transformer block consists of:
    1. Multi-head self-attention (communication)
    2. Feed-forward network (computation)
    Both with residual connections and layer normalization.
    """
    
    def __init__(self, n_embd, n_head):
        super().__init__()
        head_size = n_embd // n_head
        self.sa = MultiHeadAttention(n_head, head_size)
        self.ffwd = FeedForward(n_embd)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)
    
    def forward(self, x):
        """
        Forward pass through transformer block.
        
        Uses residual connections (x + ...) and layer normalization.
        
        Args:
            x: input tensor of shape (B, T, C)
        
        Returns:
            out: output tensor of shape (B, T, C)
        """
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x


if __name__ == '__main__':
    # Simple test
    print("Testing attention modules...")
    
    # Test Head
    head = Head(head_size=16)
    x = torch.randn(2, config.block_size, config.n_embd)
    out = head(x)
    print(f"Head input shape: {x.shape}, output shape: {out.shape}")
    
    # Test MultiHeadAttention
    mha = MultiHeadAttention(num_heads=4, head_size=config.n_embd // 4)
    out = mha(x)
    print(f"MultiHeadAttention input shape: {x.shape}, output shape: {out.shape}")
    
    # Test Block
    block = Block(config.n_embd, config.n_head)
    out = block(x)
    print(f"Block input shape: {x.shape}, output shape: {out.shape}")
    
    print("Attention modules test passed!")

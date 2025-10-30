"""
Full GPT (Generative Pre-trained Transformer) Model.

This brings together all the components:
- Token embeddings
- Position embeddings
- Transformer blocks (attention + feedforward)
- Language modeling head
"""

import torch
import torch.nn as nn
from torch.nn import functional as F
import config
from models.attention import Block


class GPTLanguageModel(nn.Module):
    """
    Full GPT language model.
    
    This model consists of:
    1. Token embeddings
    2. Position embeddings
    3. Stack of transformer blocks
    4. Final layer normalization
    5. Language modeling head
    """
    
    def __init__(self, vocab_size):
        super().__init__()
        # Each token directly reads off the logits for the next token from a lookup table
        self.token_embedding_table = nn.Embedding(vocab_size, config.n_embd)
        self.position_embedding_table = nn.Embedding(config.block_size, config.n_embd)
        self.blocks = nn.Sequential(*[Block(config.n_embd, n_head=config.n_head) for _ in range(config.n_layer)])
        self.ln_f = nn.LayerNorm(config.n_embd)  # Final layer norm
        self.lm_head = nn.Linear(config.n_embd, vocab_size)
        
        # Better init, following GPT-2 paper
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        """Initialize weights using normal distribution."""
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
    
    def forward(self, idx, targets=None):
        """
        Forward pass of the GPT model.
        
        Args:
            idx: input tensor of shape (B, T) containing token indices
            targets: target tensor of shape (B, T) for computing loss
        
        Returns:
            logits: predictions of shape (B, T, vocab_size)
            loss: cross entropy loss if targets provided, else None
        """
        B, T = idx.shape
        
        # idx and targets are both (B, T) tensor of integers
        tok_emb = self.token_embedding_table(idx)  # (B, T, C)
        pos_emb = self.position_embedding_table(torch.arange(T, device=config.device))  # (T, C)
        x = tok_emb + pos_emb  # (B, T, C)
        x = self.blocks(x)  # (B, T, C)
        x = self.ln_f(x)  # (B, T, C)
        logits = self.lm_head(x)  # (B, T, vocab_size)
        
        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B*T, C)
            targets = targets.view(B*T)
            loss = F.cross_entropy(logits, targets)
        
        return logits, loss
    
    def generate(self, idx, max_new_tokens):
        """
        Generate new tokens autoregressively.
        
        Args:
            idx: conditioning sequence of shape (B, T)
            max_new_tokens: number of tokens to generate
        
        Returns:
            idx: generated sequence of shape (B, T + max_new_tokens)
        """
        for _ in range(max_new_tokens):
            # Crop idx to the last block_size tokens
            idx_cond = idx[:, -config.block_size:]
            # Get predictions
            logits, loss = self(idx_cond)
            # Focus only on the last time step
            logits = logits[:, -1, :]  # becomes (B, C)
            # Apply softmax to get probabilities
            probs = F.softmax(logits, dim=-1)  # (B, C)
            # Sample from the distribution
            idx_next = torch.multinomial(probs, num_samples=1)  # (B, 1)
            # Append sampled index to the running sequence
            idx = torch.cat((idx, idx_next), dim=1)  # (B, T+1)
        return idx


def count_parameters(model):
    """Count the number of trainable parameters in the model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == '__main__':
    # Simple test
    print("Testing GPTLanguageModel...")
    vocab_size = 65  # Example vocab size
    model = GPTLanguageModel(vocab_size)
    
    print(f"Model has {count_parameters(model):,} trainable parameters")
    
    # Create dummy input
    idx = torch.randint(0, vocab_size, (4, config.block_size))  # (batch=4, time=block_size)
    targets = torch.randint(0, vocab_size, (4, config.block_size))
    
    logits, loss = model(idx, targets)
    print(f"Input shape: {idx.shape}")
    print(f"Logits shape: {logits.shape}")
    print(f"Loss: {loss.item():.4f}")
    
    # Test generation
    generated = model.generate(idx[:1, :10], max_new_tokens=20)
    print(f"Generated shape: {generated.shape}")
    print("GPTLanguageModel test passed!")

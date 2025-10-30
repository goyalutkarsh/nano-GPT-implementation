"""
Utility functions for data loading, processing, and other helpers.
"""

import os
import torch
import requests
from tqdm import tqdm
import config


def download_shakespeare_data():
    """Download the Shakespeare dataset if it doesn't exist."""
    os.makedirs('data', exist_ok=True)
    data_path = config.data_path
    
    if os.path.exists(data_path):
        print(f"Dataset already exists at {data_path}")
        return
    
    print("Downloading Shakespeare dataset...")
    url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
    
    response = requests.get(url)
    response.raise_for_status()
    
    with open(data_path, 'w', encoding='utf-8') as f:
        f.write(response.text)
    
    print(f"Dataset downloaded successfully to {data_path}")


def load_data():
    """Load and prepare the Shakespeare dataset."""
    # Download if needed
    if not os.path.exists(config.data_path):
        download_shakespeare_data()
    
    # Read the data
    with open(config.data_path, 'r', encoding='utf-8') as f:
        text = f.read()
    
    print(f"Length of dataset in characters: {len(text):,}")
    
    # Get all unique characters
    chars = sorted(list(set(text)))
    vocab_size = len(chars)
    print(f"Vocabulary size: {vocab_size}")
    print(f"Unique characters: {''.join(chars)}")
    
    return text, chars, vocab_size


def create_mappings(chars):
    """Create character to index and index to character mappings."""
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}
    return stoi, itos


def encode(text, stoi):
    """Encode text to list of integers."""
    return [stoi[ch] for ch in text]


def decode(encoded, itos):
    """Decode list of integers to text."""
    return ''.join([itos[i] for i in encoded])


def get_batch(split, train_data, val_data):
    """
    Generate a small batch of data of inputs x and targets y.
    
    Args:
        split: 'train' or 'val'
        train_data: training dataset tensor
        val_data: validation dataset tensor
    
    Returns:
        x: input tensor of shape (batch_size, block_size)
        y: target tensor of shape (batch_size, block_size)
    """
    data = train_data if split == 'train' else val_data
    ix = torch.randint(len(data) - config.block_size, (config.batch_size,))
    x = torch.stack([data[i:i+config.block_size] for i in ix])
    y = torch.stack([data[i+1:i+config.block_size+1] for i in ix])
    x, y = x.to(config.device), y.to(config.device)
    return x, y


@torch.no_grad()
def estimate_loss(model, train_data, val_data):
    """
    Estimate loss on train and val sets.
    
    Args:
        model: the model to evaluate
        train_data: training dataset tensor
        val_data: validation dataset tensor
    
    Returns:
        Dictionary with 'train' and 'val' losses
    """
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(config.eval_iters)
        for k in range(config.eval_iters):
            X, Y = get_batch(split, train_data, val_data)
            logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out


def save_checkpoint(model, optimizer, iteration, loss, filepath):
    """Save model checkpoint."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    torch.save({
        'iteration': iteration,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
    }, filepath)
    print(f"Checkpoint saved: {filepath}")


def load_checkpoint(model, optimizer, filepath):
    """Load model checkpoint."""
    checkpoint = torch.load(filepath, map_location=config.device)
    model.load_state_dict(checkpoint['model_state_dict'])
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    return checkpoint['iteration'], checkpoint['loss']


if __name__ == '__main__':
    # Allow running this file directly to download data
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--download-data', action='store_true', help='Download Shakespeare dataset')
    args = parser.parse_args()
    
    if args.download_data:
        download_shakespeare_data()

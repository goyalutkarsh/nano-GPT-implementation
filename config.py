"""
Configuration file for NanoGPT implementation.
Contains all hyperparameters and settings.
"""

import torch

# Training hyperparameters
batch_size = 64  # How many independent sequences to process in parallel
block_size = 256  # Maximum context length for predictions
max_iters = 5000  # Number of training iterations
eval_interval = 500  # How often to evaluate on validation set
learning_rate = 3e-4  # Learning rate for Adam optimizer
eval_iters = 200  # Number of iterations to average for evaluation

# Model hyperparameters
n_embd = 384  # Embedding dimension
n_head = 6  # Number of attention heads
n_layer = 6  # Number of transformer blocks
dropout = 0.2  # Dropout rate

# Device configuration
device = 'cuda' if torch.cuda.is_available() else 'cpu'

# Data parameters
data_path = 'data/shakespeare.txt'
train_split = 0.9  # 90% train, 10% validation

# Generation parameters
max_new_tokens = 500  # Maximum number of tokens to generate
temperature = 1.0  # Sampling temperature (higher = more random)
top_k = None  # Top-k sampling (None = no top-k)

# Checkpoint settings
checkpoint_dir = 'checkpoints'
save_interval = 1000  # Save checkpoint every N iterations

# Logging
log_interval = 100  # Print training stats every N iterations

# Seed for reproducibility
seed = 1337

print(f"Using device: {device}")
if device == 'cuda':
    print(f"GPU: {torch.cuda.get_device_name(0)}")

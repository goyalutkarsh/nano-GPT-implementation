"""
Training script for NanoGPT.

This script handles:
1. Data loading and preprocessing
2. Model initialization
3. Training loop with periodic evaluation
4. Checkpoint saving
5. Loss logging
"""

import torch
import os
import argparse
from models.gpt import GPTLanguageModel, count_parameters
from models.bigram import BigramLanguageModel
import utils
import config


def train(model_type='gpt'):
    """
    Main training function.
    
    Args:
        model_type: 'bigram' or 'gpt' - which model to train
    """
    # Set random seed for reproducibility
    torch.manual_seed(config.seed)
    
    # Load data
    print("Loading data...")
    text, chars, vocab_size = utils.load_data()
    stoi, itos = utils.create_mappings(chars)
    
    # Encode the entire dataset
    data = torch.tensor(utils.encode(text, stoi), dtype=torch.long)
    
    # Split into train and validation
    n = int(config.train_split * len(data))
    train_data = data[:n]
    val_data = data[n:]
    
    print(f"Train data size: {len(train_data):,} tokens")
    print(f"Val data size: {len(val_data):,} tokens")
    
    # Initialize model
    print(f"\nInitializing {model_type.upper()} model...")
    if model_type == 'bigram':
        model = BigramLanguageModel(vocab_size)
    else:  # gpt
        model = GPTLanguageModel(vocab_size)
    
    model = model.to(config.device)
    print(f"Model has {count_parameters(model):,} trainable parameters")
    
    # Create optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    
    # Training loop
    print(f"\nStarting training for {config.max_iters} iterations...")
    print(f"Batch size: {config.batch_size}, Block size: {config.block_size}")
    print(f"Device: {config.device}\n")
    
    for iter in range(config.max_iters):
        
        # Every eval_interval, evaluate the loss on train and val sets
        if iter % config.eval_interval == 0 or iter == config.max_iters - 1:
            losses = utils.estimate_loss(model, train_data, val_data)
            print(f"Step {iter:5d}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")
            
            # Save checkpoint
            if iter > 0 and iter % config.save_interval == 0:
                checkpoint_path = f"{config.checkpoint_dir}/model_iter_{iter}.pt"
                utils.save_checkpoint(model, optimizer, iter, losses['val'], checkpoint_path)
        
        # Sample a batch of data
        xb, yb = utils.get_batch('train', train_data, val_data)
        
        # Evaluate the loss
        logits, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        
        # Log progress
        if iter % config.log_interval == 0:
            print(f"Step {iter:5d}: loss {loss.item():.4f}")
    
    # Save final checkpoint
    final_checkpoint_path = f"{config.checkpoint_dir}/model_final.pt"
    losses = utils.estimate_loss(model, train_data, val_data)
    utils.save_checkpoint(model, optimizer, config.max_iters, losses['val'], final_checkpoint_path)
    
    print("\n" + "="*50)
    print("Training complete!")
    print(f"Final train loss: {losses['train']:.4f}")
    print(f"Final val loss: {losses['val']:.4f}")
    print("="*50)
    
    # Generate a sample
    print("\nGenerating sample text...")
    context = torch.zeros((1, 1), dtype=torch.long, device=config.device)
    generated_ids = model.generate(context, max_new_tokens=500)
    generated_text = utils.decode(generated_ids[0].tolist(), itos)
    print("\nSample generated text:")
    print("-" * 50)
    print(generated_text)
    print("-" * 50)
    
    return model, stoi, itos


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train NanoGPT model')
    parser.add_argument('--model', type=str, default='gpt', choices=['bigram', 'gpt'],
                        help='Model type to train (default: gpt)')
    parser.add_argument('--batch-size', type=int, default=None,
                        help='Batch size (default: from config)')
    parser.add_argument('--max-iters', type=int, default=None,
                        help='Maximum iterations (default: from config)')
    parser.add_argument('--learning-rate', type=float, default=None,
                        help='Learning rate (default: from config)')
    
    args = parser.parse_args()
    
    # Override config if arguments provided
    if args.batch_size is not None:
        config.batch_size = args.batch_size
    if args.max_iters is not None:
        config.max_iters = args.max_iters
    if args.learning_rate is not None:
        config.learning_rate = args.learning_rate
    
    # Train the model
    train(model_type=args.model)

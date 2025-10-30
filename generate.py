"""
Text generation script for NanoGPT.

This script loads a trained model and generates text.
"""

import torch
import argparse
from models.gpt import GPTLanguageModel
from models.bigram import BigramLanguageModel
import utils
import config


def generate_text(checkpoint_path, prompt="", max_tokens=500, model_type='gpt'):
    """
    Generate text using a trained model.
    
    Args:
        checkpoint_path: Path to model checkpoint
        prompt: Optional text prompt to start generation
        max_tokens: Maximum number of tokens to generate
        model_type: 'bigram' or 'gpt'
    
    Returns:
        generated_text: Generated text string
    """
    # Load data to get vocab
    print("Loading vocabulary...")
    text, chars, vocab_size = utils.load_data()
    stoi, itos = utils.create_mappings(chars)
    
    # Initialize model
    print(f"Initializing {model_type.upper()} model...")
    if model_type == 'bigram':
        model = BigramLanguageModel(vocab_size)
    else:  # gpt
        model = GPTLanguageModel(vocab_size)
    
    model = model.to(config.device)
    
    # Load checkpoint
    print(f"Loading checkpoint from {checkpoint_path}...")
    utils.load_checkpoint(model, None, checkpoint_path)
    model.eval()
    
    # Prepare context
    if prompt:
        print(f"Using prompt: '{prompt}'")
        context = torch.tensor([utils.encode(prompt, stoi)], dtype=torch.long, device=config.device)
    else:
        # Start with a newline token (or first token in vocab)
        context = torch.zeros((1, 1), dtype=torch.long, device=config.device)
    
    # Generate
    print(f"\nGenerating {max_tokens} tokens...")
    with torch.no_grad():
        generated_ids = model.generate(context, max_new_tokens=max_tokens)
    
    # Decode
    generated_text = utils.decode(generated_ids[0].tolist(), itos)
    
    return generated_text


def interactive_generation(checkpoint_path, model_type='gpt'):
    """
    Interactive text generation mode.
    
    Args:
        checkpoint_path: Path to model checkpoint
        model_type: 'bigram' or 'gpt'
    """
    # Load data and model once
    text, chars, vocab_size = utils.load_data()
    stoi, itos = utils.create_mappings(chars)
    
    if model_type == 'bigram':
        model = BigramLanguageModel(vocab_size)
    else:
        model = GPTLanguageModel(vocab_size)
    
    model = model.to(config.device)
    utils.load_checkpoint(model, None, checkpoint_path)
    model.eval()
    
    print("\n" + "="*60)
    print("Interactive Text Generation Mode")
    print("="*60)
    print("Commands:")
    print("  - Type a prompt and press Enter to generate")
    print("  - Type 'quit' or 'exit' to exit")
    print("  - Type 'random' for random generation")
    print("="*60 + "\n")
    
    while True:
        try:
            user_input = input("\nEnter prompt (or command): ").strip()
            
            if user_input.lower() in ['quit', 'exit']:
                print("Goodbye!")
                break
            
            if user_input.lower() == 'random' or user_input == '':
                context = torch.zeros((1, 1), dtype=torch.long, device=config.device)
                print("\nGenerating random text...")
            else:
                try:
                    context = torch.tensor([utils.encode(user_input, stoi)], 
                                          dtype=torch.long, device=config.device)
                    print(f"\nGenerating from prompt: '{user_input}'")
                except KeyError as e:
                    print(f"Error: Character '{e.args[0]}' not in vocabulary. Try a different prompt.")
                    continue
            
            # Generate
            with torch.no_grad():
                generated_ids = model.generate(context, max_new_tokens=config.max_new_tokens)
            
            generated_text = utils.decode(generated_ids[0].tolist(), itos)
            
            print("\n" + "-"*60)
            print(generated_text)
            print("-"*60)
            
        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Generate text with trained NanoGPT model')
    parser.add_argument('--checkpoint', type=str, default='checkpoints/model_final.pt',
                        help='Path to model checkpoint')
    parser.add_argument('--model', type=str, default='gpt', choices=['bigram', 'gpt'],
                        help='Model type (default: gpt)')
    parser.add_argument('--prompt', type=str, default='',
                        help='Text prompt to start generation')
    parser.add_argument('--max-tokens', type=int, default=500,
                        help='Maximum tokens to generate')
    parser.add_argument('--interactive', action='store_true',
                        help='Run in interactive mode')
    
    args = parser.parse_args()
    
    if args.interactive:
        interactive_generation(args.checkpoint, model_type=args.model)
    else:
        generated = generate_text(
            args.checkpoint, 
            prompt=args.prompt, 
            max_tokens=args.max_tokens,
            model_type=args.model
        )
        print("\n" + "="*60)
        print("Generated Text:")
        print("="*60)
        print(generated)
        print("="*60)

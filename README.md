# NanoGPT Implementation

A from-scratch implementation of a GPT (Generative Pre-trained Transformer) model, following Andrej Karpathy's excellent tutorial.

## 📚 Reference

This implementation is based on [Andrej Karpathy's "Let's build GPT" video](https://youtu.be/kCc8FmEb1nY).

## 🎯 Project Goals

- Understand transformer architecture from first principles
- Implement self-attention mechanisms
- Build a character-level language model
- Train on Shakespeare text dataset
- Generate text in Shakespeare's style

## 🏗️ Project Structure

```
nanogpt-implementation/
├── data/                   # Dataset directory
│   └── shakespeare.txt     # Training data
├── models/                 # Model implementations
│   ├── bigram.py          # Simple bigram baseline model
│   ├── attention.py       # Self-attention implementation
│   └── gpt.py             # Full GPT model
├── train.py               # Training script
├── generate.py            # Text generation script
├── config.py              # Hyperparameters and configuration
├── utils.py               # Helper functions
├── requirements.txt       # Python dependencies
└── README.md             # This file
```

## 🚀 Getting Started

### Prerequisites

- Python 3.8+
- PyTorch 2.0+
- CUDA (optional, for GPU acceleration)

### Installation

1. Clone the repository:
```bash
git clone <your-repo-url>
cd nanogpt-implementation
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Download the dataset:
```bash
python utils.py --download-data
```

### Usage

#### Training

```bash
# Train the model
python train.py

# Train with custom config
python train.py --batch-size 64 --max-iters 10000
```

#### Generation

```bash
# Generate text
python generate.py --checkpoint checkpoints/model_best.pt

# Generate with custom prompt
python generate.py --prompt "To be or not to be" --max-tokens 500
```

## 📖 Learning Path

This project is organized to follow a learning progression:

1. **Bigram Model** - Simple baseline to understand the basics
2. **Self-Attention** - Core mechanism of transformers
3. **Multi-Head Attention** - Parallel attention mechanisms
4. **Transformer Block** - Complete transformer architecture
5. **Full GPT** - Putting it all together
6. **Training** - Optimization and training loop
7. **Generation** - Sampling strategies

## 🔧 Configuration

Key hyperparameters can be adjusted in `config.py`:

- `batch_size`: Number of sequences per batch
- `block_size`: Maximum context length
- `n_embd`: Embedding dimension
- `n_head`: Number of attention heads
- `n_layer`: Number of transformer blocks
- `dropout`: Dropout rate
- `learning_rate`: Adam learning rate

## 📊 Results

Results and training metrics will be logged here as we progress through the implementation.

## 🤝 Contributing

This is a personal learning project, but suggestions and improvements are welcome!

## 📝 License

MIT License - Feel free to use this code for learning purposes.

## 🙏 Acknowledgments

- Andrej Karpathy for the amazing tutorial
- The PyTorch team for the excellent framework
- The transformer paper "Attention Is All You Need"

## 📚 Additional Resources

- [Attention Is All You Need (Original Paper)](https://arxiv.org/abs/1706.03762)
- [The Illustrated Transformer](http://jalammar.github.io/illustrated-transformer/)
- [Andrej Karpathy's Neural Networks Course](https://karpathy.ai/zero-to-hero.html)

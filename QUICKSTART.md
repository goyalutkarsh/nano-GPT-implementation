# Quick Start Guide

This guide will help you get started with your NanoGPT implementation project.

## 📋 Prerequisites

Before you begin, make sure you have:
- Python 3.8 or higher installed
- Git installed
- (Optional) A CUDA-capable GPU for faster training

## 🚀 Setup Steps

### 1. Create GitHub Repository

1. Go to [GitHub](https://github.com) and log in
2. Click the "+" icon in the top right → "New repository"
3. Repository name: `nanogpt-implementation`
4. Description: "Building GPT from scratch following Andrej Karpathy's tutorial"
5. Choose Public or Private
6. **Do NOT** initialize with README, .gitignore, or license (we already have these)
7. Click "Create repository"

### 2. Initialize Local Repository

Open your terminal and navigate to the project directory:

```bash
cd /path/to/nanogpt-implementation

# Initialize git repository
git init

# Add all files
git add .

# Make initial commit
git commit -m "Initial commit: NanoGPT project setup"

# Add your GitHub repository as remote (replace USERNAME with your GitHub username)
git remote add origin https://github.com/USERNAME/nanogpt-implementation.git

# Push to GitHub
git branch -M main
git push -u origin main
```

### 3. Set Up Python Environment

It's recommended to use a virtual environment:

```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# On macOS/Linux:
source venv/bin/activate
# On Windows:
venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 4. Download the Dataset

```bash
python utils.py --download-data
```

This will download the Shakespeare text dataset to the `data/` directory.

## 🎓 Learning Path

Follow this progression to understand each component:

### Phase 1: Understanding the Basics (Bigram Model)

**Goal**: Understand the simplest language model

```bash
# Test the bigram model
python models/bigram.py

# Train the bigram model
python train.py --model bigram --max-iters 1000
```

**What to learn**:
- How embeddings work
- Basic forward pass
- Loss calculation
- Text generation

### Phase 2: Self-Attention Mechanism

**Goal**: Understand the core of transformers

```bash
# Test attention modules
python models/attention.py
```

**What to learn**:
- Query, Key, Value matrices
- Attention scores calculation
- Masked attention for language modeling
- Multi-head attention

### Phase 3: Full GPT Model

**Goal**: Put it all together

```bash
# Test the GPT model
python models/gpt.py
```

**What to learn**:
- Position embeddings
- Transformer blocks
- Layer normalization
- Residual connections

### Phase 4: Training

**Goal**: Train your model on Shakespeare

```bash
# Start with a quick test run
python train.py --max-iters 500

# Full training
python train.py --max-iters 5000
```

**Monitor**:
- Training loss going down
- Validation loss behavior
- Overfitting indicators

### Phase 5: Generation

**Goal**: Generate Shakespeare-like text

```bash
# Generate text from trained model
python generate.py --checkpoint checkpoints/model_final.pt

# Interactive mode
python generate.py --checkpoint checkpoints/model_final.pt --interactive

# With a custom prompt
python generate.py --prompt "To be or not to be" --max-tokens 300
```

## 📊 Expected Results

After training for 5000 iterations:
- Training loss: ~1.5-2.0
- Validation loss: ~1.8-2.2
- Generated text should resemble Shakespeare's style (though not perfect)

## 🐛 Troubleshooting

### Out of Memory Errors

If you run out of memory:
```bash
# Reduce batch size in config.py
batch_size = 32  # or even 16

# Or reduce model size
n_embd = 256
n_layer = 4
```

### Slow Training

If training is very slow:
- Make sure PyTorch is using GPU (check output of `config.py`)
- Reduce `eval_iters` in config.py
- Reduce `max_iters` for testing

### Import Errors

Make sure you're running from the project root directory:
```bash
cd /path/to/nanogpt-implementation
python train.py
```

## 📚 Next Steps

Once you have the basic model working:

1. **Experiment with hyperparameters**:
   - Try different `n_embd`, `n_head`, `n_layer` values
   - Adjust learning rate
   - Change dropout rate

2. **Add features**:
   - Learning rate scheduling
   - Better sampling strategies (top-k, nucleus)
   - Model checkpoint loading during training
   - TensorBoard logging

3. **Try different datasets**:
   - Use a different text corpus
   - Try word-level tokenization instead of character-level

4. **Optimize**:
   - Implement Flash Attention
   - Use mixed precision training
   - Profile and optimize bottlenecks

## 💡 Tips

- **Start small**: Begin with the bigram model to understand the basics
- **Visualize**: Print shapes and intermediate values to understand data flow
- **Experiment**: Try changing hyperparameters and see what happens
- **Read the video**: Pause and understand each section before moving on
- **Be patient**: Training takes time, start with small `max_iters` for testing

## 🆘 Getting Help

If you get stuck:
1. Check the error message carefully
2. Review the corresponding section in the video
3. Test individual components (run the test code in each module)
4. Double-check your configuration in `config.py`

## 🎯 Success Criteria

You'll know you're on the right track when:
- ✅ All modules pass their tests
- ✅ Training loss decreases consistently
- ✅ Validation loss is close to training loss (no severe overfitting)
- ✅ Generated text has proper structure (words, punctuation)
- ✅ Generated text resembles Shakespeare's style

Good luck with your implementation! 🚀

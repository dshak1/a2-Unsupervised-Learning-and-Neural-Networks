# Assignment 2: Machine Learning Fundamentals

This repository contains implementations of K-Means clustering and MLP neural networks for learning machine learning concepts.

## 📁 Files Overview

### K-Means Clustering Files

#### `Q-kmeans.py` ⭐ **START HERE**
- **Main K-Means implementation** with detailed educational comments
- Loads Iris dataset and performs clustering
- Includes comprehensive explanations of your original mistakes
- Side-by-side visualization: clustering results vs. ground truth
- **Run this first** to understand K-Means basics

**Usage:**
```bash
source venv/bin/activate
python Q-kmeans.py
```

#### `kmeans_experiments.py`
- Automated experiment runner for comprehensive analysis
- Tests different K values (2, 3, 4)
- Tests different iteration counts (5, 10, 20)
- Tests different feature combinations
- Saves plots as PNG files for your report

**Usage:**
```bash
python kmeans_experiments.py
```

#### `LEARNING_SUMMARY.md`
- **Complete learning guide** with all mistakes explained
- Side-by-side comparison: what was wrong vs. what's correct
- Key concepts, takeaways, and best practices
- **Read this to understand what you learned!**

### MLP Neural Network Files

#### `Q-mlp.ipynb`
- Jupyter notebook for Multi-Layer Perceptron (MLP)
- Reference implementation for MNIST digit classification
- Shows proper usage of TensorFlow/Keras for neural networks
- Use as reference, but this is NOT part of K-Means task

### Documentation

#### `README.md` (this file)
- Overview of all files and how to use them

---

## 🎯 Assignment Checklist

### K-Means Clustering
- [x] Fix incorrect imports and imports
- [x] Load Iris dataset correctly
- [x] Implement K-Means clustering
- [x] Create visualization comparing clusters to ground truth
- [x] Add educational comments explaining mistakes
- [ ] Run experiments with different K values
- [ ] Save plots for your report
- [ ] Write analysis comparing K=2, K=3, K=4

### MLP Neural Network
- [ ] Complete hyperparameter experiments
- [ ] Test different learning rates
- [ ] Test different epoch counts
- [ ] Test different layer architectures
- [ ] Save training plots
- [ ] Write analysis report

---

## 🚀 Quick Start Guide

### 1. Environment Setup
```bash
# Navigate to project directory
cd /Users/diarshakimov/Downloads/a2-code

# Activate virtual environment
source venv/bin/activate

# Install required packages (if not already installed)
pip install scikit-learn matplotlib numpy
```

### 2. Run K-Means Assignment
```bash
# Basic implementation with educational comments
python Q-kmeans.py

# Comprehensive experiments
python kmeans_experiments.py
```

### 3. Run MLP Assignment (Jupyter Notebook)
```bash
# Launch Jupyter
jupyter notebook Q-mlp.ipynb

# Or if using Colab, upload the notebook
```

---

## 📊 Understanding the Plots

### K-Means Visualization

When you run `Q-kmeans.py`, you'll see TWO side-by-side plots:

**Left Plot - K-Means Results:**
- Points colored by cluster assignment (Cluster 0, 1, 2, ...)
- Red X marks show cluster centers (centroids)
- Shows how K-Means grouped the data WITHOUT knowing true labels

**Right Plot - Ground Truth:**
- Points colored by actual species (setosa, versicolor, virginica)
- Shows how flowers are actually categorized
- Compare with left plot to evaluate clustering quality!

---

## 🧪 Experiment Parameters

### K-Means Parameters
```python
NUM_CLUSTERS = 2    # Try: 2, 3, 4
MAX_ITER = 5        # Try: 5, 10, 20
FEATURE_X_INDEX = 2 # Try: 0, 1, 2, 3
FEATURE_Y_INDEX = 3 # Try: 0, 1, 2, 3
```

### MLP Parameters
```python
learning_rate = 0.01      # Try: 0.1, 0.01, 0.001
num_epochs = 5            # Try: 5, 10, 50, 100
hidden_layers = [128]     # Try: [128], [256], [128, 128], [256, 256]
```

---

## 📚 Learning Resources

### Key Concepts to Understand

**K-Means:**
- Unsupervised learning (no labels needed)
- Clustering vs. classification
- Choosing K value
- Iteration convergence
- Feature selection importance

**MLP:**
- Supervised learning
- Neural network architecture
- Backpropagation
- Training/validation/test split
- Overfitting vs. underfitting

### Common Mistakes (Now Fixed!)
1. ❌ Wrong libraries: TensorFlow for K-Means
2. ❌ Wrong dataset loading method
3. ❌ Trying to use neural network code for clustering
4. ❌ Wrong visualization types
5. ❌ Syntax errors and typos

---

## 💡 Tips for Success

### For K-Means:
1. **Compare different K values** - Which matches ground truth best?
2. **Analyze feature pairs** - Petal features cluster better than sepal
3. **Check inertia** - Lower is better (within-cluster variance)
4. **Visual inspection** - Plots reveal quality better than numbers

### For MLP:
1. **Start simple** - One hidden layer, small learning rate
2. **Watch for overfitting** - Large gap between train/val accuracy
3. **Experiment systematically** - Change one parameter at a time
4. **Save plots** - Document each experiment's results

---

## 📝 Report Guidelines

### K-Means Analysis Should Include:
- [ ] Comparison of K=2, K=3, K=4 results
- [ ] Best feature combination for clustering
- [ ] Analysis of how well clusters match species
- [ ] Visualizations for each configuration
- [ ] Discussion of inertia values

### MLP Analysis Should Include:
- [ ] Learning rate impact on training
- [ ] Epoch count vs. convergence
- [ ] Architecture depth vs. performance
- [ ] Overfitting analysis (train vs. validation)
- [ ] Best configuration with justification

---

## 🔍 File Structure
```
a2-code/
├── Q-kmeans.py                 # Main K-Means implementation ⭐
├── kmeans_experiments.py       # Automated experiments
├── Q-mlp.ipynb                 # MLP reference notebook
├── LEARNING_SUMMARY.md         # Educational guide ⭐
├── README.md                   # This file
├── a2.pdf                      # Assignment instructions
├── venv/                       # Virtual environment
└── [Generated plots]           # PNG files from experiments
```

---

## ❓ Troubleshooting

### Import Errors
```bash
# Make sure you're in the virtual environment
source venv/bin/activate

# Install missing packages
pip install scikit-learn matplotlib numpy tensorflow keras
```

### Plot Not Showing
```python
# Add this at the end if using non-interactive environments
plt.savefig('output.png')  # Saves plot to file
```

### Out of Memory
- Reduce epoch count
- Use smaller batch sizes
- Simplify architecture

---

## 🎓 What You Learned

1. **K-Means ≠ Neural Networks** - Different algorithms for different tasks
2. **Library Selection** - Know which tools are for which problems
3. **Visualization** - Critical for understanding clustering quality
4. **Parameter Tuning** - Systematic experimentation is key
5. **Ground Truth Comparison** - Essential for evaluation

---

## ✨ Next Steps

1. ✅ Read `LEARNING_SUMMARY.md` to understand your mistakes
2. ✅ Run `Q-kmeans.py` to see working K-Means
3. ✅ Run `kmeans_experiments.py` for comprehensive analysis
4. ✅ Complete MLP experiments in notebook
5. ✅ Write your analysis report
6. ✅ Submit all plots and findings

---

**Good luck with your assignment! 🚀**

Remember: Understanding WHY code works is more important than just making it work!



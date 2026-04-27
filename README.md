# 🧠 Neural Network From Scratch (Python & NumPy)

A mini Deep Learning framework built entirely from scratch using only `numpy`. No PyTorch, no TensorFlow.

This project implements the underlying mathematics of Neural Networks, including the Forward Pass, Loss Functions, Backpropagation, and Gradient Descent.

## 📁 Project Structure

```
neural-network-from-scratch/
├── results/               # Generated decision boundary and loss plots
├── src/
│   ├── layers.py          # Linear/Dense layer (matrix multiplication & gradients)
│   ├── activations.py     # ReLU & Sigmoid (forward and backward implementations)
│   ├── losses.py          # Binary Cross-Entropy Loss
│   ├── network.py         # Sequential Network container
│   └── optimizers.py      # Stochastic Gradient Descent (SGD)
├── tests/
│   └── test_math.py       # Numerical Gradient Checking to verify backprop math
├── run_demo.py            # Train on a 2D non-linear dataset (make_moons)
├── requirements.txt
└── README.md
```

## ⚙️ Setup

```bash
git clone https://github.com/Yasir-Alazmi/neural-network-from-scratch.git
cd neural-network-from-scratch
python -m venv venv

# Windows
venv\Scripts\activate

# macOS/Linux
source venv/bin/activate

pip install -r requirements.txt
```

## 🚀 Usage

### Run the Demo (Train & Visualize)
We test our custom network on a classic non-linear dataset (the "Moons" dataset).
```bash
python run_demo.py
```
This will train the network for 1,500 epochs and generate three images in the `results/` folder:
1. `before_training.png` - The random initial state of the network.
2. `after_training.png` - The learned non-linear decision boundary.
3. `loss_curve.png` - Showing the network minimizing the error over time.

### Run the Unit Tests (Numerical Gradient Checking)
Deep learning relies on flawless calculus. We use numerical gradient checking to prove our hand-coded derivatives match mathematical reality.
```bash
pytest tests/ -v
```

## 🧠 What I Learned
- **Backpropagation**: Implemented the Chain Rule in code to propagate error gradients from the output layer back to the input layer.
- **Matrix Calculus**: Handled shapes and transpositions (`X.T @ dL/dY`) to calculate weight gradients efficiently.
- **Activation Functions**: Implemented ReLU (to solve vanishing gradients and add non-linearity) and Sigmoid (for probability outputs).
- **Numerical Validation**: Used numerical approximation (`f(x+h) - f(x-h) / 2h`) to rigorously test analytical gradient implementations.

---
**Author**: Yasir Al-Azmi

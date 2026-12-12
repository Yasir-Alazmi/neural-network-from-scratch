# 🧠 Neural Network From Scratch (Python & NumPy)

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://python.org)
[![NumPy](https://img.shields.io/badge/NumPy-1.24%2B-013243?logo=numpy&logoColor=white)](https://numpy.org)
[![CI](https://github.com/Yasir-Alazmi/neural-network-from-scratch/actions/workflows/ci.yml/badge.svg)](https://github.com/Yasir-Alazmi/neural-network-from-scratch/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A mini Deep Learning framework built entirely from scratch using only **Python & NumPy** — no PyTorch, no TensorFlow, no autograd shortcuts.

This project implements the foundational mathematics of deep learning from first principles: matrix calculus, the forward pass, binary cross-entropy loss, backpropagation via the chain rule, and numerical gradient verification.

---

## 🔬 Mathematical Foundations Implemented

### 1. Fully Connected Dense Layer (Forward & Backward)
* **Forward Pass:**
  $$\mathbf{Z} = \mathbf{X}\mathbf{W} + \mathbf{b}$$
* **Backward Pass (Chain Rule):**
  $$\frac{\partial \mathcal{L}}{\partial \mathbf{W}} = \mathbf{X}^T \frac{\partial \mathcal{L}}{\partial \mathbf{Z}}, \quad \frac{\partial \mathcal{L}}{\partial \mathbf{b}} = \sum \frac{\partial \mathcal{L}}{\partial \mathbf{Z}}, \quad \frac{\partial \mathcal{L}}{\partial \mathbf{X}} = \frac{\partial \mathcal{L}}{\partial \mathbf{Z}} \mathbf{W}^T$$

### 2. Activation Functions
* **ReLU:**
  $$f(x) = \max(0, x), \quad f'(x) = \mathbb{I}(x > 0)$$
* **Sigmoid:**
  $$\sigma(x) = \frac{1}{1 + e^{-x}}, \quad \sigma'(x) = \sigma(x)(1 - \sigma(x))$$

### 3. Binary Cross-Entropy Loss
$$\mathcal{L}(y, \hat{y}) = -\frac{1}{N} \sum_{i=1}^N \Big(y_i \log(\hat{y}_i + \epsilon) + (1 - y_i)\log(1 - \hat{y}_i + \epsilon)\Big)$$

### 4. Numerical Gradient Checking
A unit test checks the dense layer's backward pass by comparing its analytical weight gradients with the finite-difference approximation:
$$f'(x) \approx \frac{f(x + h) - f(x - h)}{2h}, \quad \text{with } h = 10^{-5}$$
The test (`tests/test_math.py`) requires the two to agree within an absolute tolerance of $10^{-4}$. ReLU and Sigmoid are checked against hand-computed values, and the loss against its expected size and gradient sign.

---

## 📁 Project Structure

```
neural-network-from-scratch/
├── .github/workflows/ci.yml   # Automated GitHub Actions test pipeline
├── results/                   # Generated decision boundary and loss plots
├── src/
│   ├── activations.py         # ReLU & Sigmoid (forward and backward implementations)
│   ├── layers.py              # Linear/Dense layer (matrix multiplication & gradients)
│   ├── losses.py              # Binary Cross-Entropy Loss
│   ├── network.py             # Sequential Network container
│   ├── optimizers.py          # Stochastic Gradient Descent (SGD)
│   └── train.py               # Training loop with epoch progress logging
├── tests/
│   └── test_math.py           # Numerical gradient checking against finite differences
├── run_demo.py                # Train on non-linear dataset (make_moons) & generate plots
├── requirements.txt
└── README.md
```

---

## ⚙️ Quickstart

```bash
# 1. Clone repository
git clone https://github.com/Yasir-Alazmi/neural-network-from-scratch.git
cd neural-network-from-scratch

# 2. Install minimal dependencies (numpy, matplotlib, scikit-learn, pytest)
pip install -r requirements.txt

# 3. Run mathematical gradient verification
pytest tests/ -v

# 4. Train network on 2D non-linear classification
python run_demo.py
```

---

## 📊 Visual Results

`python run_demo.py` trains a 2 → 16 → 16 → 1 network on 300 points of the non-linear "Moons" dataset for 1,500 epochs. The plots below come from one run. The weights are not seeded, so the numbers change slightly between runs.

| Before training | After training |
|---|---|
| ![Random decision boundary at initialization](results/before_training.png) | ![Learned non-linear decision boundary](results/after_training.png) |

![Training loss over 1,500 epochs](results/loss_curve.png)

In this run the loss fell from 0.73 to 0.07 and training accuracy rose from 52% to 98%. These are training-set numbers: the demo has no held-out test set.

---

## 📄 License
This project is open-source under the [MIT License](LICENSE).

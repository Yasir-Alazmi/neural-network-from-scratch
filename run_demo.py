"""
run_demo.py
-----------
Let's see our hand-coded Neural Network in action!

We will generate a "Moon" dataset. It's a 2D dataset consisting of two 
interleaving half circles. A linear model CANNOT solve this, proving 
that our non-linear activations (ReLU) and multi-layer setup actually work.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons

from src.network import NeuralNetwork
from src.layers import Linear
from src.activations import ReLU, Sigmoid
from src.train import train_network

# Create results folder
os.makedirs("results", exist_ok=True)


def plot_decision_boundary(network, X, y, title="Decision Boundary"):
    """
    Plots the dataset and the decision boundary learned by the network.
    """
    # Set min and max values and give it some padding
    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
    h = 0.02 # step size in the mesh

    # Generate a grid of points with distance h between them
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))
    
    # Predict the function value for the whole grid
    grid_points = np.c_[xx.ravel(), yy.ravel()]
    predictions = network.forward(grid_points)
    Z = (predictions > 0.5).astype(int)
    Z = Z.reshape(xx.shape)

    # Plot the contour and training examples
    plt.figure(figsize=(10, 8))
    plt.contourf(xx, yy, Z, cmap=plt.cm.Spectral, alpha=0.3)
    plt.scatter(X[:, 0], X[:, 1], c=y.flatten(), cmap=plt.cm.Spectral, edgecolors='k')
    plt.title(title)
    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    plt.savefig(f"results/{title.replace(' ', '_').lower()}.png")
    print(f"Saved plot to results/{title.replace(' ', '_').lower()}.png")


def main():
    # 1. Generate Dataset (Non-linear!)
    # 300 samples, a little bit of noise to make it realistic
    X, y = make_moons(n_samples=300, noise=0.15, random_state=42)
    y = y.reshape(-1, 1) # reshape from (300,) to (300, 1)

    # 2. Build our Neural Network!
    # Input -> [Hidden Layer 1] -> ReLU -> [Hidden Layer 2] -> ReLU -> [Output Layer] -> Sigmoid
    nn = NeuralNetwork()
    
    # Input is 2D (x, y coordinates). Let's expand to 16 neurons
    nn.add(Linear(2, 16))
    nn.add(ReLU())
    
    # Another hidden layer: 16 -> 16
    nn.add(Linear(16, 16))
    nn.add(ReLU())
    
    # Output layer: 16 -> 1 (Binary classification, so 1 output neuron)
    nn.add(Linear(16, 1))
    # Sigmoid squashes the output between 0 and 1
    nn.add(Sigmoid())

    # Plot initial random boundary before training
    plot_decision_boundary(nn, X, y, title="Before Training")

    # 3. Train the network!
    # A low learning rate is safer for this complex architecture
    history = train_network(nn, X, y, epochs=1500, learning_rate=0.05, print_every=250)

    # Plot boundary after training
    plot_decision_boundary(nn, X, y, title="After Training")

    # Plot Loss Curve
    plt.figure(figsize=(10, 6))
    plt.plot(history['loss'], label='Binary Cross Entropy Loss')
    plt.title("Training Loss Curve")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.savefig("results/loss_curve.png")
    print("Saved plot to results/loss_curve.png")


if __name__ == "__main__":
    main()

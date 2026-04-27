"""
layers.py
---------
Contains the Linear (Dense) Layer implementation.

A linear layer connects every neuron from the previous layer to every 
neuron in the current layer using Weights (W) and Biases (b).
Math: Y = X @ W + b
"""

import numpy as np


class Linear:
    """
    Fully Connected / Dense Layer.
    """
    def __init__(self, input_size: int, output_size: int):
        """
        Initialize weights and biases.
        We use random initialization for weights to break symmetry,
        scaled down to keep initial values small.
        Biases are initialized to zeros.
        """
        # Weights matrix (input_size x output_size)
        # Using a standard small random initialization trick
        self.weights = np.random.randn(input_size, output_size) * np.sqrt(2.0 / input_size)
        
        # Bias vector (1 x output_size)
        self.biases = np.zeros((1, output_size))

        # We will store gradients here during the backward pass
        self.grad_weights = np.zeros_like(self.weights)
        self.grad_biases = np.zeros_like(self.biases)

        # Cache inputs for backprop
        self.inputs = None

    def forward(self, inputs: np.ndarray) -> np.ndarray:
        """
        Forward pass.
        Math: Output = Inputs @ Weights + Biases
        """
        self.inputs = inputs
        # Matrix multiplication (@) of inputs and weights, plus biases
        return np.dot(inputs, self.weights) + self.biases

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        """
        Backward pass.
        Given the gradient from the next layer (grad_output), calculate:
        1. Gradient with respect to this layer's inputs (to pass back to previous layer)
        2. Gradient with respect to this layer's weights (for optimization)
        3. Gradient with respect to this layer's biases (for optimization)
        """
        # Gradient of the inputs (passed to the previous layer)
        # Math: dL/dX = dL/dY @ W.T
        grad_input = np.dot(grad_output, self.weights.T)

        # Gradient of the weights (how much each weight contributed to the error)
        # Math: dL/dW = X.T @ dL/dY
        self.grad_weights = np.dot(self.inputs.T, grad_output)

        # Gradient of the biases (summing over the batch dimension)
        # Math: dL/db = sum(dL/dY, axis=0)
        self.grad_biases = np.sum(grad_output, axis=0, keepdims=True)

        return grad_input

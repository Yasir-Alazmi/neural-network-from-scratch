"""
activations.py
--------------
Activation functions introduce non-linearity into the network. 
Without them, a neural network, no matter how deep, would just be 
one giant linear regression model.

Every activation function class must implement:
  1. forward(inputs) -> applying the mathematical function
  2. backward(grad_output) -> applying the derivative for backpropagation
"""

import numpy as np


class ReLU:
    """
    Rectified Linear Unit (ReLU)
    Math: f(x) = max(0, x)
    Derivative: f'(x) = 1 if x > 0 else 0
    
    ReLU is the most common activation function for hidden layers because
    it helps solve the "vanishing gradient" problem and is very fast to compute.
    """
    def __init__(self):
        self.inputs = None

    def forward(self, inputs: np.ndarray) -> np.ndarray:
        # Cache the inputs for the backward pass
        self.inputs = inputs
        # ReLU: return x if x > 0, else 0
        return np.maximum(0, inputs)

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        # The derivative of ReLU is 1 for x > 0, and 0 for x <= 0.
        # Chain rule: grad_input = grad_output * derivative
        grad_input = grad_output.copy()
        grad_input[self.inputs <= 0] = 0
        return grad_input


class Sigmoid:
    """
    Sigmoid Activation
    Math: f(x) = 1 / (1 + e^-x)
    Derivative: f'(x) = f(x) * (1 - f(x))
    
    Sigmoid squashes outputs to a [0, 1] range, making it perfect for 
    the final output layer in binary classification tasks.
    """
    def __init__(self):
        self.output = None

    def forward(self, inputs: np.ndarray) -> np.ndarray:
        # np.clip prevents overflow errors if inputs are too large/small
        inputs_clipped = np.clip(inputs, -500, 500)
        self.output = 1.0 / (1.0 + np.exp(-inputs_clipped))
        return self.output

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        # Derivative of Sigmoid is: output * (1 - output)
        sigmoid_derivative = self.output * (1.0 - self.output)
        return grad_output * sigmoid_derivative

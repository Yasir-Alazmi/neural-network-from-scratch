"""
network.py
----------
The NeuralNetwork class acts as a container for our layers.
It strings them together to manage the forward and backward passes.
"""

from typing import List
import numpy as np


class NeuralNetwork:
    """
    A Sequential Neural Network model.
    Holds a list of layers/activations.
    """
    def __init__(self):
        self.layers = []

    def add(self, layer):
        """
        Add a layer or activation function to the network.
        """
        self.layers.append(layer)

    def forward(self, X: np.ndarray) -> np.ndarray:
        """
        Pass the input X sequentially through all layers.
        """
        output = X
        for layer in self.layers:
            output = layer.forward(output)
        return output

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        """
        Pass the error gradient backwards through all layers in reverse order.
        This updates the internal gradients (grad_weights, grad_biases) of the 
        Linear layers.
        """
        grad = grad_output
        for layer in reversed(self.layers):
            grad = layer.backward(grad)
        return grad

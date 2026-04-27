"""
optimizers.py
-------------
The Optimizer is responsible for updating the model's weights and biases
using the gradients calculated during backpropagation.
"""

from src.network import NeuralNetwork


class SGD:
    """
    Stochastic Gradient Descent (SGD)
    
    Formula:
    Weight_new = Weight_old - (LearningRate * Gradient)
    """
    def __init__(self, lr: float = 0.01):
        self.lr = lr

    def step(self, network: NeuralNetwork):
        """
        Iterate through all layers in the network.
        If a layer has weights and biases (like our Linear layer),
        update them using their gradients.
        """
        for layer in network.layers:
            if hasattr(layer, 'weights') and hasattr(layer, 'biases'):
                # Move opposite to the gradient to minimize loss
                layer.weights -= self.lr * layer.grad_weights
                layer.biases -= self.lr * layer.grad_biases

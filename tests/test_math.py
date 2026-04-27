"""
test_math.py
------------
Unit tests to verify that our hand-coded backpropagation gradients 
perfectly match the mathematical reality.

We do this using "Numerical Gradient Checking".
Math definition of a derivative: f'(x) = lim(h->0) [f(x + h) - f(x - h)] / 2h
We can compute this numerically with a tiny `h` and compare it to 
our backprop output. If they match, our backprop is bug-free!
"""

import numpy as np
import pytest

from src.layers import Linear
from src.activations import ReLU, Sigmoid
from src.losses import BinaryCrossEntropy

# Small epsilon for numerical gradient calculation
EPSILON = 1e-5
# Tolerance for comparing numerical vs analytical gradients
TOLERANCE = 1e-4


def test_relu_forward_backward():
    relu = ReLU()
    x = np.array([[-2.0, 0.0, 2.0]])
    
    # Forward pass
    out = relu.forward(x)
    assert np.array_equal(out, [[0.0, 0.0, 2.0]])
    
    # Backward pass (assuming incoming gradient is 1.0 for all)
    grad_out = np.ones_like(x)
    grad_in = relu.backward(grad_out)
    assert np.array_equal(grad_in, [[0.0, 0.0, 1.0]])


def test_sigmoid_forward_backward():
    sig = Sigmoid()
    x = np.array([[0.0]])
    
    # Forward: sigmoid(0) = 0.5
    out = sig.forward(x)
    assert np.allclose(out, [[0.5]])
    
    # Backward: derivative of sigmoid(0) is 0.5 * (1 - 0.5) = 0.25
    grad_out = np.ones_like(x)
    grad_in = sig.backward(grad_out)
    assert np.allclose(grad_in, [[0.25]])


def test_linear_gradients():
    """
    This is the most critical test. We use numerical gradient checking 
    to ensure our matrix math in Linear.backward() is correct.
    """
    np.random.seed(42)
    # 2 samples, 3 input features -> 2 output features
    x = np.random.randn(2, 3) 
    layer = Linear(3, 2)
    
    # We need a scalar function to compute numerical gradients.
    # Let's just sum all outputs to get a single number.
    def compute_sum_forward(layer_copy, inputs):
        return np.sum(layer_copy.forward(inputs))
    
    # 1. Get our Analytical Gradients (from backprop)
    out = layer.forward(x)
    # Since our "loss" is just the sum, the incoming gradient is exactly 1 for all outputs
    grad_out = np.ones_like(out)
    _ = layer.backward(grad_out)
    
    analytical_grad_weights = layer.grad_weights.copy()
    
    # 2. Get Numerical Gradients for Weights
    numerical_grad_weights = np.zeros_like(layer.weights)
    
    # Iterate through every single weight parameter
    for i in range(layer.weights.shape[0]):
        for j in range(layer.weights.shape[1]):
            # Save original weight
            original_w = layer.weights[i, j]
            
            # f(x + h)
            layer.weights[i, j] = original_w + EPSILON
            plus_loss = compute_sum_forward(layer, x)
            
            # f(x - h)
            layer.weights[i, j] = original_w - EPSILON
            minus_loss = compute_sum_forward(layer, x)
            
            # Restore original weight!
            layer.weights[i, j] = original_w
            
            # [f(x+h) - f(x-h)] / 2h
            numerical_grad_weights[i, j] = (plus_loss - minus_loss) / (2 * EPSILON)
            
    # 3. Compare them! They should be almost perfectly identical.
    assert np.allclose(analytical_grad_weights, numerical_grad_weights, atol=TOLERANCE)


def test_bce_loss():
    bce = BinaryCrossEntropy()
    predictions = np.array([[0.9], [0.1]])
    targets = np.array([[1.0], [0.0]])
    
    # If we are highly confident and correct, loss should be very small
    loss = bce.forward(predictions, targets)
    assert loss < 0.15
    
    # Gradient should push predictions closer to targets
    grad = bce.backward()
    # first pred was 0.9 (target 1.0) -> grad should be negative (pushing pred up)
    assert grad[0][0] < 0 
    # second pred was 0.1 (target 0.0) -> grad should be positive (pushing pred down)
    assert grad[1][0] > 0

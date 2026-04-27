"""
losses.py
---------
The Loss Function calculates the "error" of the network.
It takes the predictions and the true labels, and outputs a single number 
(how wrong we are). 
It also provides the initial gradient to start backpropagation.
"""

import numpy as np


class BinaryCrossEntropy:
    """
    Binary Cross Entropy (BCE) Loss
    Math: L = - 1/N * sum(y * log(p) + (1-y) * log(1-p))
    
    Used for binary classification (predicting 0 or 1).
    Heavily penalizes confident but wrong predictions.
    """
    def __init__(self):
        self.predictions = None
        self.targets = None

    def forward(self, predictions: np.ndarray, targets: np.ndarray) -> float:
        """
        Calculates the mean loss over a batch.
        """
        # Clip predictions to prevent taking log(0) which is undefined
        predictions = np.clip(predictions, 1e-7, 1 - 1e-7)
        self.predictions = predictions
        self.targets = targets
        
        # BCE Formula
        loss = - (targets * np.log(predictions) + (1.0 - targets) * np.log(1.0 - predictions))
        return np.mean(loss)

    def backward(self) -> np.ndarray:
        """
        Derivative of BCE Loss with respect to predictions.
        Math: dL/dp = (p - y) / (p * (1 - p))
        Returns the initial gradient to be passed to the network's last layer.
        """
        N = self.targets.shape[0]
        # Calculate gradient and divide by N to get the mean gradient across the batch
        grad_output = ((self.predictions - self.targets) / 
                       (self.predictions * (1.0 - self.predictions)))
        return grad_output / N

"""
train.py
--------
The training loop ties everything together:
1. Forward pass
2. Calculate Loss
3. Backward pass (calculate gradients)
4. Optimizer step (update weights)
"""

import numpy as np
from src.network import NeuralNetwork
from src.losses import BinaryCrossEntropy
from src.optimizers import SGD

def train_network(
    network: NeuralNetwork, 
    X_train: np.ndarray, 
    y_train: np.ndarray, 
    epochs: int = 1000, 
    learning_rate: float = 0.1,
    print_every: int = 100
):
    """
    Runs the full training loop over the dataset.
    """
    loss_fn = BinaryCrossEntropy()
    optimizer = SGD(lr=learning_rate)
    
    history = {'loss': []}

    print(f"--- Starting Training ({epochs} epochs, LR={learning_rate}) ---")
    for epoch in range(epochs):
        # 1. Forward Pass
        predictions = network.forward(X_train)
        
        # 2. Calculate Loss
        loss = loss_fn.forward(predictions, y_train)
        history['loss'].append(loss)
        
        # 3. Backward Pass
        # Get the initial gradient from the loss function
        grad_loss = loss_fn.backward()
        # Pass it backwards through the network
        network.backward(grad_loss)
        
        # 4. Update Weights
        optimizer.step(network)
        
        if epoch % print_every == 0 or epoch == epochs - 1:
            # Calculate accuracy for monitoring
            # Output is probability; > 0.5 is class 1, else class 0
            pred_classes = (predictions > 0.5).astype(int)
            accuracy = np.mean(pred_classes == y_train) * 100
            
            print(f"Epoch {epoch:4d} | Loss: {loss:.4f} | Accuracy: {accuracy:.2f}%")
            
    print("--- Training Complete ---")
    return history

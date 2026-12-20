import numpy as np
from .activations import ACTIVATIONS

class Layer:

    def __init__(self, input_size, output_size, activation, rng=None):
        rng = rng or np.random.default_rng()
        self.W = rng.standard_normal((input_size, output_size)) * np.sqrt(2.0 / input_size)
        self.z = None
        self.b = np.zeros((1, output_size))
        self.x = None      
        self.dW = None      
        self.db = None      
        self.act_name = activation
        self.act, self.act_deriv = ACTIVATIONS[activation]

    def forward(self, x: np.ndarray) -> np.ndarray:
        self.x = x
        self.z = x @ self.W + self.b
        return self.act(self.z)

    def backward(self, grad_out: np.ndarray) -> np.ndarray:
        delta = grad_out * self.act_deriv(self.z)
        self.dW = self.x.T @ delta
        self.db = np.sum(delta, axis=0, keepdims=True)
        return delta @ self.W.T
    
    def update(self, learning_rate: float) -> None:
        self.W -= learning_rate * self.dW
        self.b -= learning_rate * self.db
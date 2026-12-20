import numpy as np


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


def sigmoid_deriv(z):
    s = sigmoid(z)
    return s * (1.0 - s)


def relu(z):
    return np.maximum(0.0, z)


def relu_deriv(z):
    return (z > 0).astype(float)


def tanh(z):
    return np.tanh(z)


def tanh_deriv(z):
    return 1.0 - np.tanh(z) ** 2


def linear(z):
    return z


def linear_deriv(z):
    return np.ones_like(z)


ACTIVATIONS = {
    "sigmoid": (sigmoid, sigmoid_deriv),
    "relu": (relu, relu_deriv),
    "tanh": (tanh, tanh_deriv),
    "linear": (linear, linear_deriv),
}
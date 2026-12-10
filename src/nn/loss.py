import numpy as np

EPS = 1e-12


def mse(y_pred, y_true):
    return np.mean((y_pred - y_true) ** 2)


def mse_grad(y_pred, y_true):
    return 2.0 * (y_pred - y_true) / y_true.size


def bce(y_pred, y_true):
    p = np.clip(y_pred, EPS, 1.0 - EPS)
    return -np.mean(y_true * np.log(p) + (1.0 - y_true) * np.log(1.0 - p))


def bce_grad(y_pred, y_true):
    p = np.clip(y_pred, EPS, 1.0 - EPS)
    return (p - y_true) / (p * (1.0 - p)) / y_true.size


LOSSES = {
    "mse": (mse, mse_grad),
    "bce": (bce, bce_grad),
}
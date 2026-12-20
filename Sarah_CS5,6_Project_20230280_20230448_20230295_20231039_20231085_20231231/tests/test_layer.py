import numpy as np
import pytest
from src.nn.layer import Layer


def numeric_grad(f, arr, h=1e-5):
    grad = np.zeros_like(arr)
    it = np.nditer(arr, flags=["multi_index"])
    for _ in it:
        i = it.multi_index
        orig = arr[i]
        arr[i] = orig + h
        f_plus = f()
        arr[i] = orig - h
        f_minus = f()
        arr[i] = orig
        grad[i] = (f_plus - f_minus) / (2 * h)
    return grad


def check_layer(activation, x):
    G = np.random.randn(x.shape[0], 2)
    layer = Layer(x.shape[1], 2, activation)
    loss = lambda: np.sum(layer.forward(x) * G)

    layer.forward(x)
    dx_analytic = layer.backward(G)

    dW_num = numeric_grad(loss, layer.W)
    db_num = numeric_grad(loss, layer.b)
    dx_num = numeric_grad(loss, x)

    assert np.max(np.abs(layer.dW - dW_num)) < 1e-6, f"dW mismatch for {activation}"
    assert np.max(np.abs(layer.db - db_num)) < 1e-6, f"db mismatch for {activation}"
    assert np.max(np.abs(dx_analytic - dx_num)) < 1e-6, f"dx mismatch for {activation}"


@pytest.mark.parametrize("activation", ["sigmoid", "tanh", "linear"])
def test_smooth_activations(activation):
    check_layer(activation, np.random.randn(4, 3))

def test_relu():
    check_layer("relu", np.random.uniform(0.5, 2.0, (4, 3)))
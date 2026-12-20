import numpy as np
from src.nn.network import Network
from src.nn.layer import Layer
from src.nn.config import Config


def test_xor():
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
    y = np.array([[0], [1], [1], [0]], dtype=float)

    net = Network(seed=0)
    net.add_layer(2, 4, "sigmoid")
    net.add_layer(4, 1, "sigmoid")

    net.train(X, y, Config(learning_rate=0.5, epochs=5000, batch_size=4, seed=0))
    print(net.predict(X).round(3))

    pred = net.predict(X)
    assert np.all((pred > 0.5) == (y > 0.5)), f"XOR not learned:\n{pred}"


def test_save_load(tmp_path):
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
    y = np.array([[0], [1], [1], [0]], dtype=float)

    net = Network(seed=0)
    net.add_layer(2, 4, "sigmoid")
    net.add_layer(4, 1, "sigmoid")
    net.train(X, y, Config(learning_rate=0.5, epochs=100, batch_size=4, seed=0), verbose=False)

    path = tmp_path / "model.json"
    net.save(path)
    loaded = Network.load(path)

    assert np.allclose(net.predict(X), loaded.predict(X))
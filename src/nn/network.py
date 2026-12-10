import json
import numpy as np
from .config import Config
from .layer import Layer
from .loss import LOSSES
from .metrics import accuracy


class Network:
    def __init__(self, seed=None):
        self.layers = []
        self.rng = np.random.default_rng(seed)  

    def add_layer(self, n_in, n_out, activation):
        self.layers.append(Layer(n_in, n_out, activation, rng=self.rng))

    def forward(self, X):
        for layer in self.layers:
            X = layer.forward(X)
        return X

    def backward(self, grad):
        for layer in reversed(self.layers):
            grad = layer.backward(grad)

    def train(self, X, y, config: Config, verbose=True):
        X = np.asarray(X, dtype=float)
        n = X.shape[0]
        y = np.asarray(y, dtype=float).reshape(n, -1)
        loss_fn, loss_grad = LOSSES[config.loss]
        rng = np.random.default_rng(config.seed) 

        for epoch in range(config.epochs):
            order = rng.permutation(n) if config.shuffle else np.arange(n)
            for start in range(0, n, config.batch_size):
                idx = order[start:start + config.batch_size]
                pred = self.forward(X[idx])
                self.backward(loss_grad(pred, y[idx]))
                for layer in self.layers:
                    layer.update(config.learning_rate)

            loss = loss_fn(self.forward(X), y)
            if verbose and epoch % 10 == 0:
                print(f"Epoch {epoch}, Loss: {loss:.6f}")

        return float(loss)

    def predict(self, X):
        return self.forward(np.asarray(X, dtype=float))

    def evaluate(self, X, y, loss="mse", classification=False):
        y = np.asarray(y, dtype=float)
        pred = self.predict(X)
        loss_fn, _ = LOSSES[loss]
        results = {"loss": float(loss_fn(pred, y))}
        if classification:
            results["accuracy"] = accuracy(pred, y)
        return results

    def save(self, path):
        state = {
            "format_version": 1,
            "layers": [
                {
                    "n_in": layer.W.shape[0],
                    "n_out": layer.W.shape[1],
                    "activation": layer.act_name,
                    "W": layer.W.tolist(),
                    "b": layer.b.tolist(),
                }
                for layer in self.layers
            ],
        }
        with open(path, "w") as f:
            json.dump(state, f)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            state = json.load(f)
        net = cls()
        for s in state["layers"]:
            layer = Layer(s["n_in"], s["n_out"], s["activation"])
            layer.W = np.array(s["W"], dtype=float)
            layer.b = np.array(s["b"], dtype=float)
            net.layers.append(layer)
        return net
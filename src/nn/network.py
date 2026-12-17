import json
from pathlib import Path
import numpy as np
from .config import Config
from .layer import Layer
from .loss import LOSSES
from .metrics import CLASSIFICATION_METRICS, METRICS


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
        """Run forward pass on input samples, reshaping 1D inputs when needed."""
        X_arr = np.asarray(X, dtype=float)
        if X_arr.ndim == 1:
            if self.layers and self.layers[0].W.shape[0] == 1:
                X_arr = X_arr.reshape(-1, 1)
            else:
                X_arr = X_arr.reshape(1, -1)
        return self.forward(X_arr)

    def predict_classes(self, X, threshold=0.5):
        """Return 1D integer class predictions for binary or multi-class outputs."""
        pred = self.predict(X)
        if pred.shape[1] == 1:
            return (pred.ravel() >= threshold).astype(int)
        return pred.argmax(axis=1)

    def evaluate(self, X, y, loss="mse", classification=False, metrics=None, threshold=0.5):
        """Evaluate network loss and requested classification or regression metrics."""
        pred = self.predict(X)
        y_arr = np.asarray(y, dtype=float)
        if y_arr.ndim == 1 and pred.shape[1] == 1:
            y_arr = y_arr.reshape(-1, 1)

        loss_fn, _ = LOSSES[loss]
        results = {"loss": float(loss_fn(pred, y_arr))}

        if metrics is None:
            metric_names = list(CLASSIFICATION_METRICS) if classification else []
        else:
            metric_names = list(metrics)

        for name in metric_names:
            if name not in METRICS:
                raise ValueError(f"Unknown metric: {name}")
            metric_fn = METRICS[name]
            if name in CLASSIFICATION_METRICS:
                results[name] = metric_fn(pred, y_arr, threshold=threshold)
            else:
                results[name] = metric_fn(pred, y_arr)

        return results

    def save(self, path):
        """Serialize network architecture and weights to a versioned JSON file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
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
        with open(path, "w", encoding="utf-8") as f:
            json.dump(state, f)

    @classmethod
    def load(cls, path):
        """Load and validate a serialized network from a JSON file."""
        with open(Path(path), encoding="utf-8") as f:
            state = json.load(f)

        version = state.get("format_version")
        if version != 1:
            raise ValueError(f"Unsupported model format version: {version}")
        if "layers" not in state or not isinstance(state["layers"], list):
            raise ValueError("Invalid model file: missing 'layers' list")

        net = cls()
        for s in state["layers"]:
            n_in, n_out = s["n_in"], s["n_out"]
            layer = Layer(n_in, n_out, s["activation"])
            W = np.array(s["W"], dtype=float)
            b = np.array(s["b"], dtype=float)
            if W.shape != (n_in, n_out) or b.shape != (1, n_out):
                raise ValueError(
                    f"Layer weight/bias shape mismatch: got W={W.shape}, b={b.shape}, "
                    f"expected W={(n_in, n_out)}, b={(1, n_out)}"
                )
            layer.W = W
            layer.b = b
            net.layers.append(layer)
        return net
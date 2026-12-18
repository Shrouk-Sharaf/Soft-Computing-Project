import numpy as np

from src.dataset.data import load_pima
from src.nn.network import Network
from src.nn.config import Config
from src.integration import run_fuzzy_nn

METRICS = ["accuracy", "precision", "recall", "f1"]


def run_baseline(hidden=(16, 8), lr=0.05, epochs=200, batch_size=32, seed=42, verbose=False):
    """Plain NN: 8 min-max scaled raw features, everything else identical to run_fuzzy_nn."""
    Xtr, Xte, ytr, yte = load_pima()
    mn, mx = Xtr.min(axis=0), Xtr.max(axis=0)          # scaling fitted on training data only
    Str, Ste = (Xtr - mn) / (mx - mn), (Xte - mn) / (mx - mn)

    net = Network(seed=seed)
    sizes = [Str.shape[1], *hidden]                   
    for n_in, n_out in zip(sizes[:-1], sizes[1:]):
        net.add_layer(n_in, n_out, "relu")
    net.add_layer(sizes[-1], 1, "sigmoid")

    cfg = Config(learning_rate=lr, epochs=epochs, batch_size=batch_size,
                 loss="bce", shuffle=True, seed=seed)
    net.train(Str, ytr, cfg, verbose=verbose)
    return net.evaluate(Ste, yte, loss="bce", classification=True)


if __name__ == "__main__":
    seeds = [1, 2, 3, 4, 5]
    base = [run_baseline(seed=s) for s in seeds]
    fuzzy = [run_fuzzy_nn(seed=s)[0] for s in seeds]

    mean = lambda runs, m: float(np.mean([r[m] for r in runs]))
    std = lambda runs, m: float(np.std([r[m] for r in runs]))

    print(f"Results over seeds {seeds} (mean +- std)")
    print(f"{'Model':12s}" + "".join(f"{m:>16s}" for m in METRICS))
    for name, runs in [("Plain NN", base), ("Fuzzy-NN", fuzzy)]:
        print(f"{name:12s}" + "".join(f"{mean(runs, m):10.3f}+-{std(runs, m):.3f}" for m in METRICS))
import numpy as np
from src.dataset.data import load_pima
from src.Fuzzy.fuzzy import FuzzyLayer
from src.nn.network import Network
from src.nn.config import Config


def run_fuzzy_nn(hidden=(16, 8), lr=0.05, epochs=200, batch_size=32, seed=42, verbose=False):
    Xtr, Xte, ytr, yte = load_pima()

    fuzzy = FuzzyLayer().fit(Xtr)                    
    Ftr = fuzzy.transform(Xtr)                       
    Fte = fuzzy.transform(Xte)                       

    net = Network(seed=seed)
    sizes = [Ftr.shape[1], *hidden]                  
    for n_in, n_out in zip(sizes[:-1], sizes[1:]):
        net.add_layer(n_in, n_out, "relu")
    net.add_layer(sizes[-1], 1, "sigmoid")           

    cfg = Config(learning_rate=lr, epochs=epochs, batch_size=batch_size,
                 loss="bce", shuffle=True, seed=seed)
    net.train(Ftr, ytr, cfg, verbose=verbose)

    results = net.evaluate(Fte, yte, loss="bce", classification=True)
    return results, net, fuzzy


if __name__ == "__main__":
    results, net, fuzzy = run_fuzzy_nn(verbose=True)
    print("Fuzzy-NN test results:", results)
import numpy as np
from src.dataset.data import load_pima
from src.Fuzzy.fuzzy import FuzzyLayer

Xtr, Xte, ytr, yte = load_pima()
fz = FuzzyLayer().fit(Xtr)
Ftr, Fte = fz.transform(Xtr), fz.transform(Xte)

print(Ftr.shape, Fte.shape)                        # (614, 24) (154, 24)
print(Ftr.min(), Ftr.max())                        # 0.0 1.0
print(fz.terms[1])                                 # the real Glucose triangles
print(Xtr[0, 1], Ftr[0, 3:6])                      # one glucose value, its low/med/high
print(np.allclose(Ftr.reshape(len(Ftr), 8, 3).sum(axis=2), 1))   # True
import numpy as np
from src.dataset.data import load_pima
Xtr, Xte, ytr, yte = load_pima()
print(Xtr.shape, Xte.shape)   # (614, 8) (154, 8)
print(ytr.mean())             # about 0.35
print(np.isnan(Xtr).sum())    # 0
from pathlib import Path

import pandas as pd, numpy as np
from sklearn.model_selection import train_test_split

def load_pima(path=None):
    if path is None:
        path = Path(__file__).parent / "diabetes.csv"
    df = pd.read_csv(path)
    cols = ["Glucose","BloodPressure","SkinThickness","Insulin","BMI"]
    df[cols] = df[cols].replace(0, np.nan)
    X, y = df.drop(columns="Outcome"), df["Outcome"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2,
                                          random_state=42, stratify=y)
    med = Xtr.median()
    return Xtr.fillna(med).values, Xte.fillna(med).values, ytr.values, yte.values
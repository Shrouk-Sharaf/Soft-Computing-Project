from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")            # remove this line if you want the window to pop ups
import matplotlib.pyplot as plt

from src.dataset.data import load_pima
from src.Fuzzy.fuzzy import FuzzyLayer, triangle

FEATURES = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
            "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"]
OUT = Path(__file__).resolve().parents[2] / "figures"
OUT.mkdir(exist_ok=True)


def plot_feature(ax, name, term):
    p5, p95, low, medium, high = term
    x = np.linspace(low[0], high[2], 500)
    ax.plot(x, triangle(x, *low), label="low")
    ax.plot(x, triangle(x, *medium), label="medium")
    ax.plot(x, triangle(x, *high), label="high")
    ax.axvspan(p5, p95, alpha=0.08)            # shaded = range used by the data (p5 to p95)
    ax.set_title(name)
    ax.set_xlabel(name)
    ax.set_ylabel("membership degree")


if __name__ == "__main__":
    Xtr, Xte, ytr, yte = load_pima()
    fz = FuzzyLayer().fit(Xtr)

    # 1) design table: the real numbers for each feature
    print(f"{'Feature':26s}{'p5':>9s}{'mid':>9s}{'p95':>9s}{'h':>9s}")
    for name, (p5, p95, low, medium, high) in zip(FEATURES, fz.terms):
        print(f"{name:26s}{p5:9.2f}{(p5+p95)/2:9.2f}{p95:9.2f}{(p95-p5)/2:9.2f}")

    # 2) figure for Glucose only (for the report)
    fig, ax = plt.subplots(figsize=(6, 4))
    plot_feature(ax, "Glucose", fz.terms[1])
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "membership_glucose.png", dpi=150)

    # 3) all 8 features in one figure (optional)
    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    for ax, name, term in zip(axes.ravel(), FEATURES, fz.terms):
        plot_feature(ax, name, term)
    axes[0, 0].legend()
    fig.tight_layout()
    fig.savefig(OUT / "membership_all_features.png", dpi=120)
    print("saved to", OUT)
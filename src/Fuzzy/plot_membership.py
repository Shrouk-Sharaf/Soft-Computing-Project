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

COLORS = ("tab:blue", "tab:orange", "tab:green")
LABELS = ("low", "medium", "high")


def plot_feature(ax, name, term):
    p5, p95, low, medium, high = term
    x = np.linspace(low[0], high[2], 500)

    # actual layer output: transform() passes raw x straight to triangle()
    for color, label, t in zip(COLORS, LABELS, (low, medium, high)):
        ax.plot(x, triangle(x, *t), linewidth=2.0, color=color, label=label)

    ax.axvspan(p5, p95, alpha=0.08)            # shaded = normal range (p5 to p95)
    ax.set_title(name)
    ax.set_xlabel(name)
    ax.set_ylabel("membership degree")


if __name__ == "__main__":
    Xtr, Xte, ytr, yte = load_pima()
    fz = FuzzyLayer().fit(Xtr)

    # 1) design table: the real numbers for each feature + how many rows lie outside [p5, p95]
    print(f"{'Feature':26s}{'p5':>9s}{'mid':>9s}{'p95':>9s}{'h':>9s}"
          f"{'<p5':>7s}{'>p95':>7s}")
    for j, (name, (p5, p95, low, medium, high)) in enumerate(zip(FEATURES, fz.terms)):
        below = int((Xtr[:, j] < p5).sum())
        above = int((Xtr[:, j] > p95).sum())
        print(f"{name:26s}{p5:9.2f}{(p5+p95)/2:9.2f}{p95:9.2f}{(p95-p5)/2:9.2f}"
              f"{below:7d}{above:7d}")

    # 2) figure for Glucose only (for the report)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    plot_feature(ax, "Glucose", fz.terms[1])
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / "membership_glucose.png", dpi=150)
    plt.close(fig)

    # 3) all 8 features in one figure
    fig, axes = plt.subplots(2, 4, figsize=(17, 7.5))
    for ax, name, term in zip(axes.ravel(), FEATURES, fz.terms):
        plot_feature(ax, name, term)
    axes[0, 0].legend(fontsize=6, ncol=2)
    fig.suptitle("Triangular membership functions (FuzzyLayer.transform, no clipping)",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "membership_all_features.png", dpi=120)
    plt.close(fig)
    print("saved to", OUT)

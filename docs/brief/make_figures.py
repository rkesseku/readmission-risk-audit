"""Build the brief's figures.

The architecture diagram is drawn here. The decision curve and subgroup audit are redrawn at
print size (serif, 300 dpi) from ../results/metrics.json, mirroring src/readmit/plots.py. The
other result plots need test-set predictions, so they are copied from ../results/."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

HERE = Path(__file__).parent
FIG = HERE / "figures"
RESULTS = HERE.parent / "results"
plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix"})
COLORS = {"logistic": "#1f4e9e", "xgboost": "#c0392b", "mlp": "#2e8b57"}
LABELS = {"logistic": "logistic regression", "xgboost": "XGBoost", "mlp": "neural network"}


def box(ax, x, y, w, h, text, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02", fc=color, ec="#1f4e9e",
                                lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.5, wrap=True)


def arrow(ax, x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops={"arrowstyle": "->", "color": "#333333", "lw": 1.1})


def architecture():
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4)
    ax.axis("off")
    light, mid = "#eef3fb", "#dbe6f7"
    box(ax, 0.1, 1.5, 1.55, 1.0, "UCI Diabetes 130\n101,766 encounters", light)
    box(ax, 1.8, 1.4, 2.0, 1.2,
        "Clean + build features\n(drop death/hospice,\nICD-9 groups,\npatient history)", light)
    box(ax, 4.1, 2.7, 1.65, 0.9, "Train 60%\n(patients)", mid)
    box(ax, 4.1, 1.55, 1.65, 0.9, "Calibration 20%\n(patients)", mid)
    box(ax, 4.1, 0.4, 1.65, 0.9, "Test 20%\n(patients)", mid)
    box(ax, 6.1, 2.7, 1.7, 0.9, "LogReg / XGBoost\n/ MLP", light)
    box(ax, 6.1, 1.55, 1.7, 0.9, "Select model;\nPlatt / isotonic /\nVenn-Abers", light)
    # Both evaluation boxes are computed on the test split, so the test arrow enters a frame
    # around them rather than one box.
    ax.add_patch(FancyBboxPatch((8.1, 0.3), 1.86, 3.4, boxstyle="round,pad=0.0,rounding_size=0.08",
                                fc="none", ec="#7f8fa6", lw=1.0, ls="--"))
    box(ax, 8.2, 2.3, 1.7, 1.3, "Discrimination +\ncalibration\n(clustered\nbootstrap CIs)", light)
    box(ax, 8.2, 0.4, 1.7, 1.6, "Decision curve,\nsubgroup audit,\nSHAP, model card", light)
    arrow(ax, 1.65, 2.0, 1.8, 2.0)
    for y in (3.15, 2.0, 0.85):
        arrow(ax, 3.8, 2.0, 4.1, y)
    arrow(ax, 5.75, 3.15, 6.1, 3.15)
    arrow(ax, 5.75, 2.0, 6.1, 2.0)
    arrow(ax, 6.95, 2.7, 6.95, 2.45)
    arrow(ax, 7.8, 2.0, 8.2, 2.9)
    arrow(ax, 5.75, 0.85, 8.1, 0.85)
    arrow(ax, 7.8, 2.0, 8.2, 1.4)
    fig.tight_layout()
    fig.savefig(FIG / "architecture.png", dpi=300)
    plt.close(fig)


def decision_curve(metrics):
    d = metrics["decision_curve"]
    t = np.array(d["thresholds"])
    fig, ax = plt.subplots(figsize=(5.0, 3.5))
    for m in COLORS:
        if m in d:
            ax.plot(t, d[m], color=COLORS[m], lw=1.4, label=f"{LABELS[m]} (Venn-Abers)")
    ax.plot(t, d["treat_all"], color="#555555", ls=":", label="flag everyone")
    ax.plot(t, d["treat_none"], color="black", lw=0.8, label="flag no one")
    ymax = max(max(d[m]) for m in COLORS if m in d)
    ax.set_ylim(-0.01, ymax * 1.3 + 1e-3)
    ax.axvline(metrics["decision_threshold"], color="#999999", lw=0.7, ls="--")
    ax.set_xlabel("Threshold probability")
    ax.set_ylabel("Net benefit")
    ax.set_title("Decision curve (test split)", fontsize=10, color="black")
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "decision_curve.png", dpi=300)
    plt.close(fig)


def subgroups(metrics):
    rows = [r for r in metrics["subgroup_audit"] if "tpr" in r]
    labels = [f"{r['attribute'].replace('_band', '')}: {r['group']} (n={r['n']:,})" for r in rows]
    yy = np.arange(len(rows))[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 0.27 * len(rows) + 1.0), sharey=True)
    for ax, key, ref, title in ((axes[0], "tpr", None, "Sensitivity (TPR) at threshold 0.15"),
                                (axes[1], "oe_ratio", 1.0, "Observed / expected readmissions")):
        est = np.array([r[key] for r in rows])
        ci = np.array([r[f"{key}_ci"] for r in rows])
        ax.errorbar(est, yy, xerr=[est - ci[:, 0], ci[:, 1] - est], fmt="o", color="#1f4e9e",
                    ms=3.5, capsize=2, lw=1)
        if ref is not None:
            ax.axvline(ref, color="black", lw=0.8, ls="--")
        ax.set_title(title, fontsize=10, color="black")
        ax.grid(axis="x", color="#e5e5e5", lw=0.6)
    axes[0].set_yticks(yy)
    axes[0].set_yticklabels(labels, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "subgroup_audit.png", dpi=300)
    plt.close(fig)


def main():
    FIG.mkdir(exist_ok=True)
    architecture()
    metrics = json.loads((RESULTS / "metrics.json").read_text())
    decision_curve(metrics)
    subgroups(metrics)
    for name in ("reliability.png", "importance.png", "roc.png"):
        src = RESULTS / name
        if src.exists():
            shutil.copy(src, FIG / name)


if __name__ == "__main__":
    main()

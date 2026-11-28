#!/usr/bin/env python3
"""Generate publication-ready training curve plots for the NLP Project Report."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
REPORT_FIGS = ROOT / "reports/figures"
REPORT_FIGS.mkdir(parents=True, exist_ok=True)

# Plotting style
plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["font.size"] = 11
plt.rcParams["axes.titlesize"] = 13
plt.rcParams["axes.labelsize"] = 11

EXPERIMENTS = [
    {
        "name": "Transformer Deep 2.0 (Champion)",
        "path": ROOT / "checkpoints/transformer_300k_20ep/history.json",
        "color": "#1f77b4",
        "marker": "o",
        "linestyle": "-",
    },
    {
        "name": "Transformer Deep (v1)",
        "path": ROOT / "checkpoints/transformer_256d_deep/history.json",
        "color": "#2ca02c",
        "marker": "s",
        "linestyle": "--",
    },
    {
        "name": "BiLSTM + Bahdanau Attention",
        "path": ROOT / "checkpoints/bilstm_attention_100k/history.json",
        "color": "#ff7f0e",
        "marker": "^",
        "linestyle": "-.",
    },
    {
        "name": "Transformer Flagship (3L-128D)",
        "path": ROOT / "checkpoints/transformer_200k_flagship/history.json",
        "color": "#9467bd",
        "marker": "d",
        "linestyle": ":",
    },
]


def load_histories():
    data = {}
    for exp in EXPERIMENTS:
        if exp["path"].exists():
            with open(exp["path"], "r", encoding="utf-8") as f:
                data[exp["name"]] = (exp, json.load(f))
    return data


def plot_cer_convergence(histories):
    """Plot CER across epochs."""
    fig, ax = plt.subplots(figsize=(9, 5.5), dpi=300)

    for name, (cfg, hist) in histories.items():
        epochs = [h["epoch"] for h in hist]
        cers = [h["cer"] * 100 for h in hist]
        ax.plot(
            epochs,
            cers,
            label=f"{name} (Min: {min(cers):.2f}%)",
            color=cfg["color"],
            marker=cfg["marker"],
            linestyle=cfg["linestyle"],
            linewidth=2.2,
            markersize=6,
        )

    ax.set_title("Character Error Rate (CER %) Convergence Across Epochs", fontweight="bold", pad=12)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation CER (%) - Lower is Better")
    ax.set_ylim(4, 25)
    ax.grid(True, linestyle="--", alpha=0.6)
    ax.legend(frameon=True, facecolor="white", edgecolor="#ccc", loc="upper right")

    out_path = REPORT_FIGS / "cer_convergence.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Saved {out_path}")


def plot_loss_curves(histories):
    """Plot Training vs Validation Loss for Transformer models."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), dpi=300)

    # Subplot 1: Train Loss
    for name, (cfg, hist) in histories.items():
        if "Baseline" in name or "BiLSTM" in name:
            continue
        epochs = [h["epoch"] for h in hist]
        train_losses = [h["train_loss"] for h in hist]
        axes[0].plot(
            epochs,
            train_losses,
            label=name,
            color=cfg["color"],
            marker=cfg["marker"],
            linestyle=cfg["linestyle"],
            linewidth=2,
            markersize=5,
        )

    axes[0].set_title("Training Cross-Entropy Loss", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, linestyle="--", alpha=0.6)
    axes[0].legend(frameon=True)

    # Subplot 2: Validation Loss
    for name, (cfg, hist) in histories.items():
        if "Baseline" in name or "BiLSTM" in name:
            continue
        epochs = [h["epoch"] for h in hist]
        val_losses = [h["val_loss"] for h in hist]
        axes[1].plot(
            epochs,
            val_losses,
            label=name,
            color=cfg["color"],
            marker=cfg["marker"],
            linestyle=cfg["linestyle"],
            linewidth=2,
            markersize=5,
        )

    axes[1].set_title("Validation Cross-Entropy Loss", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].grid(True, linestyle="--", alpha=0.6)
    axes[1].legend(frameon=True)

    out_path = REPORT_FIGS / "loss_curves.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Saved {out_path}")


def plot_exact_match_and_wer(histories):
    """Plot Exact Match % and WER %."""
    fig, ax1 = plt.subplots(figsize=(9, 5.5), dpi=300)

    for name, (cfg, hist) in histories.items():
        if "Champion" not in name and "BiLSTM" not in name:
            continue
        epochs = [h["epoch"] for h in hist]
        em = [h.get("exact_match", 0) * 100 for h in hist]
        wer = [h.get("wer", 0) * 100 for h in hist]

        ax1.plot(
            epochs,
            em,
            label=f"{name} - Exact Match (%)",
            color=cfg["color"],
            marker="o",
            linewidth=2.2,
        )
        ax1.plot(
            epochs,
            wer,
            label=f"{name} - WER (%)",
            color=cfg["color"],
            linestyle="--",
            marker="x",
            linewidth=1.8,
            alpha=0.8,
        )

    ax1.set_title("Exact Match Rate (%) vs. Word Error Rate (%)", fontweight="bold", pad=12)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Metric Percentage (%)")
    ax1.grid(True, linestyle="--", alpha=0.6)
    ax1.legend(frameon=True, loc="center right")

    out_path = REPORT_FIGS / "metrics_progression.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Saved {out_path}")


def main():
    histories = load_histories()
    print(f"Loaded {len(histories)} experiment histories.")
    plot_cer_convergence(histories)
    plot_loss_curves(histories)
    plot_exact_match_and_wer(histories)
    print("All training curve figures generated successfully!")


if __name__ == "__main__":
    main()

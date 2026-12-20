"""Step 8 - plot training curves from the saved log_history.json files.

Writes two PNGs to docs/figures/:

  sft_loss.png      train + validation loss for the two LoRA SFT runs (v1, v2)
  grpo_curves.png   GRPO loss, training reward, completion length and KL for the two
                    GRPO runs (from SFT v2, and from the base model)

Reading GRPO curves is different from reading SFT curves - see the notes printed on the
figure and docs/05. In short: the GRPO "loss" is not a progress measure, and there is no
validation loss in RL; progress is measured by dev-set execution accuracy.

Usage: python scripts/08_plot_training_curves.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "figures"

# Two categorical series, fixed order (colour follows the entity in every panel).
C1, C2 = "#257de0", "#f47230"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": TEXT,
    "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "axes.titlesize": 11,
    "axes.titleweight": "bold", "axes.titlelocation": "left",
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 1,
    "axes.axisbelow": True, "figure.facecolor": "white", "savefig.facecolor": "white",
})


def end_label(ax, x, y, text, dy=0):
    """Direct label at a line's end, in text ink (the line itself carries the colour)."""
    ax.annotate(text, (x, y), xytext=(6, dy), textcoords="offset points",
                va="center", ha="left", fontsize=9, color=TEXT, annotation_clip=False,
                bbox=dict(facecolor="white", edgecolor="none", pad=1.5, alpha=0.9), zorder=5)


def plot_sft():
    runs = [("v1 - self-distillation only (2,541 examples)", "sft_lora"),
            ("v2 - plus rationalised gold SQL (5,476 examples)", "sft_lora_v2")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, (title, name) in zip(axes, runs):
        h = json.load(open(ROOT / "outputs" / name / "log_history.json"))
        tr = [(x["step"], x["loss"]) for x in h if "loss" in x]
        ev = [(x["step"], x["eval_loss"]) for x in h if "eval_loss" in x]
        ax.plot(*zip(*tr), color=C1, lw=2, solid_capstyle="round", label="training loss")
        ax.plot(*zip(*ev), color=C2, lw=2, marker="o", ms=5, mec="white", mew=1.2,
                label="validation loss")
        end_label(ax, *tr[-1], f"train {tr[-1][1]:.3f}", dy=-4)
        end_label(ax, *ev[-1], f"val {ev[-1][1]:.3f}", dy=6)
        ax.set_title(title)
        ax.set_xlabel("optimizer step (2 epochs)")
        ax.set_xlim(0, tr[-1][0] * 1.17)
        ax.text(0.02, 0.97, f"validation: {ev[0][1]:.3f} -> {ev[-1][1]:.3f}",
                transform=ax.transAxes, va="top", fontsize=9, color=TEXT2)
    axes[0].set_ylabel("cross-entropy per assistant token")
    axes[0].set_ylim(0, None)
    axes[0].legend(frameon=False, loc="center right", fontsize=9)
    fig.suptitle("LoRA SFT: training and validation loss", x=0.01, ha="left",
                 fontsize=13, fontweight="bold")
    fig.text(0.01, -0.02,
             "Training loss is logged every 10 steps (mean of the last 10); it steps down at the epoch boundary "
             "because the model has seen each example once.\n"
             "Validation loss is on 200 held-out examples of the same kind. Same y-axis in both panels: "
             "v1 had almost nothing to learn, v2 did.",
             fontsize=8.5, color=TEXT2, va="top")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(OUT / "sft_loss.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def smooth(y, k=10):
    """Trailing mean over k steps (shorter at the start)."""
    y = np.asarray(y, float)
    return np.array([y[max(0, i - k + 1):i + 1].mean() for i in range(len(y))])


def plot_grpo():
    runs = [("SFT v2 + GRPO", "grpo_main", C1), ("base + GRPO (no SFT)", "grpo_nosft", C2)]
    panels = [("loss", "GRPO loss", "not a progress measure: advantages are\nre-centred to zero in every group"),
              ("rewards/exec_match/mean", "Training reward: share of rollouts with correct SQL",
               "falls in the long run because the curriculum\nmoves to harder questions"),
              ("completions/mean_length", "Mean completion length (tokens)", ""),
              ("kl", "KL divergence from the reference model", "how far the policy has moved")]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.2), sharex=True)
    for ax, (key, title, note) in zip(axes.ravel(), panels):
        for label, name, color in runs:
            h = [x for x in json.load(open(ROOT / "outputs" / name / "log_history.json")) if "reward" in x]
            steps = np.array([x["step"] for x in h])
            y = np.array([float(x[key]) for x in h])
            ax.plot(steps, y, color=color, lw=0.8, alpha=0.25)                 # raw, per step
            ys = smooth(y)
            ax.plot(steps, ys, color=color, lw=2, solid_capstyle="round", label=label)
            # the short run ends mid-plot; nudge its label clear of the other line
            dy = -14 if (name == "grpo_nosft" and key == "loss") else 0
            # in the reward panel the two lines cross where the short run ends, so that
            # panel identifies it through the legend instead of an end label
            if not (name == "grpo_nosft" and key == "rewards/exec_match/mean"):
                end_label(ax, steps[-1], ys[-1], label.split(" (")[0], dy=dy)
        ax.set_title(title)
        if note:
            ax.text(0.98, 0.04 if key != "kl" else 0.30, note, transform=ax.transAxes,
                    ha="right", va="bottom", fontsize=8.5, color=TEXT2)
        ax.set_xlim(0, 150 * 1.22)
        ax.set_xticks([0, 50, 100, 150])
    for ax in axes[1]:
        ax.set_xlabel("optimizer step (64 rollouts each)")
    axes[0, 0].axhline(0, color=TEXT2, lw=1)
    axes[0, 1].set_ylim(0, 1)
    axes[0, 1].legend(frameon=False, loc="upper right", fontsize=9)
    fig.suptitle("GRPO training curves", x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.text(0.01, -0.01,
             "Bold line: trailing 10-step mean. Faint line: raw per-step value. The base-model run was stopped at 50 steps.\n"
             "RL has no validation loss. The measure of progress is dev-set execution accuracy (8-sample pass@1, Spider / BIRD): "
             "SFT v2 60.2 / 31.4 -> + GRPO 71.5 / 43.0;  base 64.9 / 39.2 -> + GRPO 65.7 / 39.1.",
             fontsize=8.5, color=TEXT2, va="top")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(OUT / "grpo_curves.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    plot_sft()
    plot_grpo()
    print("wrote", OUT / "sft_loss.png", "and", OUT / "grpo_curves.png")

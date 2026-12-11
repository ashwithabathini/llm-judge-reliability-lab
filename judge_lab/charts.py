"""Charts from experiment results (matplotlib, saved under results/)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .dataset import METRICS

plt.rcParams.update({"figure.dpi": 140, "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False})


def make_charts(res, outdir="results"):
    # 1. Flip rate by judge x metric
    judges = res["judges"]
    fig, ax = plt.subplots(figsize=(7.5, 4))
    x = np.arange(len(METRICS)); w = 0.25
    for i, j in enumerate(judges):
        vals = [res["repeatability"][j]["flip_rate_by_metric"][m] * 100 for m in METRICS]
        ax.bar(x + (i - 1) * w, vals, w, label=j)
    ax.set_xticks(x, [m.replace("_", "\n") for m in METRICS])
    ax.set_ylabel("pass/fail flip rate at temp 0 (%)")
    ax.set_title("Self-consistency: same input, 25 repeats, verdict flips")
    ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(f"{outdir}/flip_rate.png"); plt.close(fig)

    # 2. Alignment by metric
    fig, ax = plt.subplots(figsize=(7.5, 4))
    vals = [res["alignment"]["by_metric"][m]["binary_accuracy"] * 100 for m in METRICS]
    colors = ["#2a7f62" if res["alignment"]["by_metric"][m]["objective"] else "#c1666b"
              for m in METRICS]
    ax.bar([m.replace("_", "\n") for m in METRICS], vals, color=colors)
    ax.axhline(91, ls="--", color="gray", label="human-human binary agreement (MS: 89-93%)")
    ax.set_ylim(0, 100); ax.set_ylabel("binary accuracy vs ground truth (%)")
    ax.set_title("Ground-truth alignment: objective (green) vs nuanced (red)")
    ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(f"{outdir}/alignment.png"); plt.close(fig)

    # 3. Mitigations
    mit = res["mitigations_binary_accuracy"]
    fig, ax = plt.subplots(figsize=(7.5, 4))
    labels = [k.replace("_", "\n") for k in mit]
    ax.bar(labels, [v * 100 for v in mit.values()], color="#3d5a80")
    ax.set_ylim(50, 100); ax.set_ylabel("binary accuracy vs ground truth (%)")
    ax.set_title("Mitigations: rubric, ensemble, repeated judging")
    fig.tight_layout(); fig.savefig(f"{outdir}/mitigations.png"); plt.close(fig)

    # 4. Inter-judge agreement heatmap (binary)
    names = judges
    mat = np.eye(len(names))
    for k, v in res["inter_judge"]["pairs"].items():
        a, b = k.split(" vs ")
        i, j = names.index(a), names.index(b)
        mat[i, j] = mat[j, i] = v["binary_agreement"]
    fig, ax = plt.subplots(figsize=(4.6, 4))
    im = ax.imshow(mat, vmin=0.5, vmax=1.0, cmap="YlGnBu")
    ax.set_xticks(range(len(names)), names, rotation=20, ha="left")
    ax.set_yticks(range(len(names)), names)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center")
    ax.set_title("Pairwise binary agreement")
    fig.colorbar(im, shrink=0.85)
    fig.tight_layout(); fig.savefig(f"{outdir}/agreement_heatmap.png"); plt.close(fig)

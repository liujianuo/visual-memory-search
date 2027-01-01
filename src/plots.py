import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path("results/plots")
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e5e5e5", "lines.linewidth": 2})


def read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=200)
    plt.close(fig)
    print("saved", OUT / name)


def accuracy():
    rows = read("results/scaling/accuracy.csv")
    styles = {
        "full": (BLUE, "o", "-", "full frame"),
        "tiled": (ORANGE, "s", "-", "tiled"),
        "blend": (AQUA, "^", "-", "blend"),
        "blend256": (YELLOW, "D", "-", "blend, 256-d"),
        "head": (MAGENTA, "v", "--", "head (trained targets only)"),
    }
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for method, (color, marker, line, label) in styles.items():
        r = [x for x in rows if x["method"] == method]
        ax.plot([int(x["distractors"]) for x in r], [float(x["mrr"]) for x in r],
                color=color, marker=marker, linestyle=line, label=label)
    ax.set_xscale("symlog", linthresh=1000)
    ticks = [0, 1000, 3000, 10000, 30000, 100000]
    ax.set_xticks(ticks, ["0", "1k", "3k", "10k", "30k", "100k"])
    ax.minorticks_off()
    ax.set_xlim(-100, 130000)
    ax.set_ylim(0, 1)
    ax.set_xlabel("distractor frames added")
    ax.set_ylabel("MRR (higher is better)")
    ax.set_title("Retrieval accuracy as memory grows (s05/s06 queries)")
    ax.legend(frameon=False)
    save(fig, "accuracy_vs_distractors.png")


def speed():
    rows = read("results/speed/benchmark.csv")
    for r in rows:
        for k in ["dim", "vectors", "setting"]:
            r[k] = int(r[k])
        for k in ["median_ms", "size_mb", "recall10_vs_exact"]:
            r[k] = float(r[k])
    kinds = {"flat": (BLUE, "o"), "sq8": (ORANGE, "s"),
             "ivf": (AQUA, "^"), "hnsw": (YELLOW, "D")}
    largest = max(r["vectors"] for r in rows)

    # recall against latency at the largest size
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharex=True, sharey=True)
    for ax, dim in zip(axes, [512, 256]):
        for kind, (color, marker) in kinds.items():
            r = [x for x in rows if x["vectors"] == largest
                 and x["dim"] == dim and x["index"] == kind]
            r.sort(key=lambda x: x["setting"])
            ax.plot([x["median_ms"] for x in r],
                    [x["recall10_vs_exact"] for x in r],
                    color=color, marker=marker, markersize=8, label=kind)
        ax.set_xscale("log")
        ax.set_title(f"{dim}-d")
        ax.set_xlabel("median query latency, ms (log)")
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("top-10 recall vs exact search")
    axes[0].legend(frameon=False, loc="lower right")
    fig.suptitle(f"Speed and recall at {largest:,} vectors (recall is "
                 "against exact search at the same dimension)", fontsize=10)
    save(fig, "recall_vs_latency.png")

    # latency and index size as the index grows, 512-d
    chosen = {"flat": 0, "sq8": 0, "ivf": 64, "hnsw": 512}
    names = {"flat": "flat", "sq8": "sq8", "ivf": "ivf (nprobe 64)",
             "hnsw": "hnsw (ef 512)"}
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, key, label in zip(axes, ["median_ms", "size_mb"],
                              ["median query latency, ms", "index size, MB"]):
        for kind, (color, marker) in kinds.items():
            r = [x for x in rows if x["dim"] == 512 and x["index"] == kind
                 and x["setting"] == chosen[kind]]
            # flat and ivf sizes nearly coincide, so dash ivf
            ax.plot([x["vectors"] for x in r], [x[key] for x in r], color=color,
                    marker=marker, linestyle="--" if kind == "ivf" else "-",
                    label=names[kind])
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("vectors in index")
        ax.set_title(label)
    axes[0].legend(frameon=False)
    save(fig, "cost_vs_size.png")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    accuracy()
    speed()
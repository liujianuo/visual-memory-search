import csv
import sys
from pathlib import Path

import numpy as np
import open_clip
import torch
import torch.nn.functional as F

sys.path.append("src/train")
from projection_head import Head, read

TEST = ["s05", "s06"]
SIZES = [0, 1000, 3000, 10000, 30000, None]  # None = all distractors
SEEDS = 5
device = "cuda" if torch.cuda.is_available() else "cpu"

frames = read("data/frames.csv")
objects = read("data/labels/objects.csv")
rooms = read("data/labels/rooms.csv")
queries = read("data/labels/queries.csv")
mine = np.load("data/embeddings/tiled.npy")
files = sorted(p for p in Path("data/distractors").glob("*.npy")
               if not p.name.endswith(".tmp.npy"))
other = np.concatenate([np.load(p) for p in files])
print(f"{len(files)} distractor videos, {len(other)} frames")


def seconds(t):
    total = 0
    for part in t.split(":"):
        total = total * 60 + int(part)
    return total


test_rows = [i for i, f in enumerate(frames) if f["session"] in TEST]


def positives(q):
    labels, key = (rooms, "room") if q["type"] == "room" else (objects, "object")
    spans = [(l["session"], seconds(l["start"]), seconds(l["end"]))
             for l in labels if l["session"] in TEST and l[key] == q["target"]]
    return np.array([any(frames[i]["session"] == s
                         and a <= int(float(frames[i]["video_seconds"])) <= b
                         for s, a, b in spans) for i in test_rows])


model, _, _ = open_clip.create_model_and_transforms(
    "ViT-B-32", pretrained="laion2b_s34b_b79k")
model.eval()
tokenizer = open_clip.get_tokenizer("ViT-B-32")
with torch.no_grad():
    text = F.normalize(model.encode_text(
        tokenizer([q["query"] for q in queries])), dim=-1).to(device)

pos = [positives(q) for q in queries]
keep = [i for i, p in enumerate(pos) if p.any()]
text, pos = text[keep], [pos[i] for i in keep]

# 256-dim basis, fit on s01-s03 tiled embeddings
fit_rows = [i for i, f in enumerate(frames) if f["session"] in ["s01", "s02", "s03"]]
_, _, vt = np.linalg.svd(mine[fit_rows].reshape(-1, 512), full_matrices=False)
basis = torch.from_numpy(vt[:256].copy()).float().to(device)

head = Head().to(device)
head.load_state_dict(torch.load(
    "results/projection/h64_lr0.001_wd0.1_s30.0_seed0.pt", map_location=device))
head.eval()


def reduce(x):
    return F.normalize(x @ basis.T, dim=-1)


# name: (embedding transform, alpha); alpha 1 = full frame only, 0 = tiles max
METHODS = {
    "full": (lambda x: x, 1.0),
    "tiled": (lambda x: x, 0.0),
    "blend": (lambda x: x, 0.6),
    "blend256": (reduce, 0.6),
    "head": (head, 0.6),
}


@torch.no_grad()
def score(emb, transform, alpha):
    q = transform(text)
    out = []
    for i in range(0, len(emb), 10000):
        v = transform(torch.from_numpy(emb[i:i + 10000]).to(device))
        sims = torch.einsum("qd,nvd->qnv", q, v)
        out.append((alpha * sims[:, :, 0]
                    + (1 - alpha) * sims.amax(2)).cpu().numpy())
    return np.concatenate(out, axis=1)


results = []
for name, (transform, alpha) in METHODS.items():
    own = score(mine[test_rows], transform, alpha)
    far = score(other, transform, alpha)
    for size in SIZES:
        n = len(other) if size is None else size
        runs = []
        for seed in range(1 if n in (0, len(other)) else SEEDS):
            pick = np.random.default_rng(seed).permutation(len(other))[:n]
            ranks = []
            for qi, p in enumerate(pos):
                best = own[qi][p].max()
                ranks.append(1 + (own[qi][~p] > best).sum()
                             + (far[qi][pick] > best).sum())
            r = np.array(ranks)
            runs.append([np.mean(1 / r), np.mean(r <= 1),
                         np.mean(r <= 5), np.mean(r <= 10)])
        mrr, r1, r5, r10 = np.mean(runs, axis=0)
        results.append({"method": name, "distractors": n, "mrr": round(mrr, 4),
                        "r1": round(r1, 4), "r5": round(r5, 4),
                        "r10": round(r10, 4)})
        print(f"{name:9s} N={n:7d}  MRR {mrr:.3f}  R@1 {r1:.3f}  "
              f"R@5 {r5:.3f}  R@10 {r10:.3f}")

out = Path("results/scaling")
out.mkdir(parents=True, exist_ok=True)
with open(out / "accuracy.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=results[0].keys())
    w.writeheader()
    w.writerows(results)
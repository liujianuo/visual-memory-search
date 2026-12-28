import csv
from pathlib import Path

import numpy as np
import open_clip
import torch

SESSIONS = ["s04"]
FIT = ["s01", "s02", "s03"]
ALPHA = 0.6


def read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def seconds(text):
    minutes, secs = text.strip().split(":")
    return 60 * int(minutes) + int(secs)


def normalize(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


frames = read("data/frames.csv")
keys = [(r["session"], int(float(r["video_seconds"]))) for r in frames]
rows = [i for i, r in enumerate(frames) if r["session"] in SESSIONS]
fit_rows = [i for i, r in enumerate(frames) if r["session"] in FIT]

relevant = {}
for path, column in [("data/labels/objects.csv", "object"), ("data/labels/rooms.csv", "room")]:
    for r in read(path):
        if (r["start"] or "").strip():
            span = range(seconds(r["start"]), seconds(r["end"]) + 1)
            relevant.setdefault(r[column].strip(), set()).update((r["session"], t) for t in span)

queries = [q for q in read("data/labels/queries.csv")
           if any(keys[i] in relevant.get(q["target"], set()) for i in rows)]
model, _, _ = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
model.eval()
tokenizer = open_clip.get_tokenizer("ViT-B-32")
with torch.inference_mode():
    text = model.encode_text(tokenizer([q["query"] for q in queries]))
    text = normalize(text.numpy())

table = []
for mode in ["full", "tiled", "blend"]:
    emb = np.load(f"data/embeddings/{'full' if mode == 'full' else 'tiled'}.npy")
    assert len(emb) == len(frames), "Rerun embed.py"
    # No mean-centering: text and image vectors sit in different regions
    _, _, vt = np.linalg.svd(emb[fit_rows].reshape(-1, 512), full_matrices=False)

    for dim in [512, 256, 128, 64, 32]:
        if dim == 512:
            sub, queries_vec = emb[rows], text
        else:
            basis = vt[:dim].T
            sub, queries_vec = normalize(emb[rows] @ basis), normalize(text @ basis)

        ranks = []
        for q, vec in zip(queries, queries_vec):
            sims = sub @ vec
            scores = sims.max(axis=1)
            if mode == "blend":
                scores = ALPHA * sims[:, 0] + (1 - ALPHA) * scores
            order = np.argsort(-scores)
            ranks.append(next(n for n, j in enumerate(order, 1)
                              if keys[rows[j]] in relevant[q["target"]]))

        for group in ["object", "room", "all"]:
            r = np.array([x for x, q in zip(ranks, queries) if group in (q["type"], "all")])
            table.append({"dim": dim, "mode": mode, "type": group,
                          "kb": sub.shape[0] * sub.shape[1] * dim * 4 / 1024,
                          "r1": round(float(np.mean(r <= 1)), 3),
                          "r5": round(float(np.mean(r <= 5)), 3),
                          "mrr": round(float(np.mean(1 / r)), 3)})
            if group == "all":
                print(table[-1])

Path("results").mkdir(exist_ok=True)
with open("results/pca_s04.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(table[0]))
    writer.writeheader()
    writer.writerows(table)
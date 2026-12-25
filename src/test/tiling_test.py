import csv
import time

import numpy as np
import open_clip
import torch

SESSION = "clutter"


def seconds(text):
    minutes, secs = text.strip().split(":")
    return 60 * int(minutes) + int(secs)


with open("data/frames.csv", newline="") as f:
    frames = list(csv.DictReader(f))
rows = [i for i, r in enumerate(frames) if r["session"] == SESSION]
times = [int(float(frames[i]["video_seconds"])) for i in rows]

# object -> list of (start, end) sightings; empty list means never visible
targets = {}
with open("data/labels/objects.csv", newline="") as f:
    for r in csv.DictReader(f):
        if r["session"].strip() != SESSION:
            continue
        ranges = targets.setdefault(r["object"].strip(), [])
        if (r["start"] or "").strip():
            ranges.append((seconds(r["start"]), seconds(r["end"])))
if not targets:
    raise SystemExit(f"No '{SESSION}' rows in objects.csv")

model, _, _ = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
model.eval()
tokenizer = open_clip.get_tokenizer("ViT-B-32")
names = list(targets)
with torch.inference_mode():
    text = model.encode_text(tokenizer([n.replace("_", " ") for n in names]))
    text = (text / text.norm(dim=-1, keepdim=True)).numpy()

results = [{"object": n, "visible": bool(targets[n])} for n in names]
hits = {}
for mode in ["full", "tiled"]:
    emb = np.load(f"data/embeddings/{mode}.npy")
    assert len(emb) == len(frames), "Rerun embed.py: it doesn't match frames.csv"
    emb = emb[rows]

    start = time.perf_counter()
    scores = [(emb @ q).max(axis=1) for q in text]
    latency = (time.perf_counter() - start) / len(text) * 1000

    ranks = []
    for name, s, result in zip(names, scores, results):
        order = np.argsort(-s)
        rank = next((k for k, j in enumerate(order, 1)
                     if any(a <= times[j] <= b for a, b in targets[name])), None)
        result[f"{mode}_rank"] = rank
        result[f"{mode}_top_score"] = round(float(s.max()), 3)
        if targets[name]:
            ranks.append(rank)

    n = len(ranks)
    print(f"\n{mode}: {n} visible targets")
    for k in [1, 5, 10]:
        count = sum(r is not None and r <= k for r in ranks)
        hits[mode, k] = count
        print(f"  Recall@{k}: {count}/{n}")
    print(f"  Search time: {latency:.2f} ms/query, storage: {emb.nbytes / 1024:.0f} KB")

print(f"\nTiled minus full, hits in top 5: {hits['tiled', 5] - hits['full', 5]:+d}\n")
for r in results:
    print(r)

with open("results/tiling_test.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(results[0]))
    writer.writeheader()
    writer.writerows(results)
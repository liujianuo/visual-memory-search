import argparse
import csv
from pathlib import Path

import numpy as np
import open_clip
import torch


def read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def seconds(text):
    minutes, secs = text.strip().split(":")
    return 60 * int(minutes) + int(secs)


parser = argparse.ArgumentParser()
parser.add_argument("--sessions", nargs="+", default=["s01", "s02", "s03"])
parser.add_argument("--tiles", action="store_true")
parser.add_argument("--alpha", type=float, help="weight on the full-frame score (use with --tiles)")
args = parser.parse_args()

mode = "tiled" if args.tiles else "full"
all_frames = read("data/frames.csv")
emb = np.load(f"data/embeddings/{mode}.npy")
assert len(emb) == len(all_frames), "Rerun embed.py: it doesn't match frames.csv"

if args.alpha is not None:
    assert args.tiles, "--alpha needs --tiles"
    mode = f"blend{args.alpha}"

rows = [i for i, r in enumerate(all_frames) if r["session"] in args.sessions]
assert rows, f"No frames for sessions {args.sessions}"
emb = emb[rows]
keys = [(all_frames[i]["session"], int(float(all_frames[i]["video_seconds"]))) for i in rows]

# target -> set of (session, second) that count as correct
relevant = {}
for path, column in [("data/labels/objects.csv", "object"), ("data/labels/rooms.csv", "room")]:
    for r in read(path):
        if (r["start"] or "").strip():
            span = range(seconds(r["start"]), seconds(r["end"]) + 1)
            relevant.setdefault(r[column].strip(), set()).update((r["session"], t) for t in span)

queries = read("data/labels/queries.csv")
model, _, _ = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
model.eval()
tokenizer = open_clip.get_tokenizer("ViT-B-32")
with torch.inference_mode():
    text = model.encode_text(tokenizer([q["query"] for q in queries]))
    text = (text / text.norm(dim=-1, keepdim=True)).numpy()

results = []
for q, vec in zip(queries, text):
    correct = relevant.get(q["target"], set())
    if not any(k in correct for k in keys):
        print(f"Skipping '{q['query']}': no correct frames for {q['target']}")
        continue
    sims = emb @ vec  # (frames, views)
    scores = sims.max(axis=1)
    if args.alpha is not None:
        scores = args.alpha * sims[:, 0] + (1 - args.alpha) * scores
    order = np.argsort(-scores)
    rank = next(n for n, j in enumerate(order, 1) if keys[j] in correct)
    results.append({**q, "rank": rank})

for group in ["object", "room", "all"]:
    ranks = np.array([r["rank"] for r in results if group in (r["type"], "all")])
    if len(ranks):
        recalls = "  ".join(f"R@{k} {np.mean(ranks <= k):.2f}" for k in [1, 5, 10])
        print(f"{mode:9} {group:6} n={len(ranks):3}  {recalls}  MRR {np.mean(1 / ranks):.3f}")

Path("results").mkdir(exist_ok=True)
out = f"results/queries_{mode}.csv"
with open(out, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["query", "target", "type", "rank"])
    writer.writeheader()
    writer.writerows(results)
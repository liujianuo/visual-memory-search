import csv
from pathlib import Path

import numpy as np
import open_clip
import torch

SESSIONS = ["s04"]   # validation session
ALPHA = 0.6          # frozen blend weight on the full-frame score
OUT = "results/dedup_s04.csv"


def read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def seconds(text):
    minutes, secs = text.strip().split(":")
    return 60 * int(minutes) + int(secs)


frames = read("data/frames.csv")
embs = {m: np.load(f"data/embeddings/{m}.npy") for m in ["full", "tiled"]}
assert all(len(e) == len(frames) for e in embs.values()), "Rerun embed.py"
embs["blend"] = embs["tiled"]
keys = [(r["session"], int(float(r["video_seconds"]))) for r in frames]
rows = [i for i, r in enumerate(frames) if r["session"] in SESSIONS]
assert rows, f"No frames for sessions {SESSIONS}"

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
    text = (text / text.norm(dim=-1, keepdim=True)).numpy()


def deduplicate(threshold):
    full = embs["full"][:, 0]
    kept = []
    for i in rows:
        new_session = not kept or frames[kept[-1]]["session"] != frames[i]["session"]
        if new_session or full[i] @ full[kept[-1]] < threshold:
            kept.append(i)
    return kept


table = []
for threshold in [1.01, 0.98, 0.95, 0.92, 0.90, 0.85, 0.80]:  # 1.01 keeps everything
    kept = deduplicate(threshold)
    for mode, emb in embs.items():
        sub = emb[kept]
        ranks = []
        for q, vec in zip(queries, text):
            sims = sub @ vec  # (frames, views)
            scores = sims.max(axis=1)
            if mode == "blend":
                scores = ALPHA * sims[:, 0] + (1 - ALPHA) * scores
            order = np.argsort(-scores)
            ranks.append(next((n for n, j in enumerate(order, 1)
                               if keys[kept[j]] in relevant[q["target"]]), np.inf))
        for group in ["object", "room", "all"]:
            r = np.array([x for x, q in zip(ranks, queries) if group in (q["type"], "all")])
            table.append({"threshold": threshold, "mode": mode, "type": group,
                          "frames": len(kept), "kb": sub.nbytes / 1024,
                          "r1": round(float(np.mean(r <= 1)), 3),
                          "r5": round(float(np.mean(r <= 5)), 3),
                          "mrr": round(float(np.mean(1 / r)), 3)})
            if group == "all":
                print(table[-1])

Path("results").mkdir(exist_ok=True)
with open(OUT, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(table[0]))
    writer.writeheader()
    writer.writerows(table)
print(f"Saved {OUT}")
import csv
import random

import numpy as np
import open_clip
import torch
import torch.nn.functional as F

from projection_head import TRAIN, VAL, Head, evaluate, make_pairs, read, scores

device = "cuda" if torch.cuda.is_available() else "cpu"
frames = read("data/frames.csv")
objects = read("data/labels/objects.csv")
rooms = read("data/labels/rooms.csv")
try:
    queries = read("data/queries.csv")
except FileNotFoundError:
    queries = read("data/labels/queries.csv")

views = F.normalize(torch.from_numpy(
    np.load("data/embeddings/tiled.npy")).float(), dim=-1).to(device)
model, _, _ = open_clip.create_model_and_transforms(
    "ViT-B-32", pretrained="laion2b_s34b_b79k")
model.eval()
tokenizer = open_clip.get_tokenizer("ViT-B-32")
with torch.no_grad():
    text = F.normalize(model.encode_text(
        tokenizer([q["query"] for q in queries])), dim=-1).to(device)

train = make_pairs(queries, TRAIN, frames, objects, rooms)
val = make_pairs(queries, VAL, frames, objects, rooms)
targets = sorted({queries[p[0]]["target"] for p in val})


def fit(pairs, lam):
    random.seed(0)
    torch.manual_seed(0)
    pairs = list(pairs)
    head = Head().to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=0.1)
    for _ in range(5):
        head.train()
        random.shuffle(pairs)
        for qi, rows, pos in pairs:
            logits = 30.0 * scores(head, text[qi], views[rows])
            loss = logits.logsumexp(0) - logits[pos.to(device)].logsumexp(0)
            q, v = text[qi], views[rows]
            drift = (1 - (head(q) * q).sum(-1)) + (1 - (head(v) * v).sum(-1)).mean()
            opt.zero_grad()
            (loss + lam * drift).backward()
            opt.step()
    return head


def mrr(head, pairs):
    return [evaluate(head, [p], text, views)["mrr"] for p in pairs]


print(f"baseline: {np.mean(mrr(Head().to(device), val)):.3f}")
results = []
for lam in [0, 1, 3, 10, 30, 100]:
    seen = np.mean(mrr(fit(train, lam), val))
    unseen = []
    for t in targets:
        head = fit([p for p in train if queries[p[0]]["target"] != t], lam)
        unseen += mrr(head, [p for p in val if queries[p[0]]["target"] == t])
    results.append({"lambda": lam, "seen": seen, "unseen": np.mean(unseen)})
    print(f"lambda {lam:5}: seen {seen:.3f}  unseen {np.mean(unseen):.3f}")

with open("results/projection/anchor_s04.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=results[0].keys())
    w.writeheader()
    w.writerows(results)
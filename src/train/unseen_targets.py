import random

import numpy as np
import open_clip
import torch
import torch.nn.functional as F

from projection_head import TRAIN, VAL, Head, evaluate, make_pairs, read, scores

EPOCHS = 5  # best epoch from the main run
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

all_base, all_head = [], []
print(f"{'held-out target':24s} {'n':>3s} {'base':>6s} {'head':>6s}")
for target in sorted({queries[p[0]]["target"] for p in val}):
    random.seed(0)
    torch.manual_seed(0)
    fold_train = [p for p in train if queries[p[0]]["target"] != target]
    fold_val = [p for p in val if queries[p[0]]["target"] == target]

    head = Head().to(device)
    base = [evaluate(head, [p], text, views)["mrr"] for p in fold_val]

    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=0.1)
    for _ in range(EPOCHS):
        head.train()
        random.shuffle(fold_train)
        for qi, rows, pos in fold_train:
            logits = 30.0 * scores(head, text[qi], views[rows])
            loss = logits.logsumexp(0) - logits[pos.to(device)].logsumexp(0)
            opt.zero_grad()
            loss.backward()
            opt.step()

    new = [evaluate(head, [p], text, views)["mrr"] for p in fold_val]
    all_base += base
    all_head += new
    print(f"{target:24s} {len(base):3d} {np.mean(base):6.3f} {np.mean(new):6.3f}")

print(f"{'ALL UNSEEN':24s} {len(all_base):3d} "
      f"{np.mean(all_base):6.3f} {np.mean(all_head):6.3f}")
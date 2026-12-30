import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import open_clip
import torch
import torch.nn as nn
import torch.nn.functional as F

TRAIN = ["s01", "s02", "s03"]
VAL = ["s04"]
ALPHA = 0.6


def read(path):
    with open(path, newline="") as f:
        return [{k: v.strip() for k, v in r.items()} for r in csv.DictReader(f)]


def seconds(t):
    total = 0.0
    for part in t.split(":"):
        total = total * 60 + float(part)
    return total


class Head(nn.Module):
    def __init__(self, dim=512, hidden=64, dropout=0.1):
        super().__init__()
        self.down = nn.Linear(dim, hidden)
        self.drop = nn.Dropout(dropout)
        self.up = nn.Linear(hidden, dim)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x):
        delta = self.up(self.drop(F.gelu(self.down(x))))
        return F.normalize(x + delta, dim=-1)


def scores(head, q, views):
    sims = torch.einsum("d,nvd->nv", head(q), head(views))
    return ALPHA * sims[:, 0] + (1 - ALPHA) * sims.max(1).values


def make_pairs(queries, sessions, frames, objects, rooms):
    """One (query index, frame rows, positive mask) per query and session."""
    pairs = []
    for qi, q in enumerate(queries):
        is_room = q["type"] == "room"
        labels, key = (rooms, "room") if is_room else (objects, "object")
        for s in sessions:
            rows = [i for i, f in enumerate(frames) if f["session"] == s]
            spans = [(seconds(l["start"]), seconds(l["end"])) for l in labels
                     if l["session"] == s and l[key] == q["target"]]
            pos = [any(a <= int(float(frames[i]["video_seconds"])) <= b for a, b in spans)
                   for i in rows]
            if any(pos):
                pairs.append((qi, rows, torch.tensor(pos)))
    return pairs


@torch.no_grad()
def evaluate(head, pairs, text, views):
    head.eval()
    rr, hit1, hit5 = [], [], []
    for qi, rows, pos in pairs:
        order = scores(head, text[qi], views[rows]).argsort(descending=True)
        rank = pos.to(order.device)[order].nonzero()[0].item() + 1
        rr.append(1 / rank)
        hit1.append(rank <= 1)
        hit5.append(rank <= 5)
    return {"mrr": float(np.mean(rr)), "r1": float(np.mean(hit1)),
            "r5": float(np.mean(hit5))}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=0.1)
    p.add_argument("--scale", type=float, default=30.0)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    frames = read("data/frames.csv")
    objects = read("data/labels/objects.csv")
    rooms = read("data/labels/rooms.csv")
    queries = read("data/queries.csv" if Path("data/queries.csv").exists()
                   else "data/labels/queries.csv")

    emb = np.load("data/embeddings/tiled.npy")
    assert len(emb) == len(frames), "embeddings and frames.csv differ; rerun embed.py"
    views = F.normalize(torch.from_numpy(emb).float(), dim=-1).to(device)

    model, _, _ = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained="laion2b_s34b_b79k")
    tokenizer = open_clip.get_tokenizer("ViT-B-32")
    model.eval()
    with torch.no_grad():
        text = F.normalize(
            model.encode_text(tokenizer([q["query"] for q in queries])), dim=-1
        ).to(device)

    train = make_pairs(queries, TRAIN, frames, objects, rooms)
    val = make_pairs(queries, VAL, frames, objects, rooms)
    print(f"train pairs: {len(train)}, val pairs: {len(val)}")

    head = Head(hidden=args.hidden).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=args.wd)

    out = Path("results/projection")
    out.mkdir(parents=True, exist_ok=True)
    name = f"h{args.hidden}_lr{args.lr}_wd{args.wd}_s{args.scale}_seed{args.seed}"

    base = evaluate(head, val, text, views)
    best = {"epoch": 0, "val": base}
    torch.save(head.state_dict(), out / f"{name}.pt")
    print("epoch 0 (baseline) val:", base)

    for epoch in range(1, args.epochs + 1):
        head.train()
        random.shuffle(train)
        total = 0.0
        for qi, rows, pos in train:
            logits = args.scale * scores(head, text[qi], views[rows])
            loss = logits.logsumexp(0) - logits[pos.to(device)].logsumexp(0)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()

        metrics = evaluate(head, val, text, views)
        if metrics["mrr"] > best["val"]["mrr"]:
            best = {"epoch": epoch, "val": metrics}
            torch.save(head.state_dict(), out / f"{name}.pt")
        if epoch % 10 == 0:
            print(f"epoch {epoch:3d} loss {total / len(train):.3f} "
                  f"train MRR {evaluate(head, train, text, views)['mrr']:.3f} "
                  f"val MRR {metrics['mrr']:.3f}")

    result = {"args": vars(args), "baseline_val": base, "best": best}
    (out / f"{name}.json").write_text(json.dumps(result, indent=2))
    print("best:", best)


if __name__ == "__main__":
    main()
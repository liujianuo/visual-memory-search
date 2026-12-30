import csv
import random
import sys
from pathlib import Path

import numpy as np
import open_clip
import torch
import torch.nn.functional as F

sys.path.append("src/train")
from projection_head import TRAIN, Head, make_pairs, read, scores

TEST = ["s05", "s06"]
OUT = Path("results/test_head")
if OUT.exists():
    sys.exit("results/test_head exists; the test has already been run")

device = "cuda" if torch.cuda.is_available() else "cpu"
frames = read("data/frames.csv")
objects = read("data/labels/objects.csv")
rooms = read("data/labels/rooms.csv")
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

pooled = {}
for qi, rows, pos in make_pairs(queries, TEST, frames, objects, rooms):
    pooled[qi] = True
all_rows = [i for i, f in enumerate(frames) if f["session"] in TEST]


def positives(q):
    labels, key = (rooms, "room") if q["type"] == "room" else (objects, "object")
    spans = [(l["session"], seconds(l["start"]), seconds(l["end"]))
             for l in labels if l["session"] in TEST and l[key] == q["target"]]
    return [any(frames[i]["session"] == s
                and a <= int(float(frames[i]["video_seconds"])) <= b
                for s, a, b in spans) for i in all_rows]


def seconds(t):
    total = 0
    for part in t.split(":"):
        total = total * 60 + int(part)
    return total


@torch.no_grad()
def rr(head, qi):
    head.eval()
    order = scores(head, text[qi], views[all_rows]).argsort(descending=True).cpu()
    pos = torch.tensor(positives(queries[qi]))
    return 1 / (pos[order].nonzero()[0].item() + 1)


def fit_without(target):
    random.seed(0)
    torch.manual_seed(0)
    pairs = [p for p in train if queries[p[0]]["target"] != target]
    head = Head().to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=0.1)
    for _ in range(5):
        head.train()
        random.shuffle(pairs)
        for qi, rows, pos in pairs:
            logits = 30.0 * scores(head, text[qi], views[rows])
            loss = logits.logsumexp(0) - logits[pos.to(device)].logsumexp(0)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return head


plain = Head().to(device)
known = Head().to(device)
known.load_state_dict(torch.load(
    "results/projection/h64_lr0.001_wd0.1_s30.0_seed0.pt", map_location=device))

held, results = {}, []
for qi in pooled:
    q = queries[qi]
    t = q["target"]
    if t not in held:
        held[t] = fit_without(t)
    results.append({"query": q["query"], "target": t, "type": q["type"],
                    "base": rr(plain, qi), "known": rr(known, qi),
                    "unseen": rr(held[t], qi)})

OUT.mkdir(parents=True)
with open(OUT / "ranks.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=results[0].keys())
    w.writeheader()
    w.writerows(results)

lines = []
rng = np.random.default_rng(0)
for group in ["object", "room", "all"]:
    rows = [r for r in results if group in ("all", r["type"])]
    lines.append(f"{group} (n={len(rows)}): " + "  ".join(
        f"{k} {np.mean([r[k] for r in rows]):.3f}"
        for k in ["base", "known", "unseen"]))
    names = sorted({r["target"] for r in rows})
    for k in ["known", "unseen"]:
        diffs = {t: [r[k] - r["base"] for r in rows if r["target"] == t]
                 for t in names}
        boot = [np.mean(np.concatenate(
            [diffs[t] for t in rng.choice(names, len(names))]))
            for _ in range(10000)]
        lo, hi = np.percentile(boot, [2.5, 97.5])
        mean = np.mean([r[k] - r["base"] for r in rows])
        lines.append(f"  {k} - base: {mean:+.3f} [{lo:+.3f}, {hi:+.3f}]")

summary = "\n".join(lines)
(OUT / "summary.txt").write_text(summary + "\n")
print(summary)
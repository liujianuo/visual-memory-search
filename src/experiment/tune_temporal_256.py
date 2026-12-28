import csv
import itertools

import numpy as np
import open_clip
import torch

SESSION, ALPHA = "s04", 0.6


def read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def seconds(text):
    minutes, secs = text.strip().split(":")
    return 60 * int(minutes) + int(secs)


frames = read("data/frames.csv")
rows = [i for i, r in enumerate(frames) if r["session"] == SESSION]
times = [float(frames[i]["video_seconds"]) for i in rows]
emb = np.load("data/embeddings/tiled.npy")
assert len(emb) == len(frames), "Rerun embed.py"
emb = emb[rows]
all_emb = np.load("data/embeddings/tiled.npy")
fit = [i for i, r in enumerate(frames) if r["session"] in ["s01", "s02", "s03"]]
_, _, vt = np.linalg.svd(all_emb[fit].reshape(-1, 512), full_matrices=False)
basis = vt[:256].T


def normalize(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


emb = normalize(emb @ basis)

ranges = {}
for r in read("data/labels/objects.csv"):
    if r["session"] == SESSION and r["start"]:
        ranges.setdefault(r["object"], []).append((seconds(r["start"]), seconds(r["end"])))

# the latest sighting of each object, merging ranges less than 3 s apart
latest = {}
for name, spans in ranges.items():
    spans.sort()
    start, end = spans[0]
    for a, b in spans[1:]:
        start, end = (start, max(end, b)) if a - end <= 2 else (a, b)
    latest[name] = (start, end)

cases = [(q["query"], latest[q["target"]]) for q in read("data/labels/queries.csv")
         if q["type"] == "object" and q["target"] in latest]
cases += [(r["query"], None) for r in read("data/labels/negatives_val.csv")]

model, _, _ = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
model.eval()
tokenizer = open_clip.get_tokenizer("ViT-B-32")
with torch.inference_mode():
    text = model.encode_text(tokenizer([c[0] for c in cases]))
    text = (text / text.norm(dim=-1, keepdim=True)).numpy()
text = normalize(text @ basis)
scores = []
for vec in text:
    sims = emb @ vec
    scores.append(ALPHA * sims[:, 0] + (1 - ALPHA) * sims.max(axis=1))


def answer(s, threshold, margin, min_frames):
    cutoff = threshold if margin is None else max(threshold, s.max() - margin)
    events = []
    for j in np.flatnonzero(s >= cutoff):  # frames are in time order
        if events and times[j] - times[events[-1][-1]] <= 2.5:
            events[-1].append(j)
        else:
            events.append([j])
    events = [e for e in events if len(e) >= min_frames]
    return times[max(events[-1], key=lambda j: s[j])] if events else None


table = []
thresholds = np.round(np.arange(0.18, 0.451, 0.005), 3)
for t, m, k in itertools.product(thresholds, [None, 0.005, 0.01, 0.02, 0.03], [1, 2]):
    wrong = missed = false_pos = 0
    for (query, truth), s in zip(cases, scores):
        got = answer(s, t, m, k)
        if truth is None:
            false_pos += got is not None
        elif got is None:
            missed += 1
        elif not truth[0] <= int(got) <= truth[1]:
            wrong += 1
    present = sum(c[1] is not None for c in cases)
    absent = len(cases) - present
    error = ((wrong + missed) / present + false_pos / absent) / 2
    table.append({"threshold": float(t), "margin": m, "min_frames": k, "error": round(error, 3),
                  "wrong": wrong, "missed": missed, "false_pos": false_pos,
                  "present": present, "absent": absent})

table.sort(key=lambda r: (r["error"], r["false_pos"], -r["threshold"]))
for row in table[:8]:
    print(row)
with open("results/temporal_s04_256.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(table[0]))
    writer.writeheader()
    writer.writerows(table)
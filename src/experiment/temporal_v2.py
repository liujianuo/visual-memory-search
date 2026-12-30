"""Usage: temporal_v2.py tune   |   temporal_v2.py test s05"""
import csv
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import open_clip
import torch

ALPHA = 0.6
FROZEN = Path("results/temporal_v2_frozen.json")
BACKGROUND = ["a photo of a room", "a wall", "a floor", "a table", "a chair",
              "a window", "a shelf", "furniture", "a blurry photo"]


def read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def seconds(text):
    minutes, secs = text.strip().split(":")
    return 60 * int(minutes) + int(secs)


mode = sys.argv[1]
sessions = ["s04"] if mode == "tune" else sys.argv[2:]
assert mode in ("tune", "test") and sessions, __doc__
out = Path(f"results/temporal_v2_{mode}_{'-'.join(sessions)}.csv")
if mode == "test" and out.exists():
    raise SystemExit(f"{out} exists: this test has already been run")

frames = read("data/frames.csv")
emb = np.load("data/embeddings/tiled.npy")
assert len(emb) == len(frames), "Rerun embed.py"
rows = [i for i, r in enumerate(frames) if r["session"] in sessions]
assert {frames[i]["session"] for i in rows} == set(sessions), "A session has no frames"
emb = emb[rows]
sess = np.array([frames[i]["session"] for i in rows])
times = np.array([float(frames[i]["video_seconds"]) for i in rows])
objects = read("data/labels/objects.csv")


def latest_sighting(name):
    spans = sorted((r["session"], seconds(r["start"]), seconds(r["end"])) for r in objects
                   if r["object"] == name and r["session"] in sessions and r["start"])
    if not spans:
        return None
    s0, start, end = spans[0]
    for s, a, b in spans[1:]:
        if s == s0 and a - end <= 2:
            end = max(end, b)
        else:
            s0, start, end = s, a, b
    return s0, start, end


negatives = "negatives_val" if mode == "tune" else "negatives_test"
cases = [(q["query"], latest_sighting(q["target"]))
         for q in read("data/labels/queries.csv") if q["type"] == "object"]
cases = [c for c in cases if c[1]]
present = len(cases)
cases += [(r["query"], None) for r in read(f"data/labels/{negatives}.csv")]
absent = len(cases) - present
assert present and absent, "Need both present and absent cases"

model, _, _ = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
model.eval()
tokenizer = open_clip.get_tokenizer("ViT-B-32")


def score(texts):
    with torch.inference_mode():
        v = model.encode_text(tokenizer(texts))
        v = (v / v.norm(dim=-1, keepdim=True)).numpy()
    sims = emb @ v.T  # (frames, views, texts)
    return (ALPHA * sims[:, 0] + (1 - ALPHA) * sims.max(axis=1)).T


raw = score([c[0] for c in cases])          # (cases, frames)
background = score(BACKGROUND).max(axis=0)  # (frames,)

# percent rise of each frame above the average of the frames around it
rise = {}
for window in [10, 20, 40]:
    near = [(sess == sess[j]) & (np.abs(times - times[j]) <= window / 2) for j in range(len(rows))]
    average = np.stack([raw[:, m].mean(axis=1) for m in near], axis=1)
    rise[window] = raw / average - 1


def latest_event(match, strength, min_frames):
    events = []
    for j in np.flatnonzero(match):
        if events and sess[j] == sess[events[-1][-1]] and times[j] - times[events[-1][-1]] <= 2.5:
            events[-1].append(j)
        else:
            events.append([j])
    events = [e for e in events if len(e) >= min_frames]
    return max(events[-1], key=lambda j: strength[j]) if events else None


def threshold_rule(s, threshold, margin, min_frames):
    cutoff = threshold if margin is None else max(threshold, s.max() - margin)
    return latest_event(s >= cutoff, s, min_frames)


def predict(method, n, p):
    if method in ("original", "raw"):
        return threshold_rule(raw[n], *p)
    if method == "background":
        return threshold_rule(raw[n] - background, *p)
    window, min_rise, floor, min_frames = p  # spike
    return latest_event((rise[window][n] >= min_rise) & (raw[n] >= floor), raw[n], min_frames)


def evaluate(method, p):
    counts = dict.fromkeys(["correct", "wrong", "missed", "false_pos", "correct_reject"], 0)
    for n, (_, truth) in enumerate(cases):
        j = predict(method, n, p)
        if truth is None:
            counts["correct_reject" if j is None else "false_pos"] += 1
        elif j is None:
            counts["missed"] += 1
        else:
            hit = sess[j] == truth[0] and truth[1] <= int(times[j]) <= truth[2]
            counts["correct" if hit else "wrong"] += 1
    error = ((counts["wrong"] + counts["missed"]) / present + counts["false_pos"] / absent) / 2
    return {"method": method, "params": json.dumps(p), "error": round(error, 3), **counts}


def grid(*values):
    return [list(p) for p in itertools.product(*values)]


if mode == "tune":
    grids = {
        "raw": grid(np.round(np.arange(0.18, 0.321, 0.005), 3).tolist(),
                    [None, 0.01, 0.02, 0.03], [1, 2]),
        "background": grid(np.round(np.arange(-0.10, 0.101, 0.005), 3).tolist(),
                           [None, 0.01, 0.02, 0.03], [1, 2]),
        "spike": grid([10, 20, 40], [0.02, 0.04, 0.06, 0.08, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40],
                      [0.0, 0.20, 0.22, 0.24, 0.26], [1, 2]),
    }
    table, frozen = [], {"original": [0.245, None, 2]}
    for method, settings in grids.items():
        results = [evaluate(method, p) for p in settings]
        best = min(results, key=lambda r: (r["error"], r["false_pos"]))
        frozen[method] = json.loads(best["params"])
        print(f"{len(settings)} settings tried\n  {best}")
        table += results
    FROZEN.parent.mkdir(exist_ok=True)
    FROZEN.write_text(json.dumps(frozen, indent=2))
else:
    table = [evaluate(method, p) for method, p in json.loads(FROZEN.read_text()).items()]
    for row in table:
        print(row)

with open(out, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(table[0]))
    writer.writeheader()
    writer.writerows(table)
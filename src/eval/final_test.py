import csv
from pathlib import Path

import numpy as np
import open_clip
import torch

TRAIN, TEST, HISTORY = ["s01", "s02", "s03"], ["s05", "s06"], ["s01", "s02", "s03", "s04"]
UNFAMILIAR = ["unf_4", "unf_5", "unf_6", "unf_7"]
ALPHA, DIM, DEDUP, BEEN_HERE = 0.6, 256, 0.98, 0.850
TEMPORAL = {256: (0.395, 0.02, 2), 512: (0.245, None, 2)}  # threshold, margin, min frames
OUT = Path("results/test")


def read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def write(name, table):
    with open(OUT / name, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)


def seconds(text):
    minutes, secs = text.strip().split(":")
    return 60 * int(minutes) + int(secs)


def normalize(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


if OUT.exists():
    raise SystemExit(f"{OUT} exists: the test has already been run")

frames = read("data/frames.csv")
tiled = np.load("data/embeddings/tiled.npy")
assert len(tiled) == len(frames), "Rerun embed.py"
session = [r["session"] for r in frames]
time = [float(r["video_seconds"]) for r in frames]
keys = [(s, int(t)) for s, t in zip(session, time)]


def rows_of(names):
    return [i for i, s in enumerate(session) if s in names]


_, _, vt = np.linalg.svd(tiled[rows_of(TRAIN)].reshape(-1, 512), full_matrices=False)
basis = vt[:DIM].T
emb = {512: tiled, 256: normalize(tiled @ basis)}

objects = read("data/labels/objects.csv")
rooms = read("data/labels/rooms.csv")
relevant = {}
for table, column in [(objects, "object"), (rooms, "room")]:
    for r in table:
        if r["start"]:
            span = range(seconds(r["start"]), seconds(r["end"]) + 1)
            relevant.setdefault(r[column], set()).update((r["session"], t) for t in span)

queries = read("data/labels/queries.csv")
negatives = [r["query"] for r in read("data/labels/negatives_test.csv")]
model, _, _ = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
model.eval()
tokenizer = open_clip.get_tokenizer("ViT-B-32")


def encode(texts):
    with torch.inference_mode():
        v = normalize(model.encode_text(tokenizer(texts)).numpy())
    return {512: v, 256: normalize(v @ basis)}


text = encode([q["query"] for q in queries])
neg_text = encode(negatives)


def score(rows, vec, dim, alpha):
    sims = emb[dim][rows] @ vec
    return alpha * sims[:, 0] + (1 - alpha) * sims.max(axis=1)


# ---------- 1. retrieval ----------
test_rows = rows_of(TEST)
kept = []
for i in test_rows:
    if not kept or session[kept[-1]] != session[i] or tiled[i, 0] @ tiled[kept[-1], 0] < DEDUP:
        kept.append(i)

# name: (rows, dims, alpha). alpha 1 = full frame, 0 = tiled
methods = {"full_512": (test_rows, 512, 1.0), "tiled_512": (test_rows, 512, 0.0),
           "blend_512": (test_rows, 512, ALPHA), "main": (kept, DIM, ALPHA)}
used = [n for n, q in enumerate(queries)
        if any(keys[i] in relevant.get(q["target"], set()) for i in test_rows)]
ranks, detail = {}, []
for name, (rows, dim, alpha) in methods.items():
    ranks[name] = []
    for n in used:
        order = np.argsort(-score(rows, text[dim][n], dim, alpha))
        rank = next((k for k, j in enumerate(order, 1)
                     if keys[rows[j]] in relevant[queries[n]["target"]]), np.inf)
        ranks[name].append(rank)
        detail.append({**queries[n], "method": name, "rank": rank})

rng = np.random.default_rng(0)
metrics = {"R@1": lambda r: (r <= 1) * 1.0, "R@5": lambda r: (r <= 5) * 1.0, "MRR": lambda r: 1 / r}
summary = []
for group in ["object", "room", "all"]:
    members = {}
    for pos, n in enumerate(used):
        if group in (queries[n]["type"], "all"):
            members.setdefault(queries[n]["target"], []).append(pos)
    members = list(members.values())
    everyone = np.concatenate(members)
    draws = [np.concatenate([members[j] for j in rng.integers(len(members), size=len(members))])
             for _ in range(10000)]
    for metric, f in metrics.items():
        values = {name: f(np.array(r, dtype=float)) for name, r in ranks.items()}
        values["main-full_512"] = values["main"] - values["full_512"]
        for name, v in values.items():
            low, high = np.percentile([v[d].mean() for d in draws], [2.5, 97.5])
            summary.append({"group": group, "metric": metric, "method": name,
                            "value": round(float(v[everyone].mean()), 3),
                            "low": round(float(low), 3), "high": round(float(high), 3),
                            "queries": len(everyone), "targets": len(members)})


# ---------- 2. temporal ----------
def answer(rows, s, threshold, margin, min_frames):
    cutoff = threshold if margin is None else max(threshold, s.max() - margin)
    events = []
    for j in np.flatnonzero(s >= cutoff):
        if (events and session[rows[j]] == session[rows[events[-1][-1]]]
                and time[rows[j]] - time[rows[events[-1][-1]]] <= 2.5):
            events[-1].append(j)
        else:
            events.append([j])
    events = [e for e in events if len(e) >= min_frames]
    return rows[max(events[-1], key=lambda j: s[j])] if events else None


def latest_sighting(name, names):
    """(session, start, end) of the last sighting; sessions are in time order."""
    spans = sorted((r["session"], seconds(r["start"]), seconds(r["end"])) for r in objects
                   if r["object"] == name and r["session"] in names and r["start"])
    if not spans:
        return None
    sess, start, end = spans[0]
    for s, a, b in spans[1:]:
        if s == sess and a - end <= 2:
            end = max(end, b)
        else:
            sess, start, end = s, a, b
    return sess, start, end


temporal = []
# "session": search one test session (as tuned). "history": search s01-s06 at once.
scopes = [("session", ["s05"]), ("session", ["s06"]), ("history", HISTORY + TEST)]
for scope, names in scopes:
    rows = rows_of(names)
    for dim, setting in TEMPORAL.items():
        cases = [(q["query"], text[dim][n], latest_sighting(q["target"], names))
                 for n, q in enumerate(queries) if q["type"] == "object"]
        cases = [c for c in cases if c[2]]
        cases += [(query, neg_text[dim][n], None) for n, query in enumerate(negatives)]
        for query, vec, truth in cases:
            got = answer(rows, score(rows, vec, dim, ALPHA), *setting)
            if truth is None:
                outcome = "correct_reject" if got is None else "false_positive"
            elif got is None:
                outcome = "missed"
            else:
                sess, start, end = truth
                hit = session[got] == sess and start <= int(time[got]) <= end
                outcome = "correct" if hit else "wrong"
            temporal.append({"scope": scope, "searched": "+".join(names), "dim": dim,
                             "query": query, "outcome": outcome,
                             "frame": "" if got is None else frames[got]["frame_id"]})


# ---------- 3. been here? ----------
def room_of(i):
    for r in rooms:
        if r["session"] == session[i] and seconds(r["start"]) <= int(time[i]) <= seconds(r["end"]):
            return r["room"]


full = emb[DIM][:, 0]
history = rows_of(HISTORY)
familiar = [i for i in test_rows if room_of(i) != "transition"]
unfamiliar = rows_of(UNFAMILIAR)
sims = full @ full[history].T
best = sims.max(axis=1)
missed = float(np.mean(best[familiar] < BEEN_HERE))
false_pos = float(np.mean(best[unfamiliar] >= BEEN_HERE))
right = float(np.mean([room_of(history[sims[i].argmax()]) == room_of(i) for i in familiar]))

# ---------- report ----------
OUT.mkdir(parents=True)
write("retrieval_ranks.csv", detail)
write("retrieval_summary.csv", summary)
write("temporal.csv", temporal)

lines = [f"Frames kept after dedup: {len(kept)}/{len(test_rows)}", "", "RETRIEVAL (value [95% CI])"]
lines += [f"{r['group']:6} {r['metric']:4} {r['method']:14} {r['value']:+.3f} "
          f"[{r['low']:+.3f}, {r['high']:+.3f}]" for r in summary]
lines += ["", "TEMPORAL"]
for scope in ["session", "history"]:
    for dim in TEMPORAL:
        out = [r["outcome"] for r in temporal if r["scope"] == scope and r["dim"] == dim]
        counts = {k: out.count(k) for k in
                  ["correct", "wrong", "missed", "false_positive", "correct_reject"]}
        lines.append(f"{scope:8} {dim}: {counts}")
lines += ["", "BEEN HERE",
          f"missed {missed:.3f} of {len(familiar)} familiar frames",
          f"false positives {false_pos:.3f} of {len(unfamiliar)} unfamiliar frames",
          f"best match in right room {right:.3f}"]
for name in UNFAMILIAR:
    lines.append(f"  {name}: accepted {np.mean(best[rows_of([name])] >= BEEN_HERE):.3f}")
report = "\n".join(lines)
print(report)
(OUT / "summary.txt").write_text(report + "\n")
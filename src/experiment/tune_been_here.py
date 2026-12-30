import csv

import numpy as np


def read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def seconds(text):
    minutes, secs = text.strip().split(":")
    return 60 * int(minutes) + int(secs)


def normalize(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


frames = read("data/frames.csv")
emb = np.load("data/embeddings/tiled.npy")
assert len(emb) == len(frames), "Rerun embed.py"
session = np.array([r["session"] for r in frames])

history = np.flatnonzero(np.isin(session, ["s01", "s02", "s03"]))
_, _, vt = np.linalg.svd(emb[history].reshape(-1, 512), full_matrices=False)
full = normalize(emb[:, 0] @ vt[:256].T)

rooms = read("data/labels/rooms.csv")


def room_of(i):
    t = int(float(frames[i]["video_seconds"]))
    for r in rooms:
        if r["session"] == session[i] and seconds(r["start"]) <= t <= seconds(r["end"]):
            return r["room"]


familiar = [i for i in np.flatnonzero(session == "s04") if room_of(i) != "transition"]
unfamiliar = np.flatnonzero(np.isin(session, ["unf_1", "unf_2", "unf_3"]))
assert familiar and len(unfamiliar), "Missing s04 or unf frames"

sims = full @ full[history].T
best = sims.max(axis=1)

table = []
for t in np.round(np.arange(0.30, 0.996, 0.005), 3):
    missed = float(np.mean(best[familiar] < t))
    false_pos = float(np.mean(best[unfamiliar] >= t))
    table.append(((missed + false_pos) / 2, -t, missed, false_pos))
error, t, missed, false_pos = min(table)
print(f"threshold {-t:.3f}  balanced error {error:.3f}  missed {missed:.3f}  false pos {false_pos:.3f}")

right = [room_of(history[sims[i].argmax()]) == room_of(i) for i in familiar]
print(f"best match is the right room: {np.mean(right):.3f} of {len(familiar)} familiar frames")
for name, group in [("familiar", familiar), ("unfamiliar", unfamiliar)]:
    print(name, "similarity percentiles 10/50/90:", np.percentile(best[group], [10, 50, 90]).round(3))
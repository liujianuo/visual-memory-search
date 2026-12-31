import csv
import os
import sys
import tempfile
import time
from pathlib import Path

import faiss
import numpy as np
import open_clip
import torch

sys.path.append("src/train")
from projection_head import read

TEST = ["s05", "s06"]
SIZES = [1000, 10000, 30000, None]  # distractor frames; None = all
CORES = os.cpu_count()

frames = read("data/frames.csv")
objects = read("data/labels/objects.csv")
rooms = read("data/labels/rooms.csv")
queries = read("data/labels/queries.csv")
mine = np.load("data/embeddings/tiled.npy")
test_rows = [i for i, f in enumerate(frames) if f["session"] in TEST]
OWN = len(test_rows)


def seconds(t):
    total = 0
    for part in t.split(":"):
        total = total * 60 + int(part)
    return total


def positives(q):
    labels, key = (rooms, "room") if q["type"] == "room" else (objects, "object")
    spans = [(l["session"], seconds(l["start"]), seconds(l["end"]))
             for l in labels if l["session"] in TEST and l[key] == q["target"]]
    return {n for n, i in enumerate(test_rows)
            if any(frames[i]["session"] == s
                   and a <= int(float(frames[i]["video_seconds"])) <= b
                   for s, a, b in spans)}


model, _, _ = open_clip.create_model_and_transforms(
    "ViT-B-32", pretrained="laion2b_s34b_b79k")
model.eval()
tokenizer = open_clip.get_tokenizer("ViT-B-32")
with torch.no_grad():
    t = model.encode_text(tokenizer([q["query"] for q in queries]))
    text = (t / t.norm(dim=-1, keepdim=True)).numpy().astype("float32")
pos = [positives(q) for q in queries]
keep = [i for i, p in enumerate(pos) if p]
text, pos = text[keep], [pos[i] for i in keep]

# own test frames first, then distractor frames in seed-0 order
files = sorted(p for p in Path("data/distractors").glob("*.npy")
               if not p.name.endswith(".tmp.npy"))
other = np.concatenate([np.load(p) for p in files])
order = np.random.default_rng(0).permutation(len(other))
data = np.empty((OWN + len(other), 10, 512), dtype="float32")
data[:OWN] = mine[test_rows]
data[OWN:] = other[order]
total_other = len(other)
del other

fit_rows = [i for i, f in enumerate(frames) if f["session"] in ["s01", "s02", "s03"]]
_, _, vt = np.linalg.svd(mine[fit_rows].reshape(-1, 512), full_matrices=False)
basis = vt[:256].astype("float32")


def unit(x):
    x /= np.linalg.norm(x, axis=-1, keepdims=True)
    return x


def top_frames(index, q):
    """Top 10 distinct frames; each frame owns 10 consecutive vectors."""
    _, ids = index.search(q, 100)
    best = []
    for i in ids[0]:
        if i >= 0 and i // 10 not in best:
            best.append(int(i // 10))
            if len(best) == 10:
                break
    return best


out = Path("results/speed")
out.mkdir(parents=True, exist_ok=True)
tmp = Path(tempfile.mkdtemp()) / "index.faiss"
fields = ["dim", "vectors", "index", "setting", "build_s", "size_mb",
          "median_ms", "p95_ms", "recall10_vs_exact", "hit10"]
with open(out / "benchmark.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()

    for dim in [512, 256]:
        if dim == 512:
            x, q = data.reshape(-1, 512), text
        else:
            x = unit(data.reshape(-1, 512) @ basis.T)
            q = unit(text @ basis.T)

        for size in SIZES:
            n = total_other if size is None else size
            xs = x[:(OWN + n) * 10]
            nv = len(xs)
            nlist = int(2 * nv ** 0.5)
            exact = None

            for kind in ["flat", "sq8", "ivf", "hnsw"]:
                faiss.omp_set_num_threads(CORES)
                start = time.perf_counter()
                if kind == "flat":
                    index = faiss.IndexFlatIP(dim)
                elif kind == "sq8":
                    index = faiss.IndexScalarQuantizer(
                        dim, faiss.ScalarQuantizer.QT_8bit,
                        faiss.METRIC_INNER_PRODUCT)
                elif kind == "ivf":
                    index = faiss.IndexIVFFlat(
                        faiss.IndexFlatIP(dim), dim, nlist,
                        faiss.METRIC_INNER_PRODUCT)
                else:
                    index = faiss.IndexHNSWFlat(dim, 32, faiss.METRIC_INNER_PRODUCT)
                if not index.is_trained:
                    sample = np.random.default_rng(0).choice(
                        nv, min(nv, 50 * nlist), replace=False)
                    index.train(xs[sample])
                index.add(xs)
                build = time.perf_counter() - start
                faiss.write_index(index, str(tmp))
                size_mb = tmp.stat().st_size / 1e6
                tmp.unlink()

                faiss.omp_set_num_threads(1)  # time single-thread queries
                settings = {"ivf": [1, 4, 16, 64], "hnsw": [128, 256, 512]}.get(kind, [0])
                for setting in settings:
                    if kind == "ivf":
                        index.nprobe = setting
                    if kind == "hnsw":
                        index.hnsw.efSearch = setting
                    top_frames(index, q[:1])  # warm-up
                    times, found = [], []
                    for rep in range(3):
                        for i in range(len(q)):
                            start = time.perf_counter()
                            top = top_frames(index, q[i:i + 1])
                            times.append((time.perf_counter() - start) * 1000)
                            if rep == 0:
                                found.append(top)
                    if kind == "flat":
                        exact = found
                    row = {
                        "dim": dim, "vectors": nv, "index": kind,
                        "setting": setting, "build_s": round(build, 2),
                        "size_mb": round(size_mb, 1),
                        "median_ms": round(float(np.median(times)), 3),
                        "p95_ms": round(float(np.percentile(times, 95)), 3),
                        "recall10_vs_exact": round(float(np.mean(
                            [len(set(a) & set(b)) / 10
                             for a, b in zip(found, exact)])), 4),
                        "hit10": round(float(np.mean(
                            [bool(set(a) & p) for a, p in zip(found, pos)])), 4),
                    }
                    writer.writerow(row)
                    f.flush()
                    print("  ".join(f"{k}={v}" for k, v in row.items()), flush=True)
                del index
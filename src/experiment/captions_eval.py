import csv
import json
import sys
from pathlib import Path

import numpy as np
import open_clip
import torch
import torch.nn.functional as F

sys.path.extend(["src", "src/train"])
from caption import distractor_ids
from projection_head import read

OUT = Path("results/captions")
if OUT.exists():
    sys.exit("results/captions exists; the test has already been run")

device = "cuda" if torch.cuda.is_available() else "cpu"
frames = read("data/frames.csv")
objects = read("data/labels/objects.csv")
rooms = read("data/labels/rooms.csv")
queries = read("data/labels/queries.csv")
captions = {r["id"]: r["caption"] for r in read("data/captions/captions.csv")}
mine = np.load("data/embeddings/tiled.npy")

files = sorted(p for p in Path("data/distractors").glob("*.npy")
               if not p.name.endswith(".tmp.npy"))
where = {(p.stem, s): (p, s) for p in files
         for s in range(len(np.load(p, mmap_mode="r")))}
ids = distractor_ids()
loaded = {p: np.load(p, mmap_mode="r") for p in files}
other = np.stack([loaded[where[k][0]][where[k][1]] for k in ids])

model, _, _ = open_clip.create_model_and_transforms(
    "ViT-B-32", pretrained="laion2b_s34b_b79k")
model = model.to(device).eval()
tokenizer = open_clip.get_tokenizer("ViT-B-32")


@torch.no_grad()
def encode(texts):
    return torch.cat([F.normalize(model.encode_text(
        tokenizer(texts[i:i + 256]).to(device)), dim=-1)
        for i in range(0, len(texts), 256)])


own_caps = [captions[f["path"]] for f in frames]
far_caps = [captions[f"{u}:{s}"] for u, s in ids]
unique = sorted(set(own_caps + far_caps))
index = {c: i for i, c in enumerate(unique)}
cap_emb = encode(unique)
text = encode([q["query"] for q in queries])
print(f"{len(own_caps) + len(far_caps)} captions, {len(unique)} unique")

fit_rows = [i for i, f in enumerate(frames) if f["session"] in ["s01", "s02", "s03"]]
_, _, vt = np.linalg.svd(mine[fit_rows].reshape(-1, 512), full_matrices=False)
basis = torch.from_numpy(vt[:256].copy()).float().to(device)


def reduce(x):
    return F.normalize(x @ basis.T, dim=-1)


@torch.no_grad()
def image_scores(emb):
    v = torch.from_numpy(np.ascontiguousarray(emb)).to(device)
    full = torch.einsum("qd,nd->qn", text, v[:, 0])
    s = torch.einsum("qd,nvd->qnv", reduce(text), reduce(v))
    blend = 0.6 * s[:, :, 0] + 0.4 * s.amax(2)
    return {"full": full.cpu().numpy(), "blend256": blend.cpu().numpy()}


def caption_scores(caps):
    # score each unique caption once, so identical captions tie exactly
    s = (text @ cap_emb.T).cpu().numpy()
    return s[:, [index[c] for c in caps]]


def seconds(t):
    total = 0
    for part in t.split(":"):
        total = total * 60 + int(part)
    return total


def positives(q, rows, sessions):
    labels, key = (rooms, "room") if q["type"] == "room" else (objects, "object")
    spans = [(l["session"], seconds(l["start"]), seconds(l["end"]))
             for l in labels if l["session"] in sessions and l[key] == q["target"]]
    return np.array([any(frames[i]["session"] == s
                         and a <= int(float(frames[i]["video_seconds"])) <= b
                         for s, a, b in spans) for i in rows])


def z(x):
    return (x - x.mean()) / x.std()


def split(sessions, far_slice):
    rows = [i for i, f in enumerate(frames) if f["session"] in sessions]
    own = image_scores(mine[rows])
    own["caption"] = caption_scores([own_caps[i] for i in rows])
    far = image_scores(other[far_slice])
    far["caption"] = caption_scores(far_caps[far_slice])
    pos = [positives(q, rows, sessions) for q in queries]
    return own, far, pos


def evaluate(data, method, n, w=None):
    own, far, pos = data
    out = {}
    for qi, p in enumerate(pos):
        if not p.any():
            continue
        if method.endswith("+cap"):
            base = method[:-4]
            a = np.concatenate([own[base][qi], far[base][qi][:n]])
            b = np.concatenate([own["caption"][qi], far["caption"][qi][:n]])
            s = w * z(a) + (1 - w) * z(b)
        else:
            s = np.concatenate([own[method][qi], far[method][qi][:n]])
        neg = np.ones(len(s), dtype=bool)
        neg[:len(p)] = ~p
        best = s[:len(p)][p].max()
        out[qi] = 1 + (s[neg] > best).sum() + (s[neg] == best).sum() / 2
    return out


def summary(ranks, group):
    r = np.array([v for qi, v in ranks.items()
                  if group in ("all", queries[qi]["type"])])
    return {"mrr": np.mean(1 / r), "r1": np.mean(r <= 1),
            "r5": np.mean(r <= 5), "r10": np.mean(r <= 10)}


# tune hybrid weights on s04 with the first 2,000 distractors
val = split(["s04"], slice(0, 2000))
weights = {}
for method in ["full+cap", "blend256+cap"]:
    grid = [round(x, 1) for x in np.linspace(0, 1, 11)]
    weights[method] = max(grid, key=lambda w: summary(
        evaluate(val, method, 2000, w), "all")["mrr"])
print("weights on the image score:", weights)

# test on s05/s06 with the other 8,000
test = split(["s05", "s06"], slice(2000, None))
methods = ["full", "blend256", "caption", "full+cap", "blend256+cap"]
results, final = [], {}
for n in [0, 1000, 3000, 8000]:
    for m in methods:
        ranks = evaluate(test, m, n, weights.get(m))
        final[m] = ranks  # ends at the largest n
        for group in ["object", "room", "all"]:
            row = {"method": m, "distractors": n, "group": group,
                   **{k: round(float(v), 4) for k, v in summary(ranks, group).items()}}
            results.append(row)
            print(f"{m:13s} N={n:5d} {group:6s} MRR {row['mrr']:.3f} "
                  f"R@10 {row['r10']:.3f}")

OUT.mkdir(parents=True)
with open(OUT / "results.csv", "w", newline="") as f:
    wr = csv.DictWriter(f, fieldnames=results[0].keys())
    wr.writeheader()
    wr.writerows(results)

# 95% intervals for hybrid minus image only, resampled by target
rng = np.random.default_rng(0)
cis = {}
for m in ["full+cap", "blend256+cap"]:
    diffs = {}
    for qi, rank in final[m].items():
        diffs.setdefault(queries[qi]["target"], []).append(
            1 / rank - 1 / final[m[:-4]][qi])
    names = sorted(diffs)
    boot = [np.mean(np.concatenate(
        [diffs[t] for t in rng.choice(names, len(names))])) for _ in range(10000)]
    mean = np.mean(np.concatenate([diffs[t] for t in names]))
    cis[m] = [float(mean), *map(float, np.percentile(boot, [2.5, 97.5]))]
    print(f"{m} - {m[:-4]} at N=8000: {mean:+.3f} "
          f"[{cis[m][1]:+.3f}, {cis[m][2]:+.3f}]")
(OUT / "weights_and_cis.json").write_text(json.dumps(
    {"weights": {k: float(v) for k, v in weights.items()}, "cis": cis}, indent=2))
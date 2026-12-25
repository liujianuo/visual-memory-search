import argparse
import csv

import numpy as np
import open_clip
import torch

parser = argparse.ArgumentParser()
parser.add_argument("query")
parser.add_argument("--session", default="clutter")
parser.add_argument("--tiles", action="store_true")
parser.add_argument("-k", type=int, default=5)
args = parser.parse_args()

with open("data/frames.csv", newline="") as f:
    frames = list(csv.DictReader(f))
emb = np.load(f"data/embeddings/{'tiled' if args.tiles else 'full'}.npy")
assert len(emb) == len(frames), "Rerun embed.py: it doesn't match frames.csv"

model, _, _ = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
model.eval()
tokenizer = open_clip.get_tokenizer("ViT-B-32")
with torch.inference_mode():
    text = model.encode_text(tokenizer([args.query]))[0]
    text = (text / text.norm()).numpy()

rows = [i for i, r in enumerate(frames) if r["session"] == args.session]
scores = (emb[rows] @ text).max(axis=1)

for j in np.argsort(-scores)[:args.k]:
    r = frames[rows[j]]
    print(f"{scores[j]:.3f}  {float(r['video_seconds']):6.1f}s  {r['path']}")
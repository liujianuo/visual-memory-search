import argparse
import csv

import numpy as np
import open_clip
import torch

parser = argparse.ArgumentParser()
parser.add_argument("query")
parser.add_argument("--sessions", nargs="+", default=["s01", "s02", "s03"])
parser.add_argument("--threshold", type=float, default=0.25)
parser.add_argument("--full", action="store_true", help="skip tiles")
args = parser.parse_args()

with open("data/frames.csv", newline="") as f:
    frames = list(csv.DictReader(f))
emb = np.load(f"data/embeddings/{'full' if args.full else 'tiled'}.npy")
assert len(emb) == len(frames), "Rerun embed.py"

model, _, _ = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
model.eval()
tokenizer = open_clip.get_tokenizer("ViT-B-32")
with torch.inference_mode():
    text = model.encode_text(tokenizer([args.query]))[0]
    text = (text / text.norm()).numpy()

rows = [i for i, r in enumerate(frames) if r["session"] in args.sessions]
scores = dict(zip(rows, (emb[rows] @ text).max(axis=1)))
matches = sorted((i for i in rows if scores[i] >= args.threshold),
                 key=lambda i: frames[i]["recorded_at"])
if not matches:
    raise SystemExit(f"Not found. Best score was {max(scores.values()):.3f}")

# walk back from the latest match while the sighting is continuous
event = [matches[-1]]
for i in reversed(matches[:-1]):
    a, b = frames[i], frames[event[-1]]
    if a["session"] != b["session"] or float(b["video_seconds"]) - float(a["video_seconds"]) > 2.5:
        break
    event.append(i)

best = max(event, key=lambda i: scores[i])
print(f"Last seen {frames[best]['recorded_at']} ({frames[best]['session']})")
print(f"Score {scores[best]:.3f}  {frames[best]['path']}")
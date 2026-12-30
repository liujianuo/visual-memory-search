import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import open_clip
import torch
from PIL import Image
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from embed import square, tiles

OUT = Path("data/distractors")
CHUNK = 16  # frames per GPU batch (160 images with tiles)


class Videos(IterableDataset):
    def __init__(self, paths, preprocess):
        self.paths, self.preprocess = paths, preprocess

    def __iter__(self):
        cv2.setNumThreads(1)
        info = get_worker_info()
        paths = self.paths[info.id::info.num_workers] if info else self.paths
        for path in paths:
            cap = cv2.VideoCapture(str(path))
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            chunk, index, second = [], 0, 0
            while cap.grab():
                if index >= round(second * fps):
                    ok, frame = cap.retrieve()
                    if ok:
                        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                        chunk.append(torch.stack(
                            [self.preprocess(square(v)) for v in [img, *tiles(img)]]))
                    second += 1
                    if len(chunk) == CHUNK:
                        yield path.stem, torch.stack(chunk), False
                        chunk = []
                index += 1
            cap.release()
            yield path.stem, torch.stack(chunk) if chunk else None, True


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()

    uids = set(Path("data/distractor_uids.txt").read_text().split())
    found = {f.stem: f for f in (Path.home() / "ego4d_data").rglob("*.mp4")
             if f.stem in uids}
    OUT.mkdir(parents=True, exist_ok=True)
    todo = [found[u] for u in sorted(found) if not (OUT / f"{u}.npy").exists()]
    print(f"{len(found)}/{len(uids)} videos found, {len(todo)} left to embed")
    if not todo:
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)
    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained="laion2b_s34b_b79k")
    model = model.to(device).eval()
    loader = DataLoader(Videos(todo, preprocess), batch_size=None,
                        num_workers=args.workers)

    parts, done, frames, start = {}, 0, 0, time.time()
    with torch.inference_mode():
        for uid, chunk, last in loader:
            if chunk is not None:
                n, v = chunk.shape[:2]
                emb = model.encode_image(chunk.flatten(0, 1).to(device))
                emb = emb / emb.norm(dim=-1, keepdim=True)
                parts.setdefault(uid, []).append(
                    emb.reshape(n, v, -1).cpu().numpy().astype("float32"))
                frames += n
            if last:
                done += 1
                if uid in parts:
                    tmp = OUT / f"{uid}.tmp.npy"
                    np.save(tmp, np.concatenate(parts.pop(uid)))
                    tmp.rename(OUT / f"{uid}.npy")
                else:
                    print("no frames read:", uid)
                print(f"{done}/{len(todo)} videos, {frames} frames, "
                      f"{frames / (time.time() - start):.1f} frames/s", flush=True)


if __name__ == "__main__":
    main()
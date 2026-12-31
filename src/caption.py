import argparse
import csv
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, IterableDataset, get_worker_info
from transformers import BlipForConditionalGeneration, BlipProcessor

MODEL = "Salesforce/blip-image-captioning-base"
OUT = Path("data/captions/captions.csv")
N_DISTRACTORS = 10000
SEED = 0


def distractor_ids():
    """Seed-0 subset, indexed the same way as scaling.py."""
    files = sorted(p for p in Path("data/distractors").glob("*.npy")
                   if not p.name.endswith(".tmp.npy"))
    every = [(p.stem, s) for p in files
             for s in range(len(np.load(p, mmap_mode="r")))]
    pick = np.random.default_rng(SEED).permutation(len(every))[:N_DISTRACTORS]
    return [every[i] for i in pick]


class Frames(IterableDataset):
    def __init__(self, jobs, processor):
        self.jobs, self.processor = jobs, processor

    def prepare(self, key, img):
        return key, self.processor(images=img, return_tensors="pt").pixel_values[0]

    def __iter__(self):
        cv2.setNumThreads(1)
        info = get_worker_info()
        jobs = self.jobs[info.id::info.num_workers] if info else self.jobs
        for kind, path, wanted in jobs:
            if kind == "image":
                yield self.prepare(wanted, Image.open(path).convert("RGB"))
                continue
            cap = cv2.VideoCapture(str(path))
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            index, second = 0, 0
            while wanted and cap.grab():
                if index >= round(second * fps):
                    if second in wanted:
                        ok, frame = cap.retrieve()
                        if ok:
                            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                            yield self.prepare(wanted.pop(second),
                                               Image.fromarray(rgb))
                    second += 1
                index += 1
            cap.release()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--limit", type=int, help="stop after about this many frames")
    args = p.parse_args()

    OUT.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if OUT.exists():
        with open(OUT, newline="") as f:
            done = {r["id"] for r in csv.DictReader(f)}

    with open("data/frames.csv", newline="") as f:
        jobs = [("image", r["path"], r["path"]) for r in csv.DictReader(f)
                if r["path"] not in done]

    wanted = {}
    for uid, s in distractor_ids():
        if f"{uid}:{s}" not in done:
            wanted.setdefault(uid, {})[s] = f"{uid}:{s}"
    videos = {f.stem: f for f in (Path.home() / "ego4d_data").rglob("*.mp4")}
    jobs += [("video", videos[u], wanted[u]) for u in sorted(wanted)]

    total = sum(1 if j[0] == "image" else len(j[2]) for j in jobs)
    print(f"{len(done)} already done, {total} to caption")
    if not total:
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)
    processor = BlipProcessor.from_pretrained(MODEL)
    model = BlipForConditionalGeneration.from_pretrained(MODEL).to(device).eval()
    if device == "cuda":
        model = model.half()
    loader = DataLoader(Frames(jobs, processor), batch_size=32, num_workers=6)

    new = not OUT.exists()
    count, start = 0, time.time()
    with open(OUT, "a", newline="") as f, torch.inference_mode():
        w = csv.writer(f)
        if new:
            w.writerow(["id", "caption"])
        for batch, (ids, pixels) in enumerate(loader, 1):
            pixels = pixels.to(device, dtype=model.dtype)
            tokens = model.generate(pixel_values=pixels, max_new_tokens=30,
                                    num_beams=1)
            texts = processor.batch_decode(tokens, skip_special_tokens=True)
            w.writerows(zip(ids, texts))
            f.flush()
            count += len(ids)
            if batch % 10 == 0:
                print(f"{count}/{total}  {count / (time.time() - start):.1f} frames/s",
                      flush=True)
            if args.limit and count >= args.limit:
                break


if __name__ == "__main__":
    main()
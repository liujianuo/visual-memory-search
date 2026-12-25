import argparse
import csv
from pathlib import Path

import numpy as np
import open_clip
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset


def square(img):
    """Pad to a square so CLIP's center crop cuts nothing off."""
    side = max(img.size)
    return ImageOps.pad(img, (side, side), color=(0, 0, 0))


def tiles(img):
    """3x3 grid of half-size crops, overlapping by 50%."""
    w, h = img.size
    tw, th = w // 2, h // 2
    for row in range(3):
        for col in range(3):
            x, y = col * (w - tw) // 2, row * (h - th) // 2
            yield img.crop((x, y, x + tw, y + th))


class Frames(Dataset):
    def __init__(self, paths, preprocess, use_tiles):
        self.paths, self.preprocess, self.use_tiles = paths, preprocess, use_tiles

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        views = [img] + (list(tiles(img)) if self.use_tiles else [])
        return torch.stack([self.preprocess(square(v)) for v in views])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tiles", action="store_true")
    args = parser.parse_args()

    with open("data/frames.csv", newline="") as f:
        paths = [r["path"] for r in csv.DictReader(f)]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained="laion2b_s34b_b79k"
    )
    model = model.to(device).eval()

    loader = DataLoader(Frames(paths, preprocess, args.tiles),
                        batch_size=16 if args.tiles else 128, num_workers=4)

    out = []
    with torch.inference_mode():
        for batch in loader:  # (frames, views, 3, 224, 224)
            n, v = batch.shape[:2]
            emb = model.encode_image(batch.flatten(0, 1).to(device))
            emb = emb / emb.norm(dim=-1, keepdim=True)
            out.append(emb.reshape(n, v, -1).cpu().numpy())

    emb = np.concatenate(out).astype("float32")  # (frames, views, 512)
    name = "tiled" if args.tiles else "full"
    Path("data/embeddings").mkdir(parents=True, exist_ok=True)
    np.save(f"data/embeddings/{name}.npy", emb)
    print(name, emb.shape)


if __name__ == "__main__":
    main()
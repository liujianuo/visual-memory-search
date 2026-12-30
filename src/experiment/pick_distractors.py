import json
import random
from pathlib import Path

META = Path.home() / "ego4d_data" / "ego4d.json"
OUT = Path("data/distractor_uids.txt")
WANT = ("cooking", "cleaning", "household", "laundry")
AVOID = ("outdoor", "gardening", "yard", "bike", "golf", "farmer", "driving")
TARGET_HOURS = 28
MAX_VIDEO_SEC = 3600
SEED = 0

videos = json.loads(META.read_text())["videos"]

candidates = []
for v in videos:
    text = " | ".join(v.get("scenarios") or []).lower()
    if (any(w in text for w in WANT)
            and not any(a in text for a in AVOID)
            and 0 < v["duration_sec"] <= MAX_VIDEO_SEC):
        candidates.append(v)

candidates.sort(key=lambda v: v["video_uid"])
random.Random(SEED).shuffle(candidates)

picked, total = [], 0.0
for v in candidates:
    if total >= TARGET_HOURS * 3600:
        break
    picked.append(v["video_uid"])
    total += v["duration_sec"]

OUT.parent.mkdir(exist_ok=True)
OUT.write_text("".join(uid + "\n" for uid in picked))
print(f"candidates: {len(candidates)}")
print(f"picked: {len(picked)} videos, {total / 3600:.1f} hours -> {OUT}")
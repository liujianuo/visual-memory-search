import argparse
import csv
from datetime import datetime, timedelta
from pathlib import Path

import cv2

parser = argparse.ArgumentParser()
parser.add_argument("--fps", type=float, default=1.0, help="frames to keep per second")
args = parser.parse_args()

rows = []
with open("data/labels/sessions.csv", newline="") as f:
    for s in csv.DictReader(f):
        video = Path("data/raw") / s["file"]
        cap = cv2.VideoCapture(str(video))
        if not cap.isOpened():
            raise SystemExit(f"Could not open {video}")

        start = datetime.fromisoformat(s["recorded_at"])
        out_dir = Path("data/frames") / s["session"]
        out_dir.mkdir(parents=True, exist_ok=True)

        next_t, saved = 0.0, 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if t < next_t:
                continue
            frame_id = f"{s['session']}_{saved:05d}"
            path = out_dir / f"{frame_id}.jpg"
            cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            rows.append({
                "frame_id": frame_id,
                "session": s["session"],
                "video_seconds": round(t, 2),
                "recorded_at": (start + timedelta(seconds=t)).isoformat(timespec="seconds"),
                "path": str(path),
            })
            saved += 1
            next_t += 1 / args.fps
        cap.release()
        print(f"{s['session']}: {saved} frames")

with open("data/frames.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["frame_id", "session", "video_seconds", "recorded_at", "path"])
    writer.writeheader()
    writer.writerows(rows)
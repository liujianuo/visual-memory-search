#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source .venv/bin/activate

if [ "$#" -eq 0 ]; then
    echo "Usage: $0 SESSION [SESSION ...]   e.g. $0 s01 s02 s03" >&2
    exit 1
fi

python src/extract_frames.py
python src/embed.py
python src/embed.py --tiles
python src/eval/metrics.py --sessions "$@"
python src/eval/metrics.py --sessions "$@" --tiles
python src/eval/bootstrap_confidence.py
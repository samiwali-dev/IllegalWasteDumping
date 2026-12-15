"""Make browser-playable WebM copies of an outside test set for the labelling page (originals untouched).

Usage:  python wastewatch/evaluation/prepare_external.py [--dataset aboda] [--force]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from wastewatch import external


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="aboda", choices=sorted(external.SETS))
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    vids = external.videos(args.dataset)
    if not vids:
        sys.exit(f"No videos found for {args.dataset}; see {external.SETS[args.dataset]['source']}")
    for v in vids:
        t0 = time.time()
        out = external.make_web_copy(v, force=args.force)
        print(f"{v.video_id}: {v.frames} frames {v.fps:.1f} fps -> {out.name} "
              f"({out.stat().st_size / 1e6:.1f} MB, {time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()

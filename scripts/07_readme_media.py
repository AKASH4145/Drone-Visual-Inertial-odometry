"""
07_readme_media.py
Builds the README pictures from stage 5 outputs (no re-running):
- docs/map_comparison.png : top views of the same flight mapped with three sets of poses,
                            side by side (stage 2 VO, stage 3 VIO, ground truth)
- docs/orbit.gif          : the orbit video turned into a small GIF for GitHub

Run from the project root, after 06_dense_map.py has been run with --poses vo2, vio and gt:
    python scripts\\07_readme_media.py
    python scripts\\07_readme_media.py --seq V1_03_difficult --gif-seq V1_01_easy
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent

PANELS = [("vo2", "camera only (stage 2 VO)"),
          ("vio", "camera + IMU (stage 3 VIO)"),
          ("gt", "ground truth poses")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default="V1_03_difficult", help="sequence for the map comparison")
    ap.add_argument("--gif-seq", default="V1_03_difficult", help="sequence whose orbit.mp4 becomes the GIF")
    ap.add_argument("--gif-width", type=int, default=560)
    ap.add_argument("--gif-step", type=int, default=3, help="keep every N-th video frame")
    args = ap.parse_args()

    docs = ROOT / "docs"
    docs.mkdir(exist_ok=True)

    # --- side-by-side map comparison ---
    tiles = []
    for poses, label in PANELS:
        p = ROOT / "outputs" / "06_map" / args.seq / poses / "top.png"
        if not p.exists():
            print(f"missing {p}, run: python scripts\\06_dense_map.py --seq {args.seq} --poses {poses}")
            continue
        img = cv2.imread(str(p))
        bar = np.full((60, img.shape[1], 3), 15, np.uint8)
        cv2.putText(bar, label, (15, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (235, 235, 235), 2, cv2.LINE_AA)
        tiles.append(np.vstack([bar, img]))
    if tiles:
        gap = np.full((tiles[0].shape[0], 8, 3), 40, np.uint8)
        row = tiles[0]
        for t in tiles[1:]:
            row = np.hstack([row, gap, t])
        cv2.imwrite(str(docs / "map_comparison.png"), row)
        print(f"saved {docs / 'map_comparison.png'}")

    # --- orbit video -> GIF ---
    vid = ROOT / "outputs" / "06_map" / args.gif_seq / "vio" / "orbit.mp4"
    if not vid.exists():
        print(f"missing {vid}, run: python scripts\\06_dense_map.py --seq {args.gif_seq}")
        return
    cap = cv2.VideoCapture(str(vid))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    frames, k = [], 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if k % args.gif_step == 0:
            h = int(f.shape[0] * args.gif_width / f.shape[1])
            f = cv2.resize(f, (args.gif_width, h), interpolation=cv2.INTER_AREA)
            frames.append(Image.fromarray(f[:, :, ::-1]).quantize(colors=128, method=Image.Quantize.MEDIANCUT))
        k += 1
    cap.release()
    if not frames:
        print("could not read any frames from the video")
        return
    out = docs / "orbit.gif"
    frames[0].save(out, save_all=True, append_images=frames[1:], loop=0,
                   duration=int(1000 * args.gif_step / fps), optimize=True)
    print(f"saved {out} ({len(frames)} frames, {out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()

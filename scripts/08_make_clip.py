"""
08_make_clip.py
Cuts a short share-ready clip from the 4-panel videos made by 06_dense_map.py --fpv.

Clip layout (1920x1080, H.264, about 25 s):
1. title card
2. the 4-panel VIO video (camera, first person, third person, top view)
3. card: "same flight, camera only vs camera + IMU"
4. comparison: camera | first person from VIO poses | first person from camera-only poses,
   with both top views underneath and the error numbers

Also writes a smaller GIF of part 4 for the README.

Inputs (make them first, same time window for both):
    python scripts\\06_dense_map.py --seq V1_03_difficult --video-frames 0 --fpv --fpv-step 1 --fpv-from 70 --fpv-to 90
    python scripts\\06_dense_map.py --seq V1_03_difficult --video-frames 0 --fpv --fpv-step 1 --fpv-from 70 --fpv-to 90 --poses vo2

Run from the project root (needs: python -m pip install imageio-ffmpeg):
    python scripts\\08_make_clip.py --window 70-90s
Output: docs/clip.mp4, docs/clip.gif
"""

import argparse
import subprocess
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
OW, OH = 1920, 1080
BG = (15, 15, 15)


def font(size):
    for name in ["arial.ttf", "segoeui.ttf", "DejaVuSans.ttf"]:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def text_on(img_bgr, lines, x, y, size, colour=(235, 235, 235), gap=1.5):
    """Draw text lines with a proper font (PIL), returns BGR image."""
    im = Image.fromarray(img_bgr[:, :, ::-1].copy())
    d = ImageDraw.Draw(im)
    f = font(size)
    for k, line in enumerate(lines):
        d.text((x, y + int(k * size * gap)), line, font=f, fill=colour)
    return np.array(im)[:, :, ::-1].copy()


def fit(frame):
    """Scale a frame to fit 1920x1080 and centre it on a dark background."""
    h, w = frame.shape[:2]
    s = min(OW / w, OH / h)
    fr = cv2.resize(frame, (int(w * s) // 2 * 2, int(h * s) // 2 * 2), interpolation=cv2.INTER_AREA)
    out = np.full((OH, OW, 3), BG, np.uint8)
    y0, x0 = (OH - fr.shape[0]) // 2, (OW - fr.shape[1]) // 2
    out[y0:y0 + fr.shape[0], x0:x0 + fr.shape[1]] = fr
    return out


def card(lines, sizes):
    img = np.full((OH, OW, 3), BG, np.uint8)
    y = OH // 2 - sum(int(s * 1.6) for s in sizes) // 2
    for line, s in zip(lines, sizes):
        f = font(s)
        w = ImageDraw.Draw(Image.new("RGB", (1, 1))).textlength(line, font=f)
        img = text_on(img, [line], int((OW - w) / 2), y, s)
        y += int(s * 1.6)
    return img


def read_frames(path):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 20
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    return frames, fps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default="V1_03_difficult")
    ap.add_argument("--window", default="70-90s", help="the part of the file name after fpv_, e.g. 70-90s")
    ap.add_argument("--ate-vo", default="107 cm", help="camera-only error to show")
    ap.add_argument("--ate-vio", default="15 cm", help="camera + IMU error to show")
    ap.add_argument("--gif-width", type=int, default=720)
    args = ap.parse_args()

    base = ROOT / "outputs" / "06_map" / args.seq
    vio_path = base / "vio" / f"fpv_{args.window}.mp4"
    vo_path = base / "vo2" / f"fpv_{args.window}.mp4"
    for p in (vio_path, vo_path):
        if not p.exists():
            print(f"missing {p}\nmake it with 06_dense_map.py --fpv (see the top of this script)")
            return

    vio, fps = read_frames(vio_path)
    vo, _ = read_frames(vo_path)
    n = min(len(vio), len(vo))
    if len(vio) != len(vo):
        print(f"note: {len(vio)} VIO frames vs {len(vo)} VO frames, using the first {n}")
    H, W = vio[0].shape[0] // 2, vio[0].shape[1] // 2

    out_dir = ROOT / "docs"
    out_dir.mkdir(exist_ok=True)
    out_mp4 = out_dir / "clip.mp4"

    import imageio_ffmpeg
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    proc = subprocess.Popen(
        [ff, "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{OW}x{OH}", "-r", f"{fps}",
         "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
         "-movflags", "+faststart", str(out_mp4)],
        stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)

    def write(img, times=1):
        for _ in range(times):
            proc.stdin.write(img.tobytes())

    hold = int(round(2.5 * fps))

    # 1. title
    write(card(["Stereo visual-inertial odometry, built from scratch in Python",
                f"EuRoC MAV {args.seq}: a real drone flight with fast motion",
                "stereo camera + IMU, error-state Kalman filter, dense 3D map"],
               [54, 36, 32]), hold)

    # 2. 4-panel VIO video
    for f in vio[:n]:
        write(fit(f))

    # 3. card
    write(card(["Same flight: camera only vs camera + IMU",
                "The map is drawn from each estimated pose. If the pose is right, it lines up with the camera."],
               [52, 30]), hold)

    # 4. comparison: camera | VIO first person | VO first person / info | VIO top | VO top
    gif_frames = []
    info = np.full((H, W, 3), BG, np.uint8)
    info = text_on(info, ["position error over the whole flight", "",
                          f"camera only:      {args.ate_vo}", f"camera + IMU:    {args.ate_vio}"], 40, 120, 30)
    head = np.full((70, 3 * W, 3), BG, np.uint8)
    for k, t in enumerate(["camera", "camera + IMU (VIO)", "camera only (VO)"]):
        head = text_on(head, [t], k * W + 20, 15, 38, (0, 230, 255)[::-1] if k else (235, 235, 235))
    for k in range(n):
        a, b = vio[k], vo[k]
        row1 = np.hstack([a[:H, :W], a[:H, W:], b[:H, W:]])
        row2 = np.hstack([info, a[H:, W:], b[H:, W:]])
        frame = np.vstack([head, row1, row2])
        write(fit(frame))
        if k % 2 == 0:
            g = cv2.resize(frame, (args.gif_width, int(frame.shape[0] * args.gif_width / frame.shape[1])),
                           interpolation=cv2.INTER_AREA)
            gif_frames.append(Image.fromarray(g[:, :, ::-1]).quantize(colors=96, method=Image.Quantize.MEDIANCUT))
    write(fit(frame), hold)  # hold the last frame

    proc.stdin.close()
    proc.wait()
    secs = (2 * hold + 2 * n) / fps
    print(f"saved {out_mp4} ({secs:.0f} s, {out_mp4.stat().st_size / 1e6:.1f} MB)")

    out_gif = out_dir / "clip.gif"
    gif_frames[0].save(out_gif, save_all=True, append_images=gif_frames[1:], loop=0,
                       duration=int(2000 / fps), optimize=True)
    print(f"saved {out_gif} ({len(gif_frames)} frames, {out_gif.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()

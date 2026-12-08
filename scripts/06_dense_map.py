"""
06_dense_map.py
Stage 5: dense 3D map of the scene from the stereo images, placed with the estimated poses.

For every N-th frame:
1. rectify the stereo pair (same as stages 1 and 2)
2. compute a dense disparity image with semi-global matching (StereoSGBM)
3. turn each valid pixel into a 3D point: Z = f * baseline / disparity
4. move the points into the world frame with that frame's pose (VIO by default)
All points are merged into a voxel grid (2 cm cubes by default). A voxel is kept only if
at least 3 different frames put a point in it: real surfaces are seen again and again,
while stereo mismatches are one-offs, so this removes most of the noise.

The map is only as good as the poses: with drifting poses, walls seen at different
times do not line up and the map smears. Build it with --poses vo1 / vo2 / gt to compare.

Outputs (outputs/06_map/<seq>/<poses>/):
- map.ply      : coloured point cloud, open in CloudCompare, MeshLab or Open3D
- top.png      : top-down (orthographic) view with the trajectory and a 1 m scale bar
- view.png     : perspective view with the trajectory
- orbit.mp4    : camera circling the map while the drone flies its path

Run from the project root (stage 3 must have been run for --poses vio):
    python scripts\\06_dense_map.py --seq V1_01_easy
    python scripts\\06_dense_map.py --seq V1_01_easy --poses vo1      (stage 1 VO poses, to compare)
"""

import argparse
import csv
import time
from pathlib import Path

import cv2
import numpy as np
import yaml
import matplotlib

matplotlib.use("Agg")
from matplotlib import colormaps
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parent.parent

POSE_FILES = {
    "vio": ("04_eskf", "vio_tum.txt"),
    "vo2": ("03_local_ba", "vo_tum.txt"),
    "vo1": ("02_stereo_vo", "vo_tum.txt"),
}


# ---------- loading ----------

def load_cam(cam_dir):
    with open(cam_dir / "sensor.yaml") as f:
        y = yaml.safe_load(f)
    fu, fv, cu, cv_ = y["intrinsics"]
    K = np.array([[fu, 0, cu], [0, fv, cv_], [0, 0, 1]], dtype=float)
    D = np.array(y["distortion_coefficients"], dtype=float)
    T_BS = np.array(y["T_BS"]["data"], dtype=float).reshape(4, 4)
    w, h = y["resolution"]
    return {"K": K, "D": D, "T_BS": T_BS, "size": (w, h)}


def load_cam_index(cam_dir):
    ts, names = [], []
    with open(cam_dir / "data.csv") as f:
        for row in csv.reader(f):
            if not row or row[0].startswith("#"):
                continue
            ts.append(int(row[0]))
            names.append(row[1].strip())
    return np.array(ts, dtype=np.int64), names


def parse_ns(s):
    sec, _, frac = s.partition(".")
    return int(sec) * 1_000_000_000 + int((frac + "000000000")[:9])


def load_tum(path):
    ts, T = [], []
    with open(path) as f:
        for line in f:
            v = line.split()
            if len(v) != 8:
                continue
            ts.append(parse_ns(v[0]))
            M = np.eye(4)
            M[:3, :3] = Rotation.from_quat([float(x) for x in v[4:8]]).as_matrix()
            M[:3, 3] = [float(x) for x in v[1:4]]
            T.append(M)
    return np.array(ts, dtype=np.int64), np.array(T)


def load_gt_poses(mav):
    path = mav / "state_groundtruth_estimate0" / "data.csv"
    ts = np.loadtxt(path, delimiter=",", comments="#", usecols=0, dtype=np.int64)
    d = np.loadtxt(path, delimiter=",", comments="#", usecols=range(1, 8))
    T = np.tile(np.eye(4), (len(ts), 1, 1))
    T[:, :3, :3] = Rotation.from_quat(d[:, [4, 5, 6, 3]]).as_matrix()
    T[:, :3, 3] = d[:, 0:3]
    return ts, T


# ---------- map building ----------

def voxel_keys(P, voxel):
    """Pack the integer voxel index of each point into one int64 (21 bits per axis)."""
    k = np.floor(P / voxel).astype(np.int64) + (1 << 20)
    return (k[:, 0] << 42) | (k[:, 1] << 21) | k[:, 2]


def merge_voxels(keys, psum, csum, npts, views):
    """Combine entries with the same voxel key by summing them."""
    u, inv = np.unique(keys, return_inverse=True)
    out_p = np.zeros((len(u), 3))
    np.add.at(out_p, inv, psum)
    return (u, out_p, np.bincount(inv, csum, len(u)), np.bincount(inv, npts, len(u)),
            np.bincount(inv, views, len(u)))


def write_ply(path, P, rgb):
    head = (f"ply\nformat binary_little_endian 1.0\nelement vertex {len(P)}\n"
            "property float x\nproperty float y\nproperty float z\n"
            "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
    rec = np.zeros(len(P), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                                  ("r", "u1"), ("g", "u1"), ("b", "u1")])
    rec["x"], rec["y"], rec["z"] = P[:, 0], P[:, 1], P[:, 2]
    rec["r"], rec["g"], rec["b"] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    with open(path, "wb") as f:
        f.write(head.encode("ascii"))
        f.write(rec.tobytes())


# ---------- rendering ----------

def look_at(eye, target, up=np.array([0, 0, 1.0])):
    """World -> camera transform for a camera at eye looking at target (x right, y down, z forward)."""
    z = target - eye
    z = z / np.linalg.norm(z)
    x = np.cross(z, up)
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])  # rows = camera axes in world
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = -R @ eye
    return T


def render(P, bgr, T_cw, K, W, H, psize=2, path=None, upto=None):
    img = np.full((H, W, 3), 15, np.uint8)
    Xc = P @ T_cw[:3, :3].T + T_cw[:3, 3]
    m = Xc[:, 2] > 0.1
    Xc, col = Xc[m], bgr[m]
    u = (K[0, 0] * Xc[:, 0] / Xc[:, 2] + K[0, 2]).astype(np.int32)
    v = (K[1, 1] * Xc[:, 1] / Xc[:, 2] + K[1, 2]).astype(np.int32)
    ok = (u >= 0) & (u < W - psize) & (v >= 0) & (v < H - psize)
    u, v, z, col = u[ok], v[ok], Xc[ok, 2], col[ok]
    order = np.argsort(-z)  # far first, near points drawn last
    u, v, col = u[order], v[order], col[order]
    for du in range(psize):
        for dv in range(psize):
            img[v + dv, u + du] = col
    if path is not None:
        n = len(path) if upto is None else upto
        pc = path[:n] @ T_cw[:3, :3].T + T_cw[:3, 3]
        good = pc[:, 2] > 0.1
        pu = (K[0, 0] * pc[:, 0] / np.where(good, pc[:, 2], 1) + K[0, 2])
        pv = (K[1, 1] * pc[:, 1] / np.where(good, pc[:, 2], 1) + K[1, 2])
        pts = np.stack([pu, pv], 1).astype(np.int32)
        for a, b, ga, gb in zip(pts[:-1], pts[1:], good[:-1], good[1:]):
            if ga and gb:
                cv2.line(img, tuple(int(c) for c in a), tuple(int(c) for c in b), (255, 255, 255), 2, cv2.LINE_AA)
        if n > 0 and good[n - 1]:
            cv2.circle(img, tuple(int(c) for c in pts[n - 1]), 7, (0, 0, 255), -1, cv2.LINE_AA)
    return img


def render_top(P, bgr, path, W, H, lo, hi, margin=0.06):
    """Orthographic top-down view (like a floor plan): higher points drawn over lower ones."""
    img = np.full((H, W, 3), 15, np.uint8)
    s = (1 - 2 * margin) * min(W / (hi[0] - lo[0]), H / (hi[1] - lo[1]))
    cxw, cyw = (lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2
    to_px = lambda X: np.stack([W / 2 + s * (X[:, 0] - cxw), H / 2 - s * (X[:, 1] - cyw)], 1).astype(np.int32)
    uv = to_px(P)
    ok = (uv[:, 0] >= 0) & (uv[:, 0] < W - 1) & (uv[:, 1] >= 0) & (uv[:, 1] < H - 1)
    order = np.argsort(P[ok, 2])
    uv, col = uv[ok][order], bgr[ok][order]
    for d in [(0, 0), (1, 0), (0, 1), (1, 1)]:
        img[uv[:, 1] + d[1], uv[:, 0] + d[0]] = col
    pts = to_px(path)
    cv2.polylines(img, [pts.reshape(-1, 1, 2)], False, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.circle(img, tuple(int(c) for c in pts[0]), 7, (0, 200, 0), -1, cv2.LINE_AA)
    # 1 m scale bar
    x0, y0 = int(W * margin), int(H * (1 - margin / 2))
    cv2.line(img, (x0, y0), (x0 + int(s), y0), (230, 230, 230), 3)
    cv2.putText(img, "1 m", (x0, y0 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (230, 230, 230), 2, cv2.LINE_AA)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default="V1_01_easy")
    ap.add_argument("--poses", choices=["vio", "vo2", "vo1", "gt"], default="vio")
    ap.add_argument("--step", type=int, default=10, help="use every N-th frame")
    ap.add_argument("--stride", type=int, default=2, help="pixel step when turning disparity into points")
    ap.add_argument("--voxel", type=float, default=0.02, help="voxel size for thinning (m)")
    ap.add_argument("--max-depth", type=float, default=4.0, help="ignore points further than this (m); depth noise grows with distance squared")
    ap.add_argument("--min-views", type=int, default=3, help="keep a voxel only if this many frames saw it (removes one-off noise)")
    ap.add_argument("--video-frames", type=int, default=300, help="0 = no video")
    args = ap.parse_args()

    mav = ROOT / "data" / args.seq / "mav0"
    out = ROOT / "outputs" / "06_map" / args.seq / args.poses
    out.mkdir(parents=True, exist_ok=True)

    # --- rectification (same as stages 1 and 2) ---
    c0, c1 = load_cam(mav / "cam0"), load_cam(mav / "cam1")
    T_c1_c0 = np.linalg.inv(c1["T_BS"]) @ c0["T_BS"]
    R = np.ascontiguousarray(T_c1_c0[:3, :3])
    t = np.ascontiguousarray(T_c1_c0[:3, 3]).reshape(3, 1)
    R1, R2, P1, P2, _, _, _ = cv2.stereoRectify(
        c0["K"], c0["D"], c1["K"], c1["D"], c0["size"], R, t,
        flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)
    map0 = cv2.initUndistortRectifyMap(c0["K"], c0["D"], R1, P1, c0["size"], cv2.CV_32FC1)
    map1 = cv2.initUndistortRectifyMap(c1["K"], c1["D"], R2, P2, c1["size"], cv2.CV_32FC1)
    fx, fy, cx, cy = P1[0, 0], P1[1, 1], P1[0, 2], P1[1, 2]
    baseline = -P2[0, 3] / P2[0, 0]
    W, H = c0["size"]
    T_rect_body = np.eye(4)
    T_rect_body[:3, :3] = R1
    T_rect_body = T_rect_body @ np.linalg.inv(c0["T_BS"])
    T_body_rect = np.linalg.inv(T_rect_body)

    ts0, names0 = load_cam_index(mav / "cam0")
    ts1, names1 = load_cam_index(mav / "cam1")
    if not np.array_equal(ts0, ts1):
        common, i0, i1 = np.intersect1d(ts0, ts1, return_indices=True)
        ts0, names0, names1 = common, [names0[k] for k in i0], [names1[k] for k in i1]

    # --- poses (body frame) at camera times ---
    if args.poses == "gt":
        ts_p, T_p = load_gt_poses(mav)
    else:
        folder, fname = POSE_FILES[args.poses]
        ts_p, T_p = load_tum(ROOT / "outputs" / folder / args.seq / fname)
    j = np.clip(np.searchsorted(ts_p, ts0), 1, len(ts_p) - 1)
    j = np.where(np.abs(ts_p[j - 1] - ts0) < np.abs(ts_p[j] - ts0), j - 1, j)
    has_pose = np.abs(ts_p[j] - ts0) < 5_000_000
    frames = np.flatnonzero(has_pose)
    path = np.array([T_p[j[i]][:3, 3] for i in frames])
    kfs = frames[::args.step]

    nd = 96
    sgbm = cv2.StereoSGBM_create(minDisparity=0, numDisparities=nd, blockSize=5,
                                 P1=8 * 25, P2=32 * 25, disp12MaxDiff=1, uniquenessRatio=10,
                                 speckleWindowSize=100, speckleRange=2, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    vv, uu = np.mgrid[0:H:args.stride, 0:W:args.stride]
    min_disp = fx * baseline / args.max_depth

    print(f"sequence : {args.seq}, poses: {args.poses}, {len(kfs)} frames used (every {args.step})")
    # per voxel: sum of positions, sum of brightness, number of points, number of frames that saw it
    acc = (np.zeros(0, np.int64), np.zeros((0, 3)), np.zeros(0), np.zeros(0), np.zeros(0))
    pending = []
    t0 = time.time()
    for n, i in enumerate(kfs):
        L = cv2.remap(cv2.imread(str(mav / "cam0" / "data" / names0[i]), cv2.IMREAD_GRAYSCALE), *map0, cv2.INTER_LINEAR)
        Rr = cv2.remap(cv2.imread(str(mav / "cam1" / "data" / names1[i]), cv2.IMREAD_GRAYSCALE), *map1, cv2.INTER_LINEAR)
        disp = sgbm.compute(L, Rr).astype(np.float32) / 16.0
        # drop pixels at depth edges ("flying pixels" between foreground and background)
        gx = cv2.Sobel(disp, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(disp, cv2.CV_32F, 0, 1, ksize=3)
        edge = np.hypot(gx, gy) > 4.0
        d = disp[vv, uu]
        ok = (d > min_disp) & ~edge[vv, uu] & (uu > nd)
        Z = fx * baseline / d[ok]
        Pc = np.stack([(uu[ok] - cx) * Z / fx, (vv[ok] - cy) * Z / fy, Z], 1)
        T_wc = T_p[j[i]] @ T_body_rect
        Pw = Pc @ T_wc[:3, :3].T + T_wc[:3, 3]
        g = L[vv, uu][ok].astype(float)
        # one entry per voxel for this frame, so "views" counts frames, not pixels
        pending.append(merge_voxels(voxel_keys(Pw, args.voxel), Pw, g, np.ones(len(g)), np.zeros(len(g))))
        pending[-1] = pending[-1][:4] + (np.ones(len(pending[-1][0])),)
        if (n + 1) % 25 == 0 or n == len(kfs) - 1:
            parts = [acc] + pending
            acc = merge_voxels(*[np.concatenate([p[k] for p in parts]) for k in range(5)])
            pending = []
            print(f"  {n + 1:4d}/{len(kfs)} frames  {len(acc[0]):8d} voxels  {time.time() - t0:5.1f} s")

    _, psum, csum, npts, views = acc
    keep = views >= args.min_views
    print(f"filter   : {keep.sum()} of {len(views)} voxels seen in at least {args.min_views} frames")
    P, C = psum[keep] / npts[keep, None], csum[keep] / npts[keep]

    # colour: height colormap, shaded by image brightness
    z = P[:, 2]
    zn = np.clip((z - np.percentile(z, 3)) / (np.percentile(z, 97) - np.percentile(z, 3) + 1e-9), 0, 1)
    rgb = colormaps["turbo"](zn)[:, :3] * (0.35 + 0.65 * (C / 255.0))[:, None]
    rgb = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
    bgr = rgb[:, ::-1].copy()
    write_ply(out / "map.ply", P, rgb)
    print(f"map      : {len(P)} points, saved {out / 'map.ply'}")

    # --- renders ---
    RW, RH = 1280, 720
    Kr = np.array([[700.0, 0, RW / 2], [0, 700.0, RH / 2], [0, 0, 1]])
    lo, hi = np.percentile(P, 2, axis=0), np.percentile(P, 98, axis=0)
    lo, hi = np.minimum(lo, path.min(0)), np.maximum(hi, path.max(0))
    centre = (lo + hi) / 2
    half = (hi - lo) / 2

    # top view: orthographic, like a floor plan
    cv2.imwrite(str(out / "top.png"), render_top(P, bgr, path, RH, RH, lo, hi))

    # oblique view from one corner, distance chosen so the whole map fits
    radius = 1.05 * np.linalg.norm(half) * Kr[1, 1] / (RH / 2)

    def orbit_eye(a):
        d = np.array([np.cos(a), np.sin(a), 1.6])  # about 58 deg above the horizon, to see over the walls
        return centre + radius * d / np.linalg.norm(d)

    cv2.imwrite(str(out / "view.png"), render(P, bgr, look_at(orbit_eye(-2.36), centre), Kr, RW, RH, 2, path))
    print(f"renders  : {out / 'top.png'}, {out / 'view.png'}")

    # --- orbit video: camera circles the map while the drone flies its path ---
    if args.video_frames > 0:
        vw = cv2.VideoWriter(str(out / "orbit.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, (RW, RH))
        nf = args.video_frames
        for k in range(nf):
            a = -2.36 + 2 * np.pi * k / nf
            upto = max(2, int(len(path) * (k + 1) / nf))
            img = render(P, bgr, look_at(orbit_eye(a), centre), Kr, RW, RH, 2, path, upto)
            cv2.putText(img, f"{args.seq}  poses: {args.poses}", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (230, 230, 230), 2, cv2.LINE_AA)
            vw.write(img)
        vw.release()
        print(f"video    : {out / 'orbit.mp4'}")


if __name__ == "__main__":
    main()

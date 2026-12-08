"""
03_local_ba.py
Stage 2: stereo visual odometry with keyframes, a local map and sliding-window
bundle adjustment (BA), on EuRoC MAV.

Differences from stage 1 (02_stereo_vo.py):
- features are tracked across many frames and each one belongs to a 3D landmark
  stored in the world frame (a local map), instead of being re-detected every frame
- every frame is located against the map (frame-to-map PnP), not just against the
  previous frame, so small errors do not pile up as fast
- keyframes are picked when the view has changed enough; new landmarks are added only
  at keyframes
- after each keyframe, the last N keyframe poses and all landmarks they see are
  refined together by bundle adjustment: minimise the reprojection error in the left
  image (u, v) and the right image (u_right) with a Huber loss
- landmarks with large reprojection error after BA are dropped

The first pose is set from ground truth (same as stage 1). After that, no ground truth.

Outputs (outputs/03_local_ba/<seq>/):
- vo_tum.txt, gt_tum.txt : body (IMU) poses in TUM format, for evo and 02b_diagnose.py
- trajectory.png         : stage 2 vs stage 1 vs ground truth
- stats.npz              : per-frame counts and BA timings

Run from the project root:
    python scripts\\03_local_ba.py --max-frames 300     (quick test)
    python scripts\\03_local_ba.py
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
import matplotlib.pyplot as plt
from scipy.optimize import least_squares
from scipy.sparse import coo_matrix
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parent.parent

LK = dict(winSize=(21, 21), maxLevel=3,
          criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))


# ---------- loading (same as stage 1) ----------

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


def load_csv(path):
    ts = np.loadtxt(path, delimiter=",", comments="#", usecols=0, dtype=np.int64)
    with open(path) as f:
        ncol = len(f.readline().split(","))
    vals = np.loadtxt(path, delimiter=",", comments="#", usecols=range(1, ncol))
    return ts, vals


def make_T(R, t):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.ravel(t)
    return T


def ts_str(ns):
    return f"{ns // 1_000_000_000}.{ns % 1_000_000_000:09d}"


def write_tum(path, ts, poses):
    with open(path, "w") as f:
        for ns, T in zip(ts, poses):
            q = Rotation.from_matrix(T[:3, :3]).as_quat()
            p = T[:3, 3]
            f.write(f"{ts_str(int(ns))} {p[0]:.6f} {p[1]:.6f} {p[2]:.6f} "
                    f"{q[0]:.8f} {q[1]:.8f} {q[2]:.8f} {q[3]:.8f}\n")


def klt(img0, img1, pts0, fb_thresh=1.0):
    """Track pts0 (N,2) from img0 to img1 with a forward-backward check."""
    if len(pts0) == 0:
        return pts0.reshape(-1, 2).astype(np.float32), np.zeros(0, dtype=bool)
    p0 = pts0.reshape(-1, 1, 2).astype(np.float32)
    p1, st1, _ = cv2.calcOpticalFlowPyrLK(img0, img1, p0, None, **LK)
    p0b, st2, _ = cv2.calcOpticalFlowPyrLK(img1, img0, p1, None, **LK)
    fb = np.linalg.norm(p0 - p0b, axis=2).ravel()
    ok = (st1.ravel() == 1) & (st2.ravel() == 1) & (fb < fb_thresh)
    h, w = img1.shape
    p1 = p1.reshape(-1, 2)
    ok &= (p1[:, 0] >= 0) & (p1[:, 0] < w - 1) & (p1[:, 1] >= 0) & (p1[:, 1] < h - 1)
    return p1, ok


def align_se3(est, gt):
    mu_e, mu_g = est.mean(0), gt.mean(0)
    H = (est - mu_e).T @ (gt - mu_g)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    return R, mu_g - R @ mu_e


# ---------- map ----------

class Landmarks:
    """Growing array of 3D landmark positions (world frame) with a 'bad' flag."""

    def __init__(self):
        self.pos = np.zeros((10000, 3))
        self.bad = np.zeros(10000, dtype=bool)
        self.n = 0

    def add(self, P):
        m = len(P)
        while self.n + m > len(self.pos):
            self.pos = np.vstack([self.pos, np.zeros_like(self.pos)])
            self.bad = np.concatenate([self.bad, np.zeros_like(self.bad)])
        ids = np.arange(self.n, self.n + m)
        self.pos[ids] = P
        self.n += m
        return ids


def rotate(rv, X):
    """Rotate points X (N,3) by rotation vectors rv (N,3) (Rodrigues formula, vectorised)."""
    th = np.linalg.norm(rv, axis=1, keepdims=True)
    k = np.divide(rv, th, out=np.zeros_like(rv), where=th > 1e-12)
    c, s = np.cos(th), np.sin(th)
    return X * c + np.cross(k, X) * s + k * np.sum(k * X, axis=1, keepdims=True) * (1 - c)


def stereo_match(L, R, pts):
    """Match left points into the right rectified image along the same row. Returns u_right (nan if no match)."""
    ur = np.full(len(pts), np.nan)
    if len(pts) == 0:
        return ur
    pr, ok = klt(L, R, pts)
    disp = pts[:, 0] - pr[:, 0]
    ok &= (np.abs(pts[:, 1] - pr[:, 1]) < 1.0) & (disp > 1.0) & (disp < 150)
    ur[ok] = pr[ok, 0]
    return ur


def bundle_adjust(kfs, n_fixed, lm, cam, max_nfev, huber_px):
    """
    Sliding-window BA. kfs: list of keyframe dicts with
      T   : 4x4 world -> camera (rectified left camera)
      ids : landmark ids observed
      uv  : (N,2) left image observations
      ur  : (N,) right image u, nan if no stereo match
    The first n_fixed keyframes are held fixed (removes the gauge freedom).
    Updates kf["T"] and lm.pos in place. Returns (bad landmark ids, rms before, rms after, n_obs).
    """
    fx, fy, cx, cy, b = cam
    ids_l, uv_l, ur_l, k_l = [], [], [], []
    for k, kf in enumerate(kfs):
        good = ~lm.bad[kf["ids"]]
        ids_l.append(kf["ids"][good])
        uv_l.append(kf["uv"][good])
        ur_l.append(kf["ur"][good])
        k_l.append(np.full(good.sum(), k))
    ids = np.concatenate(ids_l)
    uv = np.concatenate(uv_l)
    ur = np.concatenate(ur_l)
    kidx = np.concatenate(k_l)
    if len(ids) < 20:
        return np.zeros(0, dtype=int), 0.0, 0.0, 0

    uniq, inv = np.unique(ids, return_inverse=True)
    has_r = ~np.isnan(ur)
    ur0 = np.where(has_r, ur, 0.0)
    n_kf, n_lm, n_obs = len(kfs), len(uniq), len(ids)
    n_free = n_kf - n_fixed

    pose0 = np.array([np.r_[Rotation.from_matrix(kf["T"][:3, :3]).as_rotvec(), kf["T"][:3, 3]]
                      for kf in kfs])
    x0 = np.r_[pose0[n_fixed:].ravel(), lm.pos[uniq].ravel()]

    def unpack(x):
        poses = np.vstack([pose0[:n_fixed], x[:6 * n_free].reshape(-1, 6)])
        return poses, x[6 * n_free:].reshape(-1, 3)

    def residuals(x):
        poses, X = unpack(x)
        Xc = rotate(poses[kidx, :3], X[inv]) + poses[kidx, 3:]
        z = np.maximum(Xc[:, 2], 0.05)
        r = np.empty((n_obs, 3))
        r[:, 0] = fx * Xc[:, 0] / z + cx - uv[:, 0]
        r[:, 1] = fy * Xc[:, 1] / z + cy - uv[:, 1]
        r[:, 2] = np.where(has_r, fx * (Xc[:, 0] - b) / z + cx - ur0, 0.0)
        return r.ravel()

    # Jacobian sparsity: each observation's 3 rows depend on its pose (if free) and its landmark
    rows, cols = [], []
    o = np.arange(n_obs)
    free = kidx >= n_fixed
    for rr in range(3):
        for c in range(6):
            rows.append(3 * o[free] + rr)
            cols.append(6 * (kidx[free] - n_fixed) + c)
        for c in range(3):
            rows.append(3 * o + rr)
            cols.append(6 * n_free + 3 * inv + c)
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    A = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(3 * n_obs, len(x0))).tocsr()

    r0 = residuals(x0)
    res = least_squares(residuals, x0, jac_sparsity=A, method="trf", loss="huber",
                        f_scale=huber_px, max_nfev=max_nfev, x_scale="jac", ftol=1e-4, xtol=1e-6)
    poses, X = unpack(res.x)
    for k in range(n_fixed, n_kf):
        kfs[k]["T"] = make_T(Rotation.from_rotvec(poses[k, :3]).as_matrix(), poses[k, 3:])
    lm.pos[uniq] = X

    # drop landmarks with a large error in any observation, or behind a camera
    r = res.fun.reshape(-1, 3)
    err = np.linalg.norm(r[:, :2], axis=1)
    err = np.maximum(err, np.abs(r[:, 2]))
    Xc = rotate(poses[kidx, :3], X[inv]) + poses[kidx, 3:]
    bad_obs = (err > 3.0) | (Xc[:, 2] < 0.1)
    bad = np.unique(uniq[inv[bad_obs]])
    lm.bad[bad] = True

    rms = lambda rv: np.sqrt(np.mean(rv.reshape(-1, 3)[:, :2] ** 2))
    return bad, rms(r0), rms(res.fun), n_obs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default="V1_01_easy")
    ap.add_argument("--max-frames", type=int, default=0, help="0 = whole sequence")
    ap.add_argument("--max-feats", type=int, default=400, help="target number of tracked features")
    ap.add_argument("--min-dist", type=int, default=15, help="min pixel spacing between features")
    ap.add_argument("--reproj", type=float, default=2.0, help="PnP RANSAC threshold (px)")
    ap.add_argument("--kf-min-tracks", type=int, default=200, help="new keyframe if fewer inliers than this")
    ap.add_argument("--kf-max-gap", type=int, default=8, help="new keyframe at least every N frames")
    ap.add_argument("--kf-trans", type=float, default=0.15, help="new keyframe after this much motion (m)")
    ap.add_argument("--kf-rot", type=float, default=10.0, help="new keyframe after this much rotation (deg)")
    ap.add_argument("--window", type=int, default=8, help="keyframes in the BA window")
    ap.add_argument("--ba-iters", type=int, default=10)
    ap.add_argument("--huber", type=float, default=1.0, help="Huber threshold (px)")
    ap.add_argument("--no-ba", action="store_true", help="turn BA off (to measure what BA adds)")
    args = ap.parse_args()

    mav = ROOT / "data" / args.seq / "mav0"
    out = ROOT / "outputs" / ("03_local_ba_noba" if args.no_ba else "03_local_ba") / args.seq
    out.mkdir(parents=True, exist_ok=True)

    # --- calibration and rectification (same as stage 1) ---
    c0 = load_cam(mav / "cam0")
    c1 = load_cam(mav / "cam1")
    T_c1_c0 = np.linalg.inv(c1["T_BS"]) @ c0["T_BS"]
    R = np.ascontiguousarray(T_c1_c0[:3, :3])
    t = np.ascontiguousarray(T_c1_c0[:3, 3]).reshape(3, 1)
    R1, R2, P1, P2, _, _, _ = cv2.stereoRectify(
        c0["K"], c0["D"], c1["K"], c1["D"], c0["size"], R, t,
        flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)
    map0 = cv2.initUndistortRectifyMap(c0["K"], c0["D"], R1, P1, c0["size"], cv2.CV_32FC1)
    map1 = cv2.initUndistortRectifyMap(c1["K"], c1["D"], R2, P2, c1["size"], cv2.CV_32FC1)

    fx, fy, cx, cy = P1[0, 0], P1[1, 1], P1[0, 2], P1[1, 2]
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
    baseline = -P2[0, 3] / P2[0, 0]
    cam = (fx, fy, cx, cy, baseline)

    T_rect_body = make_T(R1, np.zeros(3)) @ np.linalg.inv(c0["T_BS"])
    T_body_rect = np.linalg.inv(T_rect_body)

    ts0, names0 = load_cam_index(mav / "cam0")
    ts1, names1 = load_cam_index(mav / "cam1")
    if not np.array_equal(ts0, ts1):
        # some sequences (e.g. V1_02_medium) drop a few frames in one camera: keep frames in both
        common, i0, i1 = np.intersect1d(ts0, ts1, return_indices=True)
        print(f"note: cam0 has {len(ts0)} frames, cam1 has {len(ts1)}; using the {len(common)} in both")
        ts0, ts1 = common, common
        names0 = [names0[k] for k in i0]
        names1 = [names1[k] for k in i1]

    def load_pair(i):
        L = cv2.imread(str(mav / "cam0" / "data" / names0[i]), cv2.IMREAD_GRAYSCALE)
        Rimg = cv2.imread(str(mav / "cam1" / "data" / names1[i]), cv2.IMREAD_GRAYSCALE)
        return cv2.remap(L, *map0, cv2.INTER_LINEAR), cv2.remap(Rimg, *map1, cv2.INTER_LINEAR)

    ts_gt, gt = load_csv(mav / "state_groundtruth_estimate0" / "data.csv")
    p_gt, q_gt = gt[:, 0:3], gt[:, 3:7]

    def gt_pose(j):
        w, x, y, z = q_gt[j]
        return make_T(Rotation.from_quat([x, y, z, w]).as_matrix(), p_gt[j])

    s0 = int(np.searchsorted(ts0, ts_gt[0]))
    j0 = int(np.argmin(np.abs(ts_gt - ts0[s0])))
    T_cw = np.linalg.inv(gt_pose(j0) @ T_body_rect)  # world -> rectified left camera
    end = len(ts0) if args.max_frames <= 0 else min(len(ts0), s0 + args.max_frames)

    print(f"sequence     : {args.seq}")
    print(f"frames       : {s0} to {end - 1} ({end - s0} frames)")
    print(f"BA           : {'off' if args.no_ba else f'window {args.window} keyframes, {args.ba_iters} iterations'}")

    lm = Landmarks()
    kfs = []
    trk_ids = np.zeros(0, dtype=int)
    trk_pts = np.zeros((0, 2), dtype=np.float32)

    def add_keyframe(i, L, Rimg, T_cw):
        """Record a keyframe: stereo-match tracked points, add new landmarks, store observations."""
        nonlocal trk_ids, trk_pts
        ur = stereo_match(L, Rimg, trk_pts)

        # new corners away from existing tracks
        n_new = args.max_feats - len(trk_pts)
        new_ids = np.zeros(0, dtype=int)
        new_pts = np.zeros((0, 2), dtype=np.float32)
        new_ur = np.zeros(0)
        if n_new > 20:
            mask = np.full(L.shape, 255, dtype=np.uint8)
            for p in trk_pts:
                cv2.circle(mask, (int(p[0]), int(p[1])), args.min_dist, 0, -1)
            c = cv2.goodFeaturesToTrack(L, maxCorners=n_new, qualityLevel=0.01,
                                        minDistance=args.min_dist, blockSize=7, mask=mask)
            if c is not None:
                c = c.reshape(-1, 2)
                cur = stereo_match(L, Rimg, c)
                ok = ~np.isnan(cur)
                c, cur = c[ok], cur[ok]
                d = c[:, 0] - cur
                Z = fx * baseline / d
                keep = (Z > 0.1) & (Z < 20)
                c, cur, Z = c[keep], cur[keep], Z[keep]
                Pc = np.stack([(c[:, 0] - cx) * Z / fx, (c[:, 1] - cy) * Z / fy, Z], axis=1)
                T_wc = np.linalg.inv(T_cw)
                Pw = Pc @ T_wc[:3, :3].T + T_wc[:3, 3]
                new_ids = lm.add(Pw)
                new_pts = c.astype(np.float32)
                new_ur = cur

        trk_ids = np.r_[trk_ids, new_ids]
        trk_pts = np.vstack([trk_pts, new_pts]).astype(np.float32)
        kfs.append({"frame": i, "T": T_cw.copy(), "ids": trk_ids.copy(),
                    "uv": trk_pts.astype(np.float64).copy(), "ur": np.r_[ur, new_ur]})
        return len(new_ids)

    # --- first keyframe ---
    prevL, prevR = load_pair(s0)
    add_keyframe(s0, prevL, prevR, T_cw)

    est_ts, est_T = [ts0[s0]], [np.linalg.inv(T_cw) @ T_rect_body]
    frame_of = {s0: 0}
    T_cw_prev = T_cw.copy()
    n_track_log, n_inl_log, kf_flag = [], [], []
    ba_time, ba_log = 0.0, []
    fails = 0
    t_start = time.time()

    for i in range(s0 + 1, end):
        curL, curR = load_pair(i)

        # 1. track the map points into the current frame
        pts, ok = klt(prevL, curL, trk_pts)
        trk_ids, trk_pts = trk_ids[ok], pts[ok]
        good = ~lm.bad[trk_ids]
        trk_ids, trk_pts = trk_ids[good], trk_pts[good]

        # 2. frame-to-map PnP, starting from a constant-velocity guess
        T_pred = (T_cw @ np.linalg.inv(T_cw_prev)) @ T_cw
        ok_pnp, n_inl = False, 0
        if len(trk_ids) >= 15:
            obj = np.ascontiguousarray(lm.pos[trk_ids], dtype=np.float64)
            img = np.ascontiguousarray(trk_pts, dtype=np.float64)
            rvec = cv2.Rodrigues(T_pred[:3, :3])[0].copy()
            tvec = T_pred[:3, 3].reshape(3, 1).copy()
            ok_r, rvec, tvec, inl = cv2.solvePnPRansac(
                obj, img, K, None, rvec, tvec, useExtrinsicGuess=True,
                iterationsCount=100, reprojectionError=args.reproj, confidence=0.999)
            if ok_r and inl is not None and len(inl) >= 15:
                inl = inl.ravel()
                rvec, tvec = cv2.solvePnPRefineLM(obj[inl], img[inl], K, None, rvec, tvec)
                T_new = make_T(cv2.Rodrigues(rvec)[0], tvec)
                step = T_new @ np.linalg.inv(T_cw)
                if (np.linalg.norm(step[:3, 3]) < 0.3 and
                        np.degrees(np.linalg.norm(cv2.Rodrigues(step[:3, :3])[0])) < 20):
                    ok_pnp, n_inl = True, len(inl)
                    keep = np.zeros(len(trk_ids), dtype=bool)
                    keep[inl] = True
                    trk_ids, trk_pts = trk_ids[keep], trk_pts[keep]
        T_cw_prev = T_cw
        if ok_pnp:
            T_cw = T_new
        else:
            T_cw = T_pred
            fails += 1

        # 3. keyframe?
        last = kfs[-1]
        rel = T_cw @ np.linalg.inv(last["T"])
        need_kf = (not ok_pnp or n_inl < args.kf_min_tracks or i - last["frame"] >= args.kf_max_gap
                   or np.linalg.norm(rel[:3, 3]) > args.kf_trans
                   or np.degrees(np.linalg.norm(cv2.Rodrigues(rel[:3, :3])[0])) > args.kf_rot)
        if need_kf:
            if not ok_pnp:  # tracking lost: start fresh tracks from the predicted pose
                trk_ids = np.zeros(0, dtype=int)
                trk_pts = np.zeros((0, 2), dtype=np.float32)
            add_keyframe(i, curL, curR, T_cw)
            if not args.no_ba and len(kfs) >= 2:
                win = kfs[-args.window:]
                n_fixed = 1 if len(win) <= 3 else 2
                tb = time.time()
                bad, e0, e1, n_obs = bundle_adjust(win, n_fixed, lm, cam, args.ba_iters, args.huber)
                ba_time += time.time() - tb
                ba_log.append((e0, e1, n_obs))
                T_cw = kfs[-1]["T"].copy()
                # BA moved earlier keyframes: update their trajectory entries
                for kf in win:
                    if kf["frame"] in frame_of:  # the current frame is added just below
                        est_T[frame_of[kf["frame"]]] = np.linalg.inv(kf["T"]) @ T_rect_body
                keep = ~lm.bad[trk_ids]
                trk_ids, trk_pts = trk_ids[keep], trk_pts[keep]

        frame_of[i] = len(est_ts)
        est_ts.append(ts0[i])
        est_T.append(np.linalg.inv(T_cw) @ T_rect_body)
        n_track_log.append(len(trk_ids))
        n_inl_log.append(n_inl)
        kf_flag.append(need_kf)

        if (i - s0) % 250 == 0:
            el = time.time() - t_start
            print(f"  frame {i:5d}  keyframes {len(kfs):4d}  tracks {len(trk_ids):4d}  "
                  f"landmarks {lm.n:6d}  {(i - s0) / el:5.1f} fps")

        prevL = curL

    runtime = time.time() - t_start
    est_ts = np.array(est_ts, dtype=np.int64)
    est_p = np.array([T[:3, 3] for T in est_T])

    write_tum(out / "vo_tum.txt", est_ts, est_T)
    write_tum(out / "gt_tum.txt", ts_gt, [gt_pose(j) for j in range(len(ts_gt))])

    # --- evaluation (same as stage 1) ---
    def evaluate(ts_e, p_e):
        j = np.clip(np.searchsorted(ts_gt, ts_e), 1, len(ts_gt) - 1)
        j = np.where(np.abs(ts_gt[j - 1] - ts_e) < np.abs(ts_gt[j] - ts_e), j - 1, j)
        m = np.abs(ts_gt[j] - ts_e) < 5_000_000
        ep, gp = p_e[m], p_gt[j[m]]
        Ra, ta = align_se3(ep, gp)
        return ((ts_e[m] - est_ts[0]) / 1e9, ep, gp, ep @ Ra.T + ta,
                np.linalg.norm(ep - gp, axis=1), np.linalg.norm(ep @ Ra.T + ta - gp, axis=1))

    t_rel, ep, gp, ep_al, err_raw, err_al = evaluate(est_ts, est_p)
    path_len = np.linalg.norm(np.diff(gp, axis=0), axis=1).sum()
    ate_al = np.sqrt(np.mean(err_al ** 2))

    # stage 1 on the same frames, for comparison
    s1 = ROOT / "outputs" / "02_stereo_vo" / args.seq / "vo_tum.txt"
    s1_res = None
    if s1.exists():
        d1 = np.loadtxt(s1)
        ts1_ns = np.round(d1[:, 0] * 1e9).astype(np.int64)
        m1 = (ts1_ns >= est_ts[0]) & (ts1_ns <= est_ts[-1])
        if m1.sum() > 10:
            s1_res = evaluate(ts1_ns[m1], d1[m1, 1:4])

    n_inl_log = np.array(n_inl_log)
    print("\n=== Results ===")
    print(f"frames processed      : {len(est_ts)} in {runtime:.1f} s ({len(est_ts) / runtime:.1f} fps)")
    print(f"keyframes             : {len(kfs)} (one every {len(est_ts) / len(kfs):.1f} frames)")
    print(f"landmarks created     : {lm.n}, dropped as bad: {lm.bad[:lm.n].sum()}")
    print(f"PnP failures          : {fails}")
    print(f"mean PnP inliers      : {n_inl_log[n_inl_log > 0].mean():.0f}")
    if ba_log:
        b = np.array(ba_log)
        print(f"BA                    : {len(b)} runs, {ba_time:.1f} s total, "
              f"reprojection RMS {b[:, 0].mean():.2f} -> {b[:, 1].mean():.2f} px, "
              f"{b[:, 2].mean():.0f} observations per run")
    print(f"ground truth path     : {path_len:.1f} m over {t_rel[-1]:.1f} s")
    print(f"ATE RMSE (no alignment)  : {np.sqrt(np.mean(err_raw ** 2)):.3f} m")
    print(f"ATE RMSE (SE3 aligned)   : {ate_al:.3f} m")
    if s1_res is not None:
        print(f"stage 1, same frames     : {np.sqrt(np.mean(s1_res[5] ** 2)):.3f} m aligned, "
              f"{np.sqrt(np.mean(s1_res[4] ** 2)):.3f} m no alignment")

    np.savez(out / "stats.npz", ts=est_ts, n_track=n_track_log, n_inl=n_inl_log,
             kf=np.array(kf_flag), ba=np.array(ba_log) if ba_log else np.zeros((0, 3)))

    # --- plots ---
    fig, ax = plt.subplots(2, 2, figsize=(13, 9))
    a = ax[0, 0]
    a.plot(gp[:, 0], gp[:, 1], "k", lw=1, label="ground truth")
    if s1_res is not None:
        a.plot(s1_res[1][:, 0], s1_res[1][:, 1], "C7", lw=0.8, label="stage 1")
    a.plot(ep[:, 0], ep[:, 1], "C0", lw=1, label="stage 2")
    a.plot(gp[0, 0], gp[0, 1], "go")
    a.set_aspect("equal")
    a.set_xlabel("x (m)")
    a.set_ylabel("y (m)")
    a.set_title("top view (no alignment)")
    a.legend()

    a = ax[0, 1]
    a.plot(t_rel, gp[:, 2], "k", lw=1, label="ground truth")
    a.plot(t_rel, ep[:, 2], "C0", lw=1, label="stage 2")
    a.set_xlabel("time (s)")
    a.set_ylabel("z (m)")
    a.set_title("height")
    a.legend()

    a = ax[1, 0]
    if s1_res is not None:
        a.plot(s1_res[0], s1_res[5], "C7", lw=1, label="stage 1 (aligned)")
    a.plot(t_rel, err_al, "C0", lw=1, label="stage 2 (aligned)")
    a.set_xlabel("time (s)")
    a.set_ylabel("position error (m)")
    a.set_title("error vs ground truth")
    a.legend()

    a = ax[1, 1]
    tt = (est_ts[1:] - est_ts[0]) / 1e9
    a.plot(tt, n_track_log, "C7", lw=0.8, label="tracks after PnP")
    a.plot(tt[np.array(kf_flag)], np.array(n_track_log)[np.array(kf_flag)], "C1.", ms=2, label="keyframe")
    a.set_xlabel("time (s)")
    a.set_ylabel("points")
    a.set_title("tracked map points")
    a.legend()

    fig.suptitle(f"{args.seq} stage 2 ({'no BA' if args.no_ba else 'local BA'}): "
                 f"ATE {ate_al:.3f} m aligned, path {path_len:.1f} m")
    fig.tight_layout()
    fig.savefig(out / "trajectory.png", dpi=120)
    plt.close(fig)
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()

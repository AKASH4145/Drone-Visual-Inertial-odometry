"""
02_stereo_vo.py
Stage 1: frame-to-frame stereo visual odometry on EuRoC MAV.

For every new frame:
1. rectify the left and right images (same maps as 01_check_data.py)
2. detect corners in the previous left image
3. match them into the previous right image with KLT along the same row,
   then triangulate each point from its disparity (Z = f * baseline / d)
4. track the same corners from the previous left image into the current left image
5. solve PnP + RANSAC (3D points from the previous frame, 2D points in the current
   frame) to get the motion between the two frames, then refine on the inliers
6. chain the motions into a trajectory

The first pose is set from ground truth so the trajectory sits in the same world
frame as the ground truth. After that, no ground truth is used.

Outputs (outputs/02_stereo_vo/<seq>/):
- vo_tum.txt, gt_tum.txt : body (IMU) poses in TUM format, for evo
- trajectory.png         : VO vs ground truth, error and inliers over time
- tracks.png             : tracked features on one frame (green inliers, red outliers)
- stats.npz              : per-frame feature counts

Run from the project root:
    python scripts\02_stereo_vo.py
    python scripts\02_stereo_vo.py --max-frames 300     (quick test)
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
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parent.parent

LK = dict(winSize=(21, 21), maxLevel=3,
          criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))


# ---------- loading ----------

def load_cam(cam_dir):
    with open(cam_dir / "sensor.yaml") as f:
        y = yaml.safe_load(f)
    fu, fv, cu, cv_ = y["intrinsics"]
    K = np.array([[fu, 0, cu], [0, fv, cv_], [0, 0, 1]], dtype=float)
    D = np.array(y["distortion_coefficients"], dtype=float)
    T_BS = np.array(y["T_BS"]["data"], dtype=float).reshape(4, 4)  # camera -> body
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


# ---------- small helpers ----------

def make_T(R, t):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.ravel(t)
    return T


def ts_str(ns):
    # exact seconds string from int nanoseconds (no float rounding)
    return f"{ns // 1_000_000_000}.{ns % 1_000_000_000:09d}"


def write_tum(path, ts, poses):
    with open(path, "w") as f:
        for ns, T in zip(ts, poses):
            q = Rotation.from_matrix(T[:3, :3]).as_quat()  # x, y, z, w
            p = T[:3, 3]
            f.write(f"{ts_str(int(ns))} {p[0]:.6f} {p[1]:.6f} {p[2]:.6f} "
                    f"{q[0]:.8f} {q[1]:.8f} {q[2]:.8f} {q[3]:.8f}\n")


def klt(img0, img1, pts0, fb_thresh=1.0):
    """Track pts0 (N,2) from img0 to img1 with a forward-backward check."""
    if len(pts0) == 0:
        return pts0.copy(), np.zeros(0, dtype=bool)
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
    """Rotation + translation (no scale) that best maps est points onto gt points."""
    mu_e, mu_g = est.mean(0), gt.mean(0)
    H = (est - mu_e).T @ (gt - mu_g)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    t = mu_g - R @ mu_e
    return R, t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default="V1_01_easy")
    ap.add_argument("--max-frames", type=int, default=0, help="0 = whole sequence")
    ap.add_argument("--max-feats", type=int, default=500)
    ap.add_argument("--reproj", type=float, default=1.5, help="RANSAC reprojection threshold (px)")
    ap.add_argument("--max-step", type=float, default=0.15, help="reject motions larger than this per frame (m)")
    ap.add_argument("--debug-frame", type=int, default=600)
    args = ap.parse_args()

    mav = ROOT / "data" / args.seq / "mav0"
    out = ROOT / "outputs" / "02_stereo_vo" / args.seq
    out.mkdir(parents=True, exist_ok=True)

    # --- calibration and rectification ---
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

    # rectified left camera <-> body (IMU) frame
    T_rect_cam0 = make_T(R1, np.zeros(3))            # X_rect = R1 * X_cam0
    T_rect_body = T_rect_cam0 @ np.linalg.inv(c0["T_BS"])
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

    # --- ground truth (only the first pose is used to start the VO) ---
    ts_gt, gt = load_csv(mav / "state_groundtruth_estimate0" / "data.csv")
    p_gt = gt[:, 0:3]
    q_gt = gt[:, 3:7]  # w, x, y, z

    def gt_pose(j):
        w, x, y, z = q_gt[j]
        return make_T(Rotation.from_quat([x, y, z, w]).as_matrix(), p_gt[j])

    s0 = int(np.searchsorted(ts0, ts_gt[0]))
    j0 = int(np.argmin(np.abs(ts_gt - ts0[s0])))
    T_w_rect = gt_pose(j0) @ T_body_rect

    end = len(ts0) if args.max_frames <= 0 else min(len(ts0), s0 + args.max_frames)

    print(f"sequence     : {args.seq}")
    print(f"frames       : {s0} to {end - 1} ({end - s0} frames)")
    print(f"baseline     : {baseline:.4f} m, focal {fx:.1f} px")

    # --- main loop ---
    prevL, prevR = load_pair(s0)
    est_ts = [ts0[s0]]
    est_poses = [T_w_rect @ T_rect_body]
    n_stereo, n_track, n_inl = [], [], []
    T_rel_last = np.eye(4)
    fails = 0
    t_start = time.time()

    for i in range(s0 + 1, end):
        curL, curR = load_pair(i)

        # 1. corners in the previous left image
        pts = cv2.goodFeaturesToTrack(prevL, maxCorners=args.max_feats, qualityLevel=0.01,
                                      minDistance=12, blockSize=7)
        pts = pts.reshape(-1, 2) if pts is not None else np.zeros((0, 2), np.float32)

        # 2. stereo match along the row, then triangulate
        ptsR, ok_s = klt(prevL, prevR, pts)
        disp = pts[:, 0] - ptsR[:, 0]
        ok_s &= (np.abs(pts[:, 1] - ptsR[:, 1]) < 1.0) & (disp > 1.0) & (disp < 150)
        pL, d = pts[ok_s], disp[ok_s]
        Z = fx * baseline / d
        X = (pL[:, 0] - cx) * Z / fx
        Y = (pL[:, 1] - cy) * Z / fy
        pts3d = np.stack([X, Y, Z], axis=1)
        keep = (Z > 0.1) & (Z < 20)
        pL, pts3d = pL[keep], pts3d[keep]

        # 3. track into the current left image
        pC, ok_t = klt(prevL, curL, pL)
        obj = np.ascontiguousarray(pts3d[ok_t], dtype=np.float64)
        img = np.ascontiguousarray(pC[ok_t], dtype=np.float64)

        # 4. PnP + RANSAC, then refine on inliers
        good, inl = False, np.zeros(0, dtype=int)
        if len(obj) >= 12:
            ok, rvec, tvec, inl_r = cv2.solvePnPRansac(
                obj, img, K, None, iterationsCount=200,
                reprojectionError=args.reproj, confidence=0.999)
            if ok and inl_r is not None and len(inl_r) >= 12:
                inl = inl_r.ravel()
                rvec, tvec = cv2.solvePnPRefineLM(obj[inl], img[inl], K, None, rvec, tvec)
                T_rel = make_T(cv2.Rodrigues(rvec)[0], tvec)  # prev camera -> current camera
                step = np.linalg.norm(tvec)
                ang = np.degrees(np.linalg.norm(rvec))
                good = step < args.max_step and ang < 15

        if not good:
            T_rel = T_rel_last  # fall back to constant velocity
            fails += 1

        # 5. chain: camera pose in world
        T_w_rect = T_w_rect @ np.linalg.inv(T_rel)
        T_rel_last = T_rel

        est_ts.append(ts0[i])
        est_poses.append(T_w_rect @ T_rect_body)
        n_stereo.append(len(pL))
        n_track.append(len(obj))
        n_inl.append(len(inl) if good else 0)

        if i == args.debug_frame:
            vis = cv2.cvtColor(curL, cv2.COLOR_GRAY2BGR)
            in_mask = np.zeros(len(img), dtype=bool)
            in_mask[inl] = True
            p_prev = pL[ok_t]
            for a, b, m in zip(p_prev, img, in_mask):
                col = (0, 255, 0) if m else (0, 0, 255)
                cv2.line(vis, tuple(np.int32(a)), tuple(np.int32(b)), col, 1)
                cv2.circle(vis, tuple(np.int32(b)), 2, col, -1)
            cv2.putText(vis, f"frame {i}: {in_mask.sum()} inliers / {len(img)} tracked",
                        (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            cv2.imwrite(str(out / "tracks.png"), vis)

        if (i - s0) % 250 == 0:
            el = time.time() - t_start
            print(f"  frame {i:5d}  inliers {n_inl[-1]:4d}  {(i - s0) / el:5.1f} fps")

        prevL, prevR = curL, curR

    runtime = time.time() - t_start
    est_ts = np.array(est_ts, dtype=np.int64)
    est_p = np.array([T[:3, 3] for T in est_poses])

    # --- save trajectories for evo ---
    write_tum(out / "vo_tum.txt", est_ts, est_poses)
    write_tum(out / "gt_tum.txt", ts_gt, [gt_pose(j) for j in range(len(ts_gt))])

    # --- evaluation: match each VO pose to the nearest ground truth sample ---
    j = np.clip(np.searchsorted(ts_gt, est_ts), 1, len(ts_gt) - 1)
    j = np.where(np.abs(ts_gt[j - 1] - est_ts) < np.abs(ts_gt[j] - est_ts), j - 1, j)
    m = np.abs(ts_gt[j] - est_ts) < 5_000_000  # within 5 ms
    ep, gp = est_p[m], p_gt[j[m]]
    t_rel = (est_ts[m] - est_ts[0]) / 1e9

    err_raw = np.linalg.norm(ep - gp, axis=1)
    Ra, ta = align_se3(ep, gp)
    ep_al = ep @ Ra.T + ta
    err_al = np.linalg.norm(ep_al - gp, axis=1)
    path_len = np.linalg.norm(np.diff(gp, axis=0), axis=1).sum()

    n_inl = np.array(n_inl)
    print("\n=== Results ===")
    print(f"frames processed      : {len(est_ts)} in {runtime:.1f} s ({len(est_ts) / runtime:.1f} fps)")
    print(f"PnP failures          : {fails} (constant velocity used)")
    print(f"mean stereo points    : {np.mean(n_stereo):.0f}")
    print(f"mean tracked points   : {np.mean(n_track):.0f}")
    print(f"mean PnP inliers      : {n_inl[n_inl > 0].mean():.0f}")
    print(f"ground truth path     : {path_len:.1f} m over {t_rel[-1]:.1f} s")
    print(f"ATE RMSE (start from GT, no alignment) : {np.sqrt(np.mean(err_raw ** 2)):.3f} m")
    print(f"ATE RMSE (SE3 aligned)                 : {np.sqrt(np.mean(err_al ** 2)):.3f} m")
    print(f"final position error  : {err_raw[-1]:.3f} m ({100 * err_raw[-1] / path_len:.2f}% of path)")

    np.savez(out / "stats.npz", ts=est_ts, n_stereo=n_stereo, n_track=n_track, n_inl=n_inl)

    # --- plots ---
    fig, ax = plt.subplots(2, 2, figsize=(13, 9))
    a = ax[0, 0]
    a.plot(gp[:, 0], gp[:, 1], "k", lw=1, label="ground truth")
    a.plot(ep[:, 0], ep[:, 1], "C0", lw=1, label="stereo VO")
    a.plot(gp[0, 0], gp[0, 1], "go", label="start")
    a.set_aspect("equal")
    a.set_xlabel("x (m)")
    a.set_ylabel("y (m)")
    a.set_title("top view")
    a.legend()

    a = ax[0, 1]
    a.plot(t_rel, gp[:, 2], "k", lw=1, label="ground truth")
    a.plot(t_rel, ep[:, 2], "C0", lw=1, label="stereo VO")
    a.set_xlabel("time (s)")
    a.set_ylabel("z (m)")
    a.set_title("height")
    a.legend()

    a = ax[1, 0]
    a.plot(t_rel, err_raw, "C3", lw=1, label="no alignment")
    a.plot(t_rel, err_al, "C2", lw=1, label="SE3 aligned")
    a.set_xlabel("time (s)")
    a.set_ylabel("position error (m)")
    a.set_title("error vs ground truth")
    a.legend()

    a = ax[1, 1]
    tt = (est_ts[1:] - est_ts[0]) / 1e9
    a.plot(tt, n_track, "C7", lw=0.8, label="tracked")
    a.plot(tt, n_inl, "C0", lw=0.8, label="PnP inliers")
    a.set_xlabel("time (s)")
    a.set_ylabel("points")
    a.set_title("features per frame")
    a.legend()

    fig.suptitle(f"{args.seq} stereo VO: ATE {np.sqrt(np.mean(err_al ** 2)):.3f} m (aligned), "
                 f"path {path_len:.1f} m")
    fig.tight_layout()
    fig.savefig(out / "trajectory.png", dpi=120)
    plt.close(fig)

    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()

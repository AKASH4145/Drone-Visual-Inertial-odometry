"""
09_loop_closure.py
Stage 4: loop closure and pose-graph optimisation on top of the stage 3 VIO.
This is the step that turns visual-inertial odometry into SLAM.

1. Keyframes: every N-th frame of the VIO trajectory.
2. Place recognition: ORB features of each new keyframe are matched against every
   older keyframe (more than --min-gap seconds back). Appearance only: the pose
   estimate is not used to pick candidates.
3. Verification: for the best candidates, the old keyframe's features get a 3D
   position from stereo, and PnP + RANSAC finds the relative pose between the two
   views. A loop is accepted only with enough inliers.
4. Pose graph: one node per keyframe, an edge for the VIO motion between consecutive
   keyframes, and an edge for every accepted loop. Optimised in 4-DoF
   (x, y, z, yaw) like VINS-Mono: roll and pitch are already held by gravity in the
   ESKF, so only position and heading drift. A Cauchy robust loss limits the damage
   of a wrong loop.

Two outputs:
- causal: each pose only uses loops found up to that moment (what a drone would
  have in flight). The graph is re-optimised whenever a new loop is accepted.
- final: the whole flight corrected after the last loop (best possible map).

Outputs (outputs/09_loop/<seq>/):
- slam_tum.txt (final), slam_causal_tum.txt, gt_tum.txt
- loops.png : trajectories with the loop edges, error and heading error over time
- loops.csv : every accepted loop (keyframe times, inliers)

Run from the project root (stage 3 must have been run):
    python scripts\\09_loop_closure.py --seq V1_01_easy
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
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parent.parent
LK = dict(winSize=(21, 21), maxLevel=3,
          criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))


# ---------- loading (same conventions as the other stages) ----------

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


def load_gt(mav):
    path = mav / "state_groundtruth_estimate0" / "data.csv"
    ts = np.loadtxt(path, delimiter=",", comments="#", usecols=0, dtype=np.int64)
    d = np.loadtxt(path, delimiter=",", comments="#", usecols=range(1, 8))
    T = np.tile(np.eye(4), (len(ts), 1, 1))
    T[:, :3, :3] = Rotation.from_quat(d[:, [4, 5, 6, 3]]).as_matrix()
    T[:, :3, 3] = d[:, 0:3]
    return ts, T


def ts_str(ns):
    return f"{ns // 1_000_000_000}.{ns % 1_000_000_000:09d}"


def write_tum(path, ts, T):
    with open(path, "w") as f:
        for ns, M in zip(ts, T):
            q = Rotation.from_matrix(M[:3, :3]).as_quat()
            p = M[:3, 3]
            f.write(f"{ts_str(int(ns))} {p[0]:.6f} {p[1]:.6f} {p[2]:.6f} "
                    f"{q[0]:.8f} {q[1]:.8f} {q[2]:.8f} {q[3]:.8f}\n")


def align_se3(est, gt):
    mu_e, mu_g = est.mean(0), gt.mean(0)
    H = (est - mu_e).T @ (gt - mu_g)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    return R, mu_g - R @ mu_e


# ---------- yaw handling (world z is up) ----------

def Rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class Yaw:
    """Heading of a body frame = direction of one body axis projected on the floor.
    The axis is the one that stays most horizontal over the flight (for EuRoC that is
    roughly the camera's viewing direction, because the IMU x axis points up)."""

    def __init__(self, Rs):
        vert = np.abs(Rs[:, 2, :]).mean(0)  # world-z component of each body axis
        self.axis = np.eye(3)[int(np.argmin(vert))]

    def __call__(self, R):
        v = R @ self.axis
        return np.arctan2(v[1], v[0])


# ---------- keyframe features ----------

def klt_row_match(L, R, pts):
    """Stereo depth for keypoints: track them into the right image along the same row."""
    ur = np.full(len(pts), np.nan)
    if len(pts) == 0:
        return ur
    p0 = pts.reshape(-1, 1, 2).astype(np.float32)
    p1, st, _ = cv2.calcOpticalFlowPyrLK(L, R, p0, None, **LK)
    pb, st2, _ = cv2.calcOpticalFlowPyrLK(R, L, p1, None, **LK)
    fb = np.linalg.norm(p0 - pb, axis=2).ravel()
    p1 = p1.reshape(-1, 2)
    ok = (st.ravel() == 1) & (st2.ravel() == 1) & (fb < 1.0) & (np.abs(p1[:, 1] - pts[:, 1]) < 1.0)
    d = pts[:, 0] - p1[:, 0]
    ok &= (d > 1.0) & (d < 150)
    ur[ok] = p1[ok, 0]
    return ur


# ---------- 4-DoF pose graph ----------

def optimise(nodes_p, nodes_yaw, Rrp, edges, n_fix=1, loss_scale=2.0):
    """
    nodes_p (N,3), nodes_yaw (N,), Rrp (N,3,3): roll/pitch part of each node (fixed).
    edges: list of (i, j, t_ij (body i frame), dyaw_ij, sigma_t, sigma_yaw, kind).
    Residual per edge (4): Rz(yaw_i)^T (p_j - p_i) - Rrp_i t_ij, and yaw_j - yaw_i - dyaw_ij,
    each divided by its sigma. Node 0 is fixed (removes the gauge freedom).
    """
    N = len(nodes_p)
    E = len(edges)
    ei = np.array([e[0] for e in edges])
    ej = np.array([e[1] for e in edges])
    tmeas = np.array([Rrp[e[0]] @ e[2] for e in edges])  # measured step in node i's yaw frame
    dyaw = np.array([e[3] for e in edges])
    st = np.array([e[4] for e in edges])
    sy = np.array([e[5] for e in edges])
    free = np.arange(n_fix, N)
    x0 = np.c_[nodes_p[free], nodes_yaw[free]].ravel()

    def unpack(x):
        P, Y = nodes_p.copy(), nodes_yaw.copy()
        v = x.reshape(-1, 4)
        P[free], Y[free] = v[:, :3], v[:, 3]
        return P, Y

    def res(x):
        P, Y = unpack(x)
        c, s = np.cos(Y[ei]), np.sin(Y[ei])
        d = P[ej] - P[ei]
        local = np.stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1], d[:, 2]], 1)
        rt = (local - tmeas) / st[:, None]
        ry = wrap(Y[ej] - Y[ei] - dyaw) / sy
        return np.c_[rt, ry].ravel()

    A = lil_matrix((4 * E, 4 * len(free)), dtype=int)
    col = {n: k for k, n in enumerate(free)}
    for k, (i, j) in enumerate(zip(ei, ej)):
        for n in (i, j):
            if n in col:
                A[4 * k:4 * k + 4, 4 * col[n]:4 * col[n] + 4] = 1
    r = least_squares(res, x0, jac_sparsity=A.tocsr(), method="trf", loss="cauchy",
                      f_scale=loss_scale, max_nfev=50, x_scale="jac")
    P, Y = unpack(r.x)
    # report which loop edges the robust loss effectively ignored
    rr = r.fun.reshape(-1, 4)
    return P, Y, np.linalg.norm(rr, axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default="V1_01_easy")
    ap.add_argument("--poses", default="04_eskf/{seq}/vio_tum.txt", help="input trajectory (relative to outputs/)")
    ap.add_argument("--kf-step", type=int, default=10, help="keyframe every N camera frames")
    ap.add_argument("--min-gap", type=float, default=10.0, help="only look for loops this many seconds back")
    ap.add_argument("--min-matches", type=int, default=40, help="ORB matches needed to try verification")
    ap.add_argument("--min-inliers", type=int, default=30, help="PnP inliers needed to accept a loop")
    ap.add_argument("--max-loops-per-kf", type=int, default=2)
    ap.add_argument("--odo-sigma-t", type=float, default=0.02, help="VIO step noise, translation (m)")
    ap.add_argument("--odo-sigma-yaw", type=float, default=0.3, help="VIO step noise, yaw (deg)")
    ap.add_argument("--loop-sigma-t", type=float, default=0.05)
    ap.add_argument("--loop-sigma-yaw", type=float, default=1.0)
    args = ap.parse_args()

    mav = ROOT / "data" / args.seq / "mav0"
    out = ROOT / "outputs" / "09_loop" / args.seq
    out.mkdir(parents=True, exist_ok=True)

    # --- rectification (same as all other stages) ---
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
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
    baseline = -P2[0, 3] / P2[0, 0]
    T_rect_body = np.eye(4)
    T_rect_body[:3, :3] = R1
    T_rect_body = T_rect_body @ np.linalg.inv(c0["T_BS"])
    T_body_rect = np.linalg.inv(T_rect_body)

    ts0, names0 = load_cam_index(mav / "cam0")
    ts1, names1 = load_cam_index(mav / "cam1")
    if not np.array_equal(ts0, ts1):
        common, i0, i1 = np.intersect1d(ts0, ts1, return_indices=True)
        ts0, names0, names1 = common, [names0[k] for k in i0], [names1[k] for k in i1]
    name_of = {int(t): (a, b) for t, a, b in zip(ts0, names0, names1)}

    # --- VIO trajectory and keyframes ---
    ts_v, T_v = load_tum(ROOT / "outputs" / args.poses.format(seq=args.seq))
    has_img = np.array([int(t) in name_of for t in ts_v])
    ts_v, T_v = ts_v[has_img], T_v[has_img]
    kf_idx = np.arange(0, len(ts_v), args.kf_step)
    N = len(kf_idx)
    yaw_of = Yaw(T_v[:, :3, :3])
    vio_yaw = np.array([yaw_of(T_v[k, :3, :3]) for k in kf_idx])
    Rrp = np.array([Rz(-y) @ T_v[k, :3, :3] for y, k in zip(vio_yaw, kf_idx)])
    vio_p = T_v[kf_idx, :3, 3]
    t_kf = (ts_v[kf_idx] - ts_v[0]) / 1e9
    print(f"sequence  : {args.seq}, {len(ts_v)} VIO poses, {N} keyframes (every {args.kf_step} frames)")

    orb = cv2.ORB_create(nfeatures=600, scaleFactor=1.2, nlevels=8, fastThreshold=12)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)

    # graph state (grows as keyframes arrive)
    cur_p = np.zeros((N, 3))
    cur_yaw = np.zeros(N)
    edges = []
    loops = []
    feats = []
    corr_causal = []  # world correction (yaw, translation) in use at each keyframe, online
    sig_odo_y, sig_loop_y = np.radians(args.odo_sigma_yaw), np.radians(args.loop_sigma_yaw)
    t_start, t_opt = time.time(), 0.0

    for n, k in enumerate(kf_idx):
        a, b = name_of[int(ts_v[k])]
        L = cv2.remap(cv2.imread(str(mav / "cam0" / "data" / a), cv2.IMREAD_GRAYSCALE), *map0, cv2.INTER_LINEAR)
        Rr = cv2.remap(cv2.imread(str(mav / "cam1" / "data" / b), cv2.IMREAD_GRAYSCALE), *map1, cv2.INTER_LINEAR)
        kp, des = orb.detectAndCompute(L, None)
        pts = np.float32([p.pt for p in kp]) if kp else np.zeros((0, 2), np.float32)
        ur = klt_row_match(L, Rr, pts)
        Z = fx * baseline / (pts[:, 0] - ur) if len(pts) else np.zeros(0)
        P3 = np.stack([(pts[:, 0] - cx) * Z / fx, (pts[:, 1] - cy) * Z / fy, Z], 1) if len(pts) else np.zeros((0, 3))
        feats.append({"pts": pts, "des": des, "P3": P3})

        # new node: start from the previous corrected node + the VIO step (odometry edge)
        if n == 0:
            cur_p[0], cur_yaw[0] = vio_p[0], vio_yaw[0]
        else:
            m = n - 1
            T_ij = np.linalg.inv(T_v[kf_idx[m]]) @ T_v[k]
            dy = wrap(vio_yaw[n] - vio_yaw[m])
            step = np.linalg.norm(T_ij[:3, 3])
            edges.append((m, n, T_ij[:3, 3], dy, args.odo_sigma_t + 0.02 * step, sig_odo_y, "odo"))
            cur_yaw[n] = cur_yaw[m] + dy
            cur_p[n] = cur_p[m] + Rz(cur_yaw[m]) @ (Rrp[m] @ T_ij[:3, 3])

        # place recognition against older keyframes (appearance only)
        new_loop = False
        if des is not None and len(des) > 50:
            cands = []
            for m in range(n):
                if t_kf[n] - t_kf[m] < args.min_gap or feats[m]["des"] is None:
                    continue
                pairs = bf.knnMatch(feats[m]["des"], des, k=2)
                good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
                if len(good) >= args.min_matches:
                    cands.append((len(good), m, good))
            cands.sort(key=lambda c: -c[0])
            accepted = 0
            for _, m, good in cands[:4]:
                if accepted >= args.max_loops_per_kf:
                    break
                fm = feats[m]
                qi = np.array([g.queryIdx for g in good])
                ti = np.array([g.trainIdx for g in good])
                ok = np.isfinite(fm["P3"][qi, 2]) & (fm["P3"][qi, 2] > 0.2) & (fm["P3"][qi, 2] < 8)
                if ok.sum() < args.min_inliers:
                    continue
                obj = np.ascontiguousarray(fm["P3"][qi[ok]], dtype=np.float64)
                img = np.ascontiguousarray(pts[ti[ok]], dtype=np.float64)
                okp, rvec, tvec, inl = cv2.solvePnPRansac(obj, img, K, None, iterationsCount=200,
                                                          reprojectionError=2.0, confidence=0.999)
                if not okp or inl is None or len(inl) < args.min_inliers:
                    continue
                inl = inl.ravel()
                rvec, tvec = cv2.solvePnPRefineLM(obj[inl], img[inl], K, None, rvec, tvec)
                T_cn_cm = np.eye(4)  # old camera m seen from new camera n
                T_cn_cm[:3, :3] = cv2.Rodrigues(rvec)[0]
                T_cn_cm[:3, 3] = tvec.ravel()
                T_bm_bn = T_body_rect @ np.linalg.inv(T_cn_cm) @ T_rect_body
                dy = wrap(yaw_of(T_v[kf_idx[m], :3, :3] @ T_bm_bn[:3, :3]) - vio_yaw[m])
                edges.append((m, n, T_bm_bn[:3, 3], dy, args.loop_sigma_t, sig_loop_y, "loop"))
                loops.append((m, n, len(inl), len(good)))
                accepted += 1
                new_loop = True

        # re-optimise the graph so far whenever a loop was added (online / causal)
        if new_loop:
            to = time.time()
            P, Y, _ = optimise(cur_p[:n + 1].copy(), cur_yaw[:n + 1].copy(), Rrp[:n + 1],
                               edges, n_fix=1)
            t_opt += time.time() - to
            cur_p[:n + 1], cur_yaw[:n + 1] = P, Y
        corr_causal.append((cur_yaw[n] - vio_yaw[n], cur_p[n].copy()))

        if (n + 1) % 50 == 0:
            print(f"  {n + 1:4d}/{N} keyframes  {len(loops):4d} loops  {time.time() - t_start:5.1f} s")

    # final: one more pass over the full graph (same edges, all nodes)
    P_fin, Y_fin, rnorm = optimise(cur_p.copy(), cur_yaw.copy(), Rrp, edges, n_fix=1)
    loop_res = rnorm[[k for k, e in enumerate(edges) if e[6] == "loop"]]

    # --- apply corrections to every frame ---
    def corrected(T, yaw_new, p_new, yaw_old, p_old):
        """World correction that moves the VIO pose of a keyframe onto its graph pose."""
        C = np.eye(4)
        C[:3, :3] = Rz(yaw_new - yaw_old)
        C[:3, 3] = p_new - C[:3, :3] @ p_old
        return C @ T

    kf_of_frame = np.clip(np.searchsorted(kf_idx, np.arange(len(ts_v)), side="right") - 1, 0, N - 1)
    T_fin, T_cau = [], []
    for f in range(len(ts_v)):
        n = kf_of_frame[f]
        # final: interpolate the correction between the keyframes around this frame
        n2 = min(n + 1, N - 1)
        w = 0.0 if n2 == n else (f - kf_idx[n]) / (kf_idx[n2] - kf_idx[n])
        # interpolate the heading correction the short way round (avoid a 360 deg jump when
        # the heading crosses +-180 deg between the two keyframes)
        d1 = wrap(Y_fin[n] - vio_yaw[n])
        d2 = d1 + wrap((Y_fin[n2] - vio_yaw[n2]) - d1)
        dy = (1 - w) * d1 + w * d2
        C1 = P_fin[n] - Rz(Y_fin[n] - vio_yaw[n]) @ vio_p[n]
        C2 = P_fin[n2] - Rz(Y_fin[n2] - vio_yaw[n2]) @ vio_p[n2]
        C = np.eye(4)
        C[:3, :3] = Rz(dy)
        C[:3, 3] = (1 - w) * C1 + w * C2
        T_fin.append(C @ T_v[f])
        # causal: the correction that was in use when the last keyframe arrived
        dyc, pc = corr_causal[n]
        T_cau.append(corrected(T_v[f], vio_yaw[n] + dyc, pc, vio_yaw[n], vio_p[n]))
    T_fin, T_cau = np.array(T_fin), np.array(T_cau)

    write_tum(out / "slam_tum.txt", ts_v, T_fin)
    write_tum(out / "slam_causal_tum.txt", ts_v, T_cau)
    ts_gt, T_gt = load_gt(mav)
    write_tum(out / "gt_tum.txt", ts_gt, T_gt)
    with open(out / "loops.csv", "w") as f:
        f.write("t_old_s,t_new_s,inliers,matches\n")
        for m, n, inl, mt in loops:
            f.write(f"{t_kf[m]:.2f},{t_kf[n]:.2f},{inl},{mt}\n")

    # --- evaluation ---
    j = np.clip(np.searchsorted(ts_gt, ts_v), 1, len(ts_gt) - 1)
    j = np.where(np.abs(ts_gt[j - 1] - ts_v) < np.abs(ts_gt[j] - ts_v), j - 1, j)
    ok = np.abs(ts_gt[j] - ts_v) < 5_000_000
    gp = T_gt[j[ok], :3, 3]
    tt = (ts_v[ok] - ts_v[0]) / 1e9

    def ate(T):
        p = T[ok, :3, 3]
        Ra, ta = align_se3(p, gp)
        e = np.linalg.norm(p @ Ra.T + ta - gp, axis=1)
        return np.sqrt(np.mean(e ** 2)), np.sqrt(np.mean(np.linalg.norm(p - gp, axis=1) ** 2)), e

    def heading(T):
        return np.degrees(np.abs(wrap(np.array([yaw_of(M[:3, :3]) for M in T[ok]]) -
                                      np.array([yaw_of(M[:3, :3]) for M in T_gt[j[ok]]]))))

    q4 = np.array_split(np.arange(ok.sum()), 4)
    quart = lambda h: ", ".join(f"{h[ix].mean():.2f}" for ix in q4)
    res = {name: (ate(T), heading(T)) for name, T in [("VIO", T_v), ("SLAM causal", T_cau), ("SLAM final", T_fin)]}

    print("\n=== Results ===")
    print(f"keyframes / loops      : {N} / {len(loops)}  (graph optimisation {t_opt:.1f} s, total {time.time() - t_start:.1f} s)")
    if len(loop_res):
        print(f"loop edges after opt.  : median residual {np.median(loop_res):.2f} sigma, "
              f"{np.sum(loop_res > 4)} look wrong (> 4 sigma, down-weighted by the robust loss)")
    for name, ((a_al, a_raw, _), h) in res.items():
        print(f"{name:12s}: ATE {a_al:.3f} m aligned, {a_raw:.3f} m no align | heading error by quarter {quart(h)} deg")

    # --- plots ---
    fig, ax = plt.subplots(1, 3, figsize=(18, 5.5))
    a = ax[0]
    a.plot(gp[:, 0], gp[:, 1], "k", lw=1, label="ground truth")
    a.plot(T_v[ok, 0, 3], T_v[ok, 1, 3], "C7", lw=0.8, label="VIO")
    a.plot(T_fin[ok, 0, 3], T_fin[ok, 1, 3], "C0", lw=1, label="SLAM (final)")
    for m, n, _, _ in loops:
        a.plot([P_fin[m, 0], P_fin[n, 0]], [P_fin[m, 1], P_fin[n, 1]], "r-", lw=0.6, alpha=0.6)
    a.plot([], [], "r-", lw=0.6, label=f"loop closures ({len(loops)})")
    a.set_aspect("equal")
    a.set_title(f"{args.seq}: top view (no alignment)")
    a.set_xlabel("x (m)")
    a.set_ylabel("y (m)")
    a.legend(fontsize=8)

    a = ax[1]
    for name, col in [("VIO", "C7"), ("SLAM causal", "C1"), ("SLAM final", "C0")]:
        a.plot(tt, res[name][0][2], col, lw=1, label=f"{name} ({res[name][0][0]:.3f} m)")
    for m, n, _, _ in loops:
        a.axvline(t_kf[n], color="r", lw=0.3, alpha=0.3)
    a.set_title("position error, SE3 aligned (red lines: loop found)")
    a.set_xlabel("time (s)")
    a.set_ylabel("m")
    a.legend(fontsize=8)

    a = ax[2]
    for name, col in [("VIO", "C7"), ("SLAM causal", "C1"), ("SLAM final", "C0")]:
        a.plot(tt, res[name][1], col, lw=1, label=name)
    a.set_title("heading (yaw) error")
    a.set_xlabel("time (s)")
    a.set_ylabel("deg")
    a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "loops.png", dpi=110)
    plt.close(fig)
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()

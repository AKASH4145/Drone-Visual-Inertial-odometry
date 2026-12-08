"""
02b_diagnose.py
Find where the stage 1 VO error comes from, using vo_tum.txt and gt_tum.txt.

The VO error stays bounded (it does not grow over the flight) but the error per
metre (RPE) is large, so it looks like a fixed error, not drift. Scale was ruled
out with evo (-as gave 1.012). This script tests the two other usual causes:

1. Time offset: compare VO with ground truth shifted by dt, for dt from -0.3 to +0.3 s.
   If one dt clearly lowers ATE and RPE, the clocks are offset.
2. Lever arm: fit a fixed 3D offset d (in the body frame) so that
   p_vo + R_vo * d matches ground truth. If a few cm of d removes most of the
   error, the camera-to-body offset is being applied wrong (or GT refers to a
   different point on the drone).

Run from the project root:
    python scripts\02b_diagnose.py                          (stage 1, V1_01_easy)
    python scripts\02b_diagnose.py --stage 03_local_ba --seq V1_02_medium
"""

import argparse
from pathlib import Path

import numpy as np
import yaml
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation, Slerp

ROOT = Path(__file__).resolve().parent.parent


def load_tum(path):
    d = np.loadtxt(path)
    return d[:, 0], d[:, 1:4], Rotation.from_quat(d[:, 4:8])


def align_se3(est, gt):
    mu_e, mu_g = est.mean(0), gt.mean(0)
    H = (est - mu_e).T @ (gt - mu_g)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    return R, mu_g - R @ mu_e


def ate(p_est, p_gt):
    R, t = align_se3(p_est, p_gt)
    return np.sqrt(np.mean(np.sum((p_est @ R.T + t - p_gt) ** 2, axis=1)))


def rpe(p_est, R_est, p_gt, R_gt, delta=1.0):
    """Translation error over consecutive ~1 m segments (same idea as evo_rpe --delta 1 --delta_unit m)."""
    dist = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p_gt, axis=0), axis=1))])
    idx = [0]
    for k in range(1, len(dist)):
        if dist[k] - dist[idx[-1]] >= delta:
            idx.append(k)
    errs = []
    for i, j in zip(idx[:-1], idx[1:]):
        g = R_gt[i].T @ (p_gt[j] - p_gt[i])
        v = R_est[i].T @ (p_est[j] - p_est[i])
        errs.append(np.linalg.norm(g - v))
    errs = np.array(errs)
    return np.sqrt(np.mean(errs ** 2)), len(errs)


def segment_vectors(p_est, R_est, p_gt, R_gt, delta=1.0):
    """1 m segments: displacement in the body frame of the segment start, for GT and VO."""
    dist = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p_gt, axis=0), axis=1))])
    idx = [0]
    for k in range(1, len(dist)):
        if dist[k] - dist[idx[-1]] >= delta:
            idx.append(k)
    G, V = [], []
    for i, j in zip(idx[:-1], idx[1:]):
        G.append(R_gt[i].T @ (p_gt[j] - p_gt[i]))
        V.append(R_est[i].T @ (p_est[j] - p_est[i]))
    return np.array(G), np.array(V)


def gt_at(t_gt, p_gt, slerp, t_query):
    p = np.stack([np.interp(t_query, t_gt, p_gt[:, k]) for k in range(3)], axis=1)
    return p, slerp(t_query).as_matrix()


def fit_lever(p_vo, R_vo, p_gt, iters=10):
    """Fit d so that align(p_vo + R_vo d) matches p_gt."""
    d = np.zeros(3)
    A = R_vo.reshape(-1, 3)  # (3N, 3): stacked rotation matrices
    for _ in range(iters):
        p_corr = p_vo + R_vo @ d
        Ra, ta = align_se3(p_corr, p_gt)
        b = ((p_gt - ta) @ Ra - p_vo).ravel()  # Ra^T (p_gt - ta) - p_vo
        d = np.linalg.lstsq(A, b, rcond=None)[0]
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default="V1_01_easy")
    ap.add_argument("--stage", default="02_stereo_vo", help="output folder to check, e.g. 03_local_ba")
    ap.add_argument("--vo", default=None, help="override: path to vo_tum.txt")
    ap.add_argument("--gt", default=None, help="override: path to gt_tum.txt")
    args = ap.parse_args()

    folder = ROOT / "outputs" / args.stage / args.seq
    vo_path = ROOT / args.vo if args.vo else folder / "vo_tum.txt"
    gt_path = ROOT / args.gt if args.gt else folder / "gt_tum.txt"
    print(f"checking: {vo_path}")
    t_vo, p_vo, rot_vo = load_tum(vo_path)
    t_gt, p_gt, rot_gt = load_tum(gt_path)
    R_vo = rot_vo.as_matrix()
    slerp = Slerp(t_gt, rot_gt)

    # keep VO poses that stay inside the GT time range for every tested shift
    max_dt = 0.3
    m = (t_vo + max_dt < t_gt[-1]) & (t_vo - max_dt > t_gt[0])
    t_vo, p_vo, R_vo = t_vo[m], p_vo[m], R_vo[m]
    print(f"VO poses used: {len(t_vo)}")

    # --- 1. time offset scan ---
    dts = np.round(np.arange(-max_dt, max_dt + 1e-9, 0.005), 3)
    ates, rpes = [], []
    for dt in dts:
        pg, Rg = gt_at(t_gt, p_gt, slerp, t_vo + dt)
        ates.append(ate(p_vo, pg))
        rpes.append(rpe(p_vo, R_vo, pg, Rg)[0])
    ates, rpes = np.array(ates), np.array(rpes)
    i0 = int(np.argmin(np.abs(dts)))
    ib = int(np.argmin(ates))

    print("\n=== 1. Time offset (GT sampled at t_vo + dt) ===")
    print(f"dt = 0.000 s   : ATE {ates[i0]:.4f} m, RPE {rpes[i0]:.4f} m per 1 m")
    print(f"best dt {dts[ib]:+.3f} s : ATE {ates[ib]:.4f} m, RPE {rpes[ib]:.4f} m per 1 m")

    # --- 2. lever arm, at dt = 0 and at best dt ---
    with open(ROOT / "data" / args.seq / "mav0" / "cam0" / "sensor.yaml") as f:
        T_BS = np.array(yaml.safe_load(f)["T_BS"]["data"]).reshape(4, 4)

    # joint search: fit the lever arm at every time shift
    ates_j = []
    for dt in dts:
        pg, _ = gt_at(t_gt, p_gt, slerp, t_vo + dt)
        d = fit_lever(p_vo, R_vo, pg, iters=5)
        ates_j.append(ate(p_vo + R_vo @ d, pg))
    ates_j = np.array(ates_j)
    ij = int(np.argmin(ates_j))

    print("\n=== 2. Lever arm fit (fixed offset in the body frame) ===")
    print(f"for reference, cam0 position in body frame: {np.round(T_BS[:3, 3], 4)} m")
    print("note: the drone mostly yaws about body x (gravity shows on accel x in EuRoC),")
    print("      so the x component of d is hard to see and less reliable")
    for name, dt in [("dt = 0", 0.0), (f"dt = {dts[ij]:+.3f}", dts[ij])]:
        pg, Rg = gt_at(t_gt, p_gt, slerp, t_vo + dt)
        d = fit_lever(p_vo, R_vo, pg)
        p_corr = p_vo + R_vo @ d
        a = ate(p_corr, pg)
        r, n = rpe(p_corr, R_vo, pg, Rg)
        print(f"{name:12s}: d = {np.round(d, 4)} m (|d| {np.linalg.norm(d)*100:.1f} cm)  "
              f"ATE {a:.4f} m, RPE {r:.4f} m per 1 m ({n} segments)")

    # --- 3. split the 1 m segment error into length and direction ---
    pg, Rg = gt_at(t_gt, p_gt, slerp, t_vo)
    G, V = segment_vectors(p_vo, R_vo, pg, Rg)
    lg, lv = np.linalg.norm(G, axis=1), np.linalg.norm(V, axis=1)
    ang = np.degrees(np.arccos(np.clip(np.sum(G * V, 1) / (lg * lv), -1, 1)))
    print("\n=== 3. 1 m segments: length vs direction ===")
    print(f"segments              : {len(G)}, mean straight-line length {lg.mean():.2f} m")
    print(f"length error          : RMS {np.sqrt(np.mean((lv - lg) ** 2)) * 100:.1f} cm")
    print(f"direction error       : mean {ang.mean():.2f} deg, median {np.median(ang):.2f} deg")
    print(f"RPE (from these)      : {np.sqrt(np.mean(np.sum((V - G) ** 2, 1))) * 100:.1f} cm")

    # fixed rotation C between the VO body frame and the GT body frame: V ~ C^T G
    H = G.T @ V
    U, _, Vt = np.linalg.svd(H)
    dsign = np.sign(np.linalg.det(Vt.T @ U.T))
    C_T = Vt.T @ np.diag([1, 1, dsign]) @ U.T          # V ~ C_T @ G
    rv = Rotation.from_matrix(C_T.T).as_rotvec()
    res = V - G @ C_T.T
    print(f"fixed body rotation C : {np.degrees(np.linalg.norm(rv)):.2f} deg about body axis "
          f"{np.round(rv / (np.linalg.norm(rv) + 1e-12), 3)}")
    print(f"RPE after removing C  : {np.sqrt(np.mean(np.sum(res ** 2, 1))) * 100:.1f} cm")

    # does the body orientation error grow, or stay fixed?
    E = np.einsum("nji,njk->nik", Rg, R_vo)  # R_gt^T R_vo, in the body frame
    e_ang = np.degrees(np.linalg.norm(Rotation.from_matrix(E).as_rotvec(), axis=1))
    q = len(e_ang) // 4
    print(f"orientation error vs GT (deg), by quarter of the flight: "
          f"{e_ang[:q].mean():.2f}, {e_ang[q:2*q].mean():.2f}, {e_ang[2*q:3*q].mean():.2f}, {e_ang[3*q:].mean():.2f}")

    # --- 4. do the rotation axes agree? (hand-eye check) ---
    # If the camera-to-body rotation used by the VO is off by a fixed D, every VO
    # rotation is the true rotation seen through D: its angle is right (so evo's
    # rotation RPE looks fine) but its axis is turned by D.
    k = 10  # pairs half a second apart
    rv_g = Rotation.from_matrix(np.einsum("nji,njk->nik", Rg[:-k], Rg[k:])).as_rotvec()
    rv_v = Rotation.from_matrix(np.einsum("nji,njk->nik", R_vo[:-k], R_vo[k:])).as_rotvec()
    big = np.linalg.norm(rv_g, axis=1) > np.radians(3)
    H = rv_g[big].T @ rv_v[big]
    U, _, Vt = np.linalg.svd(H)
    dsign = np.sign(np.linalg.det(Vt.T @ U.T))
    D_T = Vt.T @ np.diag([1, 1, dsign]) @ U.T          # rv_vo ~ D_T @ rv_gt
    rd = Rotation.from_matrix(D_T.T).as_rotvec()
    ax_ang = np.degrees(np.arccos(np.clip(np.sum(rv_g[big] * rv_v[big], 1) /
                        (np.linalg.norm(rv_g[big], axis=1) * np.linalg.norm(rv_v[big], axis=1)), -1, 1)))
    print("\n=== 4. Rotation axes, VO vs GT (0.5 s pairs turning more than 3 deg) ===")
    print(f"pairs used            : {big.sum()}")
    print(f"axis direction error  : median {np.median(ax_ang):.2f} deg")
    print(f"fixed rotation D      : {np.degrees(np.linalg.norm(rd)):.2f} deg about body axis "
          f"{np.round(rd / (np.linalg.norm(rd) + 1e-12), 3)}")
    print(f"compare with C above  : if D is close to C, the camera-to-body rotation is off")

    # --- 5. does GT orientation agree with the accelerometer over the whole flight? ---
    imu_path = ROOT / "data" / args.seq / "mav0" / "imu0" / "data.csv"
    gtc_path = ROOT / "data" / args.seq / "mav0" / "state_groundtruth_estimate0" / "data.csv"
    if imu_path.exists() and gtc_path.exists():
        imu = np.loadtxt(imu_path, delimiter=",", comments="#")
        gtc = np.loadtxt(gtc_path, delimiter=",", comments="#")
        t_imu, acc = imu[:, 0] / 1e9, imu[:, 4:7]
        t_g = gtc[:, 0] / 1e9
        q = gtc[:, 4:8]                       # w, x, y, z
        Rw = Rotation.from_quat(q[:, [1, 2, 3, 0]]).as_matrix()
        a_w = np.gradient(gtc[:, 8:11], t_g, axis=0)
        # light smoothing of the differentiated acceleration (about 50 ms)
        ker = np.ones(11) / 11
        a_w = np.stack([np.convolve(a_w[:, i], ker, mode="same") for i in range(3)], axis=1)
        f_pred = np.einsum("nji,nj->ni", Rw, a_w + np.array([0, 0, 9.81]))
        j = np.clip(np.searchsorted(t_g, t_imu), 0, len(t_g) - 1)
        ok = np.abs(t_g[j] - t_imu) < 0.003
        f_meas = acc[ok] - gtc[j[ok], 14:17]  # minus GT accel bias
        fp = f_pred[j[ok]]
        # 1 s moving average on both: removes motor vibration, keeps gravity and slow motion
        ker = np.ones(200) / 200
        lp = lambda x: np.stack([np.convolve(x[:, i], ker, mode="valid") for i in range(3)], axis=1)
        fm_lp, fp_lp = lp(f_meas), lp(fp)
        ang = np.degrees(np.arccos(np.clip(np.sum(fp_lp * fm_lp, 1) /
                         (np.linalg.norm(fp_lp, axis=1) * np.linalg.norm(fm_lp, axis=1)), -1, 1)))
        print("\n=== 5. GT tilt vs accelerometer (whole flight, 1 s smoothing) ===")
        print(f"angle between GT-predicted and measured specific force: "
              f"median {np.median(ang):.2f} deg, 90th percentile {np.percentile(ang, 90):.2f} deg")
        print("small (under ~1 deg) means the GT orientation tilt agrees with the IMU")

    # --- plot ---
    out = vo_path.parent
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(dts, ates * 100, label="time shift only")
    ax[0].plot(dts, ates_j * 100, label="time shift + lever arm")
    ax[0].legend()
    ax[0].axvline(0, color="k", lw=0.5)
    ax[0].set_xlabel("time shift dt (s)")
    ax[0].set_ylabel("ATE (cm)")
    ax[0].set_title("ATE vs time shift")
    ax[1].plot(dts, rpes * 100)
    ax[1].axvline(0, color="k", lw=0.5)
    ax[1].set_xlabel("time shift dt (s)")
    ax[1].set_ylabel("RPE per 1 m (cm)")
    ax[1].set_title("RPE vs time shift")
    fig.tight_layout()
    fig.savefig(out / "diagnose.png", dpi=120)
    plt.close(fig)
    print(f"\nSaved {out / 'diagnose.png'}")


if __name__ == "__main__":
    main()

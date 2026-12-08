"""
04_eskf.py
Stage 3: visual-inertial odometry. Fuses the IMU (200 Hz) with the stage 2 stereo VO
(20 Hz) in a loosely coupled error-state Kalman filter (ESKF).

State: position p, velocity v (world), orientation R (body to world),
       accelerometer bias b_a, gyro bias b_g. Error state is 15-dim:
       dp, dv, dtheta (small rotation in the body frame), db_a, db_g.

Prediction (every IMU sample):
    a_world = R (a_meas - b_a) + g
    p += v dt + 0.5 a_world dt^2,  v += a_world dt,  R = R Exp((w_meas - b_g) dt)
    covariance grows with the IMU noise densities from imu0/sensor.yaml

Correction (every camera frame), using only the VO's RELATIVE motion between two
frames, not its absolute orientation:
    z_p = R_vo(k-1)^T (p_vo(k) - p_vo(k-1))   relative translation, in the old body frame
    z_R = R_vo(k-1)^T R_vo(k)                 relative rotation
The pose at frame k-1 is kept in the filter as a "clone" (stochastic cloning), so both
ends of the relative motion are part of the state.
Why relative: the VO's absolute orientation drifts. If the filter copied it, it would
copy the tilt drift too. With relative motion only, gravity (seen by the accelerometer)
holds roll and pitch, and the biases become observable.
A chi-square test rejects VO measurements that disagree badly with the IMU (for example
when the VO lost tracking and guessed).

Start: pose from ground truth at the first VO frame (the VO starts there too), velocity
from ground truth, gyro bias from averaging the gyro while the drone sits still before
take-off, accelerometer bias 0.

Outputs (outputs/04_eskf/<seq>/, or 04_eskf_imuonly with --imu-only):
- vio_tum.txt, gt_tum.txt : body poses in TUM format (for evo / 02b_diagnose.py)
- eskf.png               : trajectory, tilt and heading error, bias estimates
- stats.npz

Run from the project root:
    python scripts\\04_eskf.py                       (V1_01_easy, stage 2 VO)
    python scripts\\04_eskf.py --seq V1_02_medium
    python scripts\\04_eskf.py --imu-only            (IMU dead reckoning, to see why VO is needed)
"""

import argparse
from pathlib import Path

import numpy as np
import yaml
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parent.parent
G = np.array([0.0, 0.0, -9.81])
CHI2_6DOF_999 = 22.46  # 99.9% point of chi-square with 6 degrees of freedom


# ---------- small math ----------

def skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def exp_so3(w):
    th = np.linalg.norm(w)
    if th < 1e-10:
        return np.eye(3) + skew(w)
    k = skew(w / th)
    return np.eye(3) + np.sin(th) * k + (1 - np.cos(th)) * (k @ k)


def log_so3(R):
    return Rotation.from_matrix(R).as_rotvec()


def make_T(R, t):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


# ---------- loading ----------

def parse_ns(s):
    sec, _, frac = s.partition(".")
    return int(sec) * 1_000_000_000 + int((frac + "000000000")[:9])


def load_tum(path):
    ts, p, q = [], [], []
    with open(path) as f:
        for line in f:
            v = line.split()
            if len(v) != 8:
                continue
            ts.append(parse_ns(v[0]))
            p.append([float(x) for x in v[1:4]])
            q.append([float(x) for x in v[4:8]])
    return np.array(ts, dtype=np.int64), np.array(p), Rotation.from_quat(np.array(q)).as_matrix()


def load_csv(path):
    ts = np.loadtxt(path, delimiter=",", comments="#", usecols=0, dtype=np.int64)
    with open(path) as f:
        line = f.readline()
        while line.startswith("#"):
            line = f.readline()
        ncol = len(line.split(","))
    vals = np.loadtxt(path, delimiter=",", comments="#", usecols=range(1, ncol))
    return ts, vals


def ts_str(ns):
    return f"{ns // 1_000_000_000}.{ns % 1_000_000_000:09d}"


def write_tum(path, ts, Ps, Rs):
    with open(path, "w") as f:
        for ns, p, R in zip(ts, Ps, Rs):
            q = Rotation.from_matrix(R).as_quat()
            f.write(f"{ts_str(int(ns))} {p[0]:.6f} {p[1]:.6f} {p[2]:.6f} "
                    f"{q[0]:.8f} {q[1]:.8f} {q[2]:.8f} {q[3]:.8f}\n")


def align_se3(est, gt):
    mu_e, mu_g = est.mean(0), gt.mean(0)
    H = (est - mu_e).T @ (gt - mu_g)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    return R, mu_g - R @ mu_e


# ---------- filter ----------

class ESKF:
    """15-dim error state + 6-dim clone (position and orientation of the previous VO frame)."""

    def __init__(self, p, v, R, ba, bg, P0, noise):
        self.p, self.v, self.R = p.copy(), v.copy(), R.copy()
        self.ba, self.bg = ba.copy(), bg.copy()
        self.P = np.zeros((21, 21))
        self.P[:15, :15] = P0
        self.sa, self.sg, self.sba, self.sbg = noise
        self.clone()

    def clone(self):
        """Copy the current pose into the clone slot (and its covariance)."""
        self.pc, self.Rc = self.p.copy(), self.R.copy()
        J = np.zeros((6, 15))
        J[0:3, 0:3] = np.eye(3)
        J[3:6, 6:9] = np.eye(3)
        P15 = self.P[:15, :15]
        self.P[15:, :15] = J @ P15
        self.P[:15, 15:] = P15 @ J.T
        self.P[15:, 15:] = J @ P15 @ J.T

    def propagate(self, gyro, acc, dt):
        w = gyro - self.bg
        a = acc - self.ba
        R = self.R
        aw = R @ a + G
        self.p = self.p + self.v * dt + 0.5 * aw * dt * dt
        self.v = self.v + aw * dt
        self.R = R @ exp_so3(w * dt)

        F = np.eye(21)
        F[0:3, 3:6] = np.eye(3) * dt
        F[3:6, 6:9] = -R @ skew(a) * dt
        F[3:6, 9:12] = -R * dt
        F[6:9, 6:9] = exp_so3(-w * dt)
        F[6:9, 12:15] = -np.eye(3) * dt
        Q = np.zeros(21)
        Q[3:6] = self.sa ** 2 * dt
        Q[6:9] = self.sg ** 2 * dt
        Q[9:12] = self.sba ** 2 * dt
        Q[12:15] = self.sbg ** 2 * dt
        self.P = F @ self.P @ F.T + np.diag(Q)

    def update_relative(self, z_p, z_R, std_p, std_r):
        """VO relative motion between the clone and now. Returns (accepted, chi2 value)."""
        Rc_T = self.Rc.T
        a = Rc_T @ (self.p - self.pc)
        M = Rc_T @ self.R
        r = np.r_[z_p - a, log_so3(M.T @ z_R)]

        H = np.zeros((6, 21))
        H[0:3, 0:3] = Rc_T
        H[0:3, 15:18] = -Rc_T
        H[0:3, 18:21] = skew(a)
        H[3:6, 6:9] = np.eye(3)
        H[3:6, 18:21] = -M.T
        Rn = np.diag([std_p ** 2] * 3 + [std_r ** 2] * 3)

        S = H @ self.P @ H.T + Rn
        chi2 = float(r @ np.linalg.solve(S, r))
        if chi2 > CHI2_6DOF_999:
            return False, chi2
        K = self.P @ H.T @ np.linalg.inv(S)
        dx = K @ r
        IKH = np.eye(21) - K @ H
        self.P = IKH @ self.P @ IKH.T + K @ Rn @ K.T
        self.P = 0.5 * (self.P + self.P.T)

        self.p = self.p + dx[0:3]
        self.v = self.v + dx[3:6]
        self.R = self.R @ exp_so3(dx[6:9])
        self.ba = self.ba + dx[9:12]
        self.bg = self.bg + dx[12:15]
        return True, chi2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default="V1_01_easy")
    ap.add_argument("--vo-stage", default="03_local_ba", help="which VO output to fuse (03_local_ba or 02_stereo_vo)")
    ap.add_argument("--imu-only", action="store_true", help="no VO updates (dead reckoning)")
    ap.add_argument("--vo-pos-std", type=float, default=0.005, help="VO relative translation noise per frame (m)")
    ap.add_argument("--vo-rot-std", type=float, default=0.1,
                    help="VO relative rotation noise per frame (deg); 0.1 chosen on V1_01 + V1_02")
    ap.add_argument("--noise-scale", type=float, default=5.0, help="multiply IMU noise densities (motor vibration)")
    ap.add_argument("--init-bias", choices=["still", "zero", "gt"], default="still",
                    help="gyro bias start value: average while still, zero, or from ground truth")
    args = ap.parse_args()

    mav = ROOT / "data" / args.seq / "mav0"
    folder = "04_eskf_imuonly" if args.imu_only else "04_eskf"
    if args.vo_stage != "03_local_ba":
        folder += "_from_" + args.vo_stage  # keep runs on other VO inputs separate
    out = ROOT / "outputs" / folder / args.seq
    out.mkdir(parents=True, exist_ok=True)

    # --- IMU and its noise ---
    ts_imu, imu = load_csv(mav / "imu0" / "data.csv")
    gyro, acc = imu[:, 0:3], imu[:, 3:6]
    nd = {"gyroscope_noise_density": 1.6968e-04, "gyroscope_random_walk": 1.9393e-05,
          "accelerometer_noise_density": 2.0e-3, "accelerometer_random_walk": 3.0e-3}
    imu_yaml = mav / "imu0" / "sensor.yaml"
    if imu_yaml.exists():
        with open(imu_yaml) as f:
            y = yaml.safe_load(f)
        nd = {k: float(y.get(k, v)) for k, v in nd.items()}
    s = args.noise_scale
    noise = (nd["accelerometer_noise_density"] * s, nd["gyroscope_noise_density"] * s,
             nd["accelerometer_random_walk"] * s, nd["gyroscope_random_walk"] * s)

    # --- VO and ground truth ---
    vo_path = ROOT / "outputs" / args.vo_stage / args.seq / "vo_tum.txt"
    ts_vo, p_vo, R_vo = load_tum(vo_path)
    ts_gt, gt = load_csv(mav / "state_groundtruth_estimate0" / "data.csv")
    p_gt, q_gt, v_gt = gt[:, 0:3], gt[:, 3:7], gt[:, 7:10]
    bg_gt, ba_gt = gt[:, 10:13], gt[:, 13:16]
    R_gt = Rotation.from_quat(q_gt[:, [1, 2, 3, 0]]).as_matrix()

    def nearest_gt(t):
        j = np.clip(np.searchsorted(ts_gt, t), 1, len(ts_gt) - 1)
        return np.where(np.abs(ts_gt[j - 1] - t) < np.abs(ts_gt[j] - t), j - 1, j)

    # keep VO frames inside the IMU time range
    m = (ts_vo > ts_imu[0]) & (ts_vo < ts_imu[-1])
    ts_vo, p_vo, R_vo = ts_vo[m], p_vo[m], R_vo[m]
    j0 = int(nearest_gt(ts_vo[0]))

    # --- initial gyro bias ---
    still = (ts_imu < ts_vo[0])
    first_half_s = (ts_gt >= ts_gt[0]) & (ts_gt < ts_gt[0] + 500_000_000)
    gt_still = np.linalg.norm(v_gt[first_half_s], axis=1).max() < 0.1
    if args.init_bias == "gt":
        bg0 = bg_gt[j0].copy()
    elif args.init_bias == "still" and still.sum() > 50 and gt_still:
        bg0 = gyro[still].mean(axis=0)
    else:
        bg0 = np.zeros(3)
        if args.init_bias == "still":
            print("note: drone not still before the first frame, gyro bias starts at 0")
    ba0 = np.zeros(3)

    P0 = np.diag([1e-6] * 3 + [0.01 ** 2] * 3 + [np.radians(0.5) ** 2] * 3 +
                 [0.3 ** 2] * 3 + [0.005 ** 2] * 3)
    f = ESKF(p_vo[0], v_gt[j0], R_vo[0], ba0, bg0, P0, noise)

    print(f"sequence      : {args.seq}")
    print(f"VO input      : {vo_path.relative_to(ROOT)} ({len(ts_vo)} frames)")
    print(f"mode          : {'IMU only' if args.imu_only else 'IMU + VO relative motion'}")
    print(f"gyro bias 0   : {np.round(bg0, 4)} rad/s ({args.init_bias})   GT: {np.round(bg_gt[j0], 4)}")

    # --- run ---
    i = int(np.searchsorted(ts_imu, ts_vo[0], side="right")) - 1
    t = ts_vo[0]
    est_p, est_R, est_v = [f.p.copy()], [f.R.copy()], [f.v.copy()]
    est_ba, est_bg = [f.ba.copy()], [f.bg.copy()]
    n_acc, n_rej, chi2s = 0, 0, []
    rej_t = []
    std_r = np.radians(args.vo_rot_std)

    for k in range(1, len(ts_vo)):
        tk = ts_vo[k]
        while t < tk:
            t_next = min(ts_imu[i + 1], tk)
            f.propagate(gyro[i], acc[i], (t_next - t) / 1e9)
            t = t_next
            if t == ts_imu[i + 1]:
                i += 1
        if not args.imu_only:
            z_p = R_vo[k - 1].T @ (p_vo[k] - p_vo[k - 1])
            z_R = R_vo[k - 1].T @ R_vo[k]
            ok, c2 = f.update_relative(z_p, z_R, args.vo_pos_std, std_r)
            chi2s.append(c2)
            if ok:
                n_acc += 1
            else:
                n_rej += 1
                rej_t.append(tk)
        f.clone()
        est_p.append(f.p.copy())
        est_R.append(f.R.copy())
        est_v.append(f.v.copy())
        est_ba.append(f.ba.copy())
        est_bg.append(f.bg.copy())

    est_p, est_R = np.array(est_p), np.array(est_R)
    est_ba, est_bg = np.array(est_ba), np.array(est_bg)

    write_tum(out / "vio_tum.txt", ts_vo, est_p, est_R)
    write_tum(out / "gt_tum.txt", ts_gt, p_gt, R_gt)

    # --- evaluation ---
    j = nearest_gt(ts_vo)
    ok_t = np.abs(ts_gt[j] - ts_vo) < 5_000_000
    tt = (ts_vo - ts_vo[0]) / 1e9
    gp, gR = p_gt[j], R_gt[j]

    def ate(pe):
        Ra, ta = align_se3(pe[ok_t], gp[ok_t])
        e_al = np.linalg.norm(pe[ok_t] @ Ra.T + ta - gp[ok_t], axis=1)
        e_raw = np.linalg.norm(pe[ok_t] - gp[ok_t], axis=1)
        return np.sqrt(np.mean(e_al ** 2)), np.sqrt(np.mean(e_raw ** 2)), e_al

    def tilt_yaw(Re):
        up = np.array([0, 0, 1.0])
        a = np.einsum("nji,j->ni", Re, up)  # world up seen in the body frame
        b = np.einsum("nji,j->ni", gR, up)
        tilt = np.degrees(np.arccos(np.clip(np.sum(a * b, 1), -1, 1)))
        E = np.einsum("nij,nkj->nik", Re, gR)  # R_est R_gt^T (world frame error)
        yaw = np.degrees(np.arctan2(E[:, 1, 0], E[:, 0, 0]))
        return tilt, yaw

    ate_f, ate_f_raw, e_f = ate(est_p)
    ate_v, ate_v_raw, e_v = ate(p_vo)
    tilt_f, yaw_f = tilt_yaw(est_R)
    tilt_v, yaw_v = tilt_yaw(R_vo)
    q4 = np.array_split(np.arange(len(tt)), 4)
    quart = lambda x: ", ".join(f"{np.mean(np.abs(x[ix])):.2f}" for ix in q4)
    path_len = np.linalg.norm(np.diff(gp[ok_t], axis=0), axis=1).sum()
    name = "IMU only" if args.imu_only else "ESKF (VIO)"

    print("\n=== Results ===")
    print(f"ground truth path       : {path_len:.1f} m over {tt[-1]:.1f} s")
    if not args.imu_only:
        print(f"VO updates              : {n_acc} accepted, {n_rej} rejected by the chi-square test")
    print(f"ATE aligned / no align  : {name}: {ate_f:.3f} / {ate_f_raw:.3f} m    "
          f"VO alone: {ate_v:.3f} / {ate_v_raw:.3f} m")
    print(f"tilt error by quarter   : {name}: {quart(tilt_f)} deg    VO alone: {quart(tilt_v)} deg")
    print(f"heading error by quarter: {name}: {quart(yaw_f)} deg    VO alone: {quart(yaw_v)} deg")
    print(f"final gyro bias         : {np.round(est_bg[-1], 4)} rad/s   GT: {np.round(bg_gt[j[-1]], 4)}")
    print(f"final accel bias        : {np.round(est_ba[-1], 3)} m/s^2  GT: {np.round(ba_gt[j[-1]], 3)}")

    np.savez(out / "stats.npz", ts=ts_vo, p=est_p, ba=est_ba, bg=est_bg,
             tilt=tilt_f, yaw=yaw_f, chi2=np.array(chi2s), rejected=np.array(rej_t, dtype=np.int64))

    # --- plots ---
    fig, ax = plt.subplots(2, 3, figsize=(17, 9))
    a = ax[0, 0]
    a.plot(gp[:, 0], gp[:, 1], "k", lw=1, label="ground truth")
    a.plot(p_vo[:, 0], p_vo[:, 1], "C7", lw=0.8, label="VO alone")
    a.plot(est_p[:, 0], est_p[:, 1], "C0", lw=1, label=name)
    if rej_t:
        rk = np.searchsorted(ts_vo, rej_t)
        a.plot(est_p[rk, 0], est_p[rk, 1], "rx", ms=5, label="VO rejected")
    a.set_aspect("equal")
    a.set_title("top view (no alignment)")
    a.set_xlabel("x (m)")
    a.set_ylabel("y (m)")
    a.legend(fontsize=8)

    a = ax[0, 1]
    a.plot(tt[ok_t], e_v, "C7", lw=1, label=f"VO alone ({ate_v:.3f} m)")
    a.plot(tt[ok_t], e_f, "C0", lw=1, label=f"{name} ({ate_f:.3f} m)")
    a.set_title("position error, SE3 aligned")
    a.set_xlabel("time (s)")
    a.set_ylabel("m")
    a.legend(fontsize=8)

    a = ax[0, 2]
    a.plot(tt, tilt_v, "C7", lw=1, label="VO alone")
    a.plot(tt, tilt_f, "C0", lw=1, label=name)
    a.set_title("tilt error (roll + pitch)")
    a.set_xlabel("time (s)")
    a.set_ylabel("deg")
    a.legend(fontsize=8)

    a = ax[1, 0]
    a.plot(tt, yaw_v, "C7", lw=1, label="VO alone")
    a.plot(tt, yaw_f, "C0", lw=1, label=name)
    a.set_title("heading error (yaw)")
    a.set_xlabel("time (s)")
    a.set_ylabel("deg")
    a.legend(fontsize=8)

    a = ax[1, 1]
    for c in range(3):
        a.plot(tt, est_bg[:, c], f"C{c}", lw=1, label=f"est {'xyz'[c]}")
        a.plot(tt, bg_gt[j][:, c], f"C{c}--", lw=0.8)
    a.set_title("gyro bias (dashed = GT)")
    a.set_xlabel("time (s)")
    a.set_ylabel("rad/s")
    a.legend(fontsize=8)

    a = ax[1, 2]
    for c in range(3):
        a.plot(tt, est_ba[:, c], f"C{c}", lw=1, label=f"est {'xyz'[c]}")
        a.plot(tt, ba_gt[j][:, c], f"C{c}--", lw=0.8)
    a.set_title("accelerometer bias (dashed = GT)")
    a.set_xlabel("time (s)")
    a.set_ylabel("m/s^2")
    a.legend(fontsize=8)

    fig.suptitle(f"{args.seq}: {name} vs VO alone ({args.vo_stage})")
    fig.tight_layout()
    fig.savefig(out / "eskf.png", dpi=110)
    plt.close(fig)
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()

"""
01_check_data.py
Sanity check for the EuRoC MAV sequence (default V1_01_easy).

What it does:
- reads cam0 / cam1 calibration (sensor.yaml) and builds the stereo rectification
- checks that left and right image timestamps match
- measures the vertical offset between matched features before and after
  rectification (should drop to under 1 px after)
- checks the IMU rate and that the accelerometer reads about 9.81 m/s^2 at rest
- plots the ground truth path, height and speed

Run from the project root:
    python scripts\01_check_data.py
    python scripts\01_check_data.py --seq V1_01_easy --frame 1000
"""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
import yaml
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent


# ---------- loading ----------

def load_cam(cam_dir):
    with open(cam_dir / "sensor.yaml") as f:
        y = yaml.safe_load(f)
    fu, fv, cu, cv_ = y["intrinsics"]
    K = np.array([[fu, 0, cu], [0, fv, cv_], [0, 0, 1]], dtype=float)
    D = np.array(y["distortion_coefficients"], dtype=float)  # k1, k2, p1, p2
    T_BS = np.array(y["T_BS"]["data"], dtype=float).reshape(4, 4)  # camera -> body (IMU)
    w, h = y["resolution"]
    return {"K": K, "D": D, "T_BS": T_BS, "size": (w, h), "rate": y["rate_hz"]}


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
    # timestamps are int64 nanoseconds; loading them as float would lose precision
    ts = np.loadtxt(path, delimiter=",", comments="#", usecols=0, dtype=np.int64)
    with open(path) as f:
        ncol = len(f.readline().split(","))
    vals = np.loadtxt(path, delimiter=",", comments="#", usecols=range(1, ncol))
    return ts, vals


# ---------- checks ----------

def vertical_error(left, right):
    """Median |y_left - y_right| of ORB matches. Near 0 means rows are aligned."""
    orb = cv2.ORB_create(2000)
    k1, d1 = orb.detectAndCompute(left, None)
    k2, d2 = orb.detectAndCompute(right, None)
    if d1 is None or d2 is None:
        return np.nan, 0
    matches = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(d1, d2)
    if not matches:
        return np.nan, 0
    p1 = np.float32([k1[m.queryIdx].pt for m in matches])
    p2 = np.float32([k2[m.trainIdx].pt for m in matches])
    dx = p1[:, 0] - p2[:, 0]
    dy = np.abs(p1[:, 1] - p2[:, 1])
    # loose filter to drop obviously wrong matches
    good = (dx > 0) & (dx < 150) & (dy < 30)
    if good.sum() == 0:
        return np.nan, 0
    return float(np.median(dy[good])), int(good.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default="V1_01_easy")
    ap.add_argument("--frame", type=int, default=1000, help="frame index for the rectification image")
    args = ap.parse_args()

    mav = ROOT / "data" / args.seq / "mav0"
    out = ROOT / "outputs" / "01_check_data"
    out.mkdir(parents=True, exist_ok=True)

    # --- calibration and stereo rectification ---
    c0 = load_cam(mav / "cam0")
    c1 = load_cam(mav / "cam1")

    # transform that takes a point from cam0 frame to cam1 frame
    T_c1_c0 = np.linalg.inv(c1["T_BS"]) @ c0["T_BS"]
    R = np.ascontiguousarray(T_c1_c0[:3, :3])
    t = np.ascontiguousarray(T_c1_c0[:3, 3]).reshape(3, 1)  # OpenCV 5 needs a 3x1 column

    R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(
        c0["K"], c0["D"], c1["K"], c1["D"], c0["size"], R, t,
        flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)
    map0 = cv2.initUndistortRectifyMap(c0["K"], c0["D"], R1, P1, c0["size"], cv2.CV_32FC1)
    map1 = cv2.initUndistortRectifyMap(c1["K"], c1["D"], R2, P2, c1["size"], cv2.CV_32FC1)
    baseline = -P2[0, 3] / P2[0, 0]
    rot_deg = np.degrees(np.linalg.norm(cv2.Rodrigues(R)[0]))

    print("=== Calibration ===")
    print(f"resolution           : {c0['size'][0]} x {c0['size'][1]} @ {c0['rate']} Hz")
    print(f"cam0 fx, fy          : {c0['K'][0,0]:.1f}, {c0['K'][1,1]:.1f}")
    print(f"cam1 fx, fy          : {c1['K'][0,0]:.1f}, {c1['K'][1,1]:.1f}")
    print(f"cam0->cam1 t (m)     : {np.round(t.ravel(), 4)}")
    print(f"cam0->cam1 rotation  : {rot_deg:.2f} deg")
    print(f"stereo baseline      : {baseline:.4f} m")
    print(f"rectified focal (px) : {P1[0,0]:.1f}")

    # --- stereo timestamps ---
    ts0, names0 = load_cam_index(mav / "cam0")
    ts1, names1 = load_cam_index(mav / "cam1")
    print("\n=== Stereo images ===")
    print(f"cam0 frames: {len(ts0)}, cam1 frames: {len(ts1)}")
    synced = len(ts0) == len(ts1) and np.array_equal(ts0, ts1)
    print(f"timestamps identical : {synced}")
    if not synced:
        n = min(len(ts0), len(ts1))
        print(f"max timestamp diff over first {n}: {np.abs(ts0[:n]-ts1[:n]).max()/1e6:.3f} ms")
    dt_cam = np.diff(ts0) / 1e9
    print(f"camera rate          : {1/np.median(dt_cam):.1f} Hz, max gap {dt_cam.max()*1000:.1f} ms")

    # --- rectification check on several frames ---
    idxs = np.linspace(0, len(ts0) - 1, 10).astype(int)
    raw_err, rect_err = [], []
    for i in idxs:
        L = cv2.imread(str(mav / "cam0" / "data" / names0[i]), cv2.IMREAD_GRAYSCALE)
        Rimg = cv2.imread(str(mav / "cam1" / "data" / names1[i]), cv2.IMREAD_GRAYSCALE)
        Lr = cv2.remap(L, *map0, cv2.INTER_LINEAR)
        Rr = cv2.remap(Rimg, *map1, cv2.INTER_LINEAR)
        e_raw, _ = vertical_error(L, Rimg)
        e_rect, _ = vertical_error(Lr, Rr)
        raw_err.append(e_raw)
        rect_err.append(e_rect)
    print(f"vertical offset raw  : median {np.nanmedian(raw_err):.2f} px over {len(idxs)} frames")
    print(f"vertical offset rect : median {np.nanmedian(rect_err):.2f} px  (want < 1 px)")

    # --- picture: raw pair on top, rectified pair below, with row lines ---
    f = min(args.frame, len(ts0) - 1)
    L = cv2.imread(str(mav / "cam0" / "data" / names0[f]), cv2.IMREAD_GRAYSCALE)
    Rimg = cv2.imread(str(mav / "cam1" / "data" / names1[f]), cv2.IMREAD_GRAYSCALE)
    Lr = cv2.remap(L, *map0, cv2.INTER_LINEAR)
    Rr = cv2.remap(Rimg, *map1, cv2.INTER_LINEAR)
    top = cv2.cvtColor(np.hstack([L, Rimg]), cv2.COLOR_GRAY2BGR)
    bot = cv2.cvtColor(np.hstack([Lr, Rr]), cv2.COLOR_GRAY2BGR)
    for img in (top, bot):
        for y in range(20, img.shape[0], 40):
            cv2.line(img, (0, y), (img.shape[1], y), (0, 255, 0), 1)
    cv2.putText(top, "raw", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    cv2.putText(bot, "rectified", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    cv2.imwrite(str(out / "stereo_rectified.png"), np.vstack([top, bot]))

    # --- IMU ---
    ts_imu, imu = load_csv(mav / "imu0" / "data.csv")
    gyro, acc = imu[:, 0:3], imu[:, 3:6]
    dt_imu = np.diff(ts_imu) / 1e9
    t_imu = (ts_imu - ts0[0]) / 1e9
    first_sec = t_imu < t_imu[0] + 1.0
    print("\n=== IMU ===")
    print(f"samples              : {len(ts_imu)}")
    print(f"rate                 : {1/np.median(dt_imu):.1f} Hz, max gap {dt_imu.max()*1000:.1f} ms")
    print(f"|accel| first 1 s    : {np.linalg.norm(acc[first_sec], axis=1).mean():.3f} m/s^2 (want ~9.81)")
    print(f"|gyro| first 1 s     : {np.linalg.norm(gyro[first_sec], axis=1).mean():.4f} rad/s (small if still)")

    fig, ax = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    for k, lab in enumerate("xyz"):
        ax[0].plot(t_imu, gyro[:, k], lw=0.5, label=lab)
        ax[1].plot(t_imu, acc[:, k], lw=0.5, label=lab)
    ax[0].set_ylabel("gyro (rad/s)")
    ax[1].set_ylabel("accel (m/s^2)")
    ax[1].set_xlabel("time since first image (s)")
    ax[0].legend(loc="upper right")
    ax[0].set_title(f"{args.seq} IMU (body frame)")
    fig.tight_layout()
    fig.savefig(out / "imu.png", dpi=120)
    plt.close(fig)

    # --- ground truth ---
    ts_gt, gt = load_csv(mav / "state_groundtruth_estimate0" / "data.csv")
    p = gt[:, 0:3]        # position in world frame (m)
    v = gt[:, 7:10]       # velocity in world frame (m/s)
    t_gt = (ts_gt - ts0[0]) / 1e9
    speed = np.linalg.norm(v, axis=1)
    path_len = np.linalg.norm(np.diff(p, axis=0), axis=1).sum()
    print("\n=== Ground truth ===")
    print(f"samples              : {len(ts_gt)} at {1/np.median(np.diff(ts_gt)/1e9):.0f} Hz")
    print(f"duration             : {t_gt[-1]-t_gt[0]:.1f} s")
    print(f"path length          : {path_len:.1f} m")
    print(f"mean / max speed     : {speed.mean():.2f} / {speed.max():.2f} m/s")
    print(f"x range              : {p[:,0].min():.2f} to {p[:,0].max():.2f} m")
    print(f"y range              : {p[:,1].min():.2f} to {p[:,1].max():.2f} m")
    print(f"z range              : {p[:,2].min():.2f} to {p[:,2].max():.2f} m")

    print("\n=== Time coverage (s, relative to first image) ===")
    print(f"images       : {0:.2f} to {(ts0[-1]-ts0[0])/1e9:.2f}")
    print(f"imu          : {t_imu[0]:.2f} to {t_imu[-1]:.2f}")
    print(f"ground truth : {t_gt[0]:.2f} to {t_gt[-1]:.2f}")

    fig = plt.figure(figsize=(13, 5))
    ax1 = fig.add_subplot(1, 3, 1)
    ax1.plot(p[:, 0], p[:, 1], lw=1)
    ax1.plot(p[0, 0], p[0, 1], "go", label="start")
    ax1.plot(p[-1, 0], p[-1, 1], "rs", label="end")
    ax1.set_aspect("equal")
    ax1.set_xlabel("x (m)")
    ax1.set_ylabel("y (m)")
    ax1.set_title("top view")
    ax1.legend()
    ax2 = fig.add_subplot(1, 3, 2)
    ax2.plot(t_gt, p[:, 2])
    ax2.set_xlabel("time (s)")
    ax2.set_ylabel("z (m)")
    ax2.set_title("height")
    ax3 = fig.add_subplot(1, 3, 3)
    ax3.plot(t_gt, speed)
    ax3.set_xlabel("time (s)")
    ax3.set_ylabel("speed (m/s)")
    ax3.set_title("speed")
    fig.suptitle(f"{args.seq} ground truth, {path_len:.1f} m path")
    fig.tight_layout()
    fig.savefig(out / "ground_truth.png", dpi=120)
    plt.close(fig)

    print(f"\nSaved: {out / 'stereo_rectified.png'}")
    print(f"       {out / 'imu.png'}")
    print(f"       {out / 'ground_truth.png'}")


if __name__ == "__main__":
    main()
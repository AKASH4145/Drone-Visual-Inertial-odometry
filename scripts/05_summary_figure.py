"""
05_summary_figure.py
Makes the summary figure for the README from the saved trajectories (no re-running).

Panels:
1. top view of the main sequence: ground truth and every stage
   (no alignment: every method starts at the true pose, so drift is shown as it is)
2. tilt error (roll + pitch) over time on the main sequence
3. ATE (SE3 aligned) for every sequence and stage, as grouped bars

It also prints the results table in markdown, ready to paste into the README.

Output: docs/results.png (docs/ is not in .gitignore, so the figure gets pushed)

Run from the project root, after stages 1 to 3 have been run:
    python scripts\\05_summary_figure.py
"""

import argparse
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parent.parent

METHODS = [  # label, output folder, file name, colour
    ("Stage 1: frame-to-frame VO", "02_stereo_vo", "vo_tum.txt", "C7"),
    ("Stage 2: local map + BA", "03_local_ba", "vo_tum.txt", "C1"),
    ("Stage 3: ESKF VIO (IMU + stage 2)", "04_eskf", "vio_tum.txt", "C0"),
    ("Stage 4: SLAM (loop closure)", "09_loop", "slam_tum.txt", "C3"),
]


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


def load_gt(seq):
    path = ROOT / "data" / seq / "mav0" / "state_groundtruth_estimate0" / "data.csv"
    ts = np.loadtxt(path, delimiter=",", comments="#", usecols=0, dtype=np.int64)
    d = np.loadtxt(path, delimiter=",", comments="#", usecols=range(1, 8))
    return ts, d[:, 0:3], Rotation.from_quat(d[:, [4, 5, 6, 3]]).as_matrix()


def align_se3(est, gt):
    mu_e, mu_g = est.mean(0), gt.mean(0)
    H = (est - mu_e).T @ (gt - mu_g)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    return R, mu_g - R @ mu_e


def match(ts_e, ts_gt):
    j = np.clip(np.searchsorted(ts_gt, ts_e), 1, len(ts_gt) - 1)
    j = np.where(np.abs(ts_gt[j - 1] - ts_e) < np.abs(ts_gt[j] - ts_e), j - 1, j)
    return j, np.abs(ts_gt[j] - ts_e) < 5_000_000


def evaluate(seq, folder, fname, gt):
    path = ROOT / "outputs" / folder / seq / fname
    if not path.exists():
        return None
    ts_gt, p_gt, R_gt = gt
    ts, p, R = load_tum(path)
    j, ok = match(ts, ts_gt)
    ts, p, R, j = ts[ok], p[ok], R[ok], j[ok]
    Ra, ta = align_se3(p, p_gt[j])
    ate = np.sqrt(np.mean(np.sum((p @ Ra.T + ta - p_gt[j]) ** 2, axis=1)))
    up = np.array([0, 0, 1.0])
    a = np.einsum("nji,j->ni", R, up)
    b = np.einsum("nji,j->ni", R_gt[j], up)
    tilt = np.degrees(np.arccos(np.clip(np.sum(a * b, 1), -1, 1)))
    return {"ts": ts, "p": p, "gt_p": p_gt[j], "ate": ate, "tilt": tilt}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqs", nargs="+", default=["V1_01_easy", "V1_02_medium", "V1_03_difficult"])
    ap.add_argument("--main-seq", default="V1_03_difficult", help="sequence for the top view and tilt panels")
    args = ap.parse_args()

    res = {}
    for seq in args.seqs:
        gt = load_gt(seq)
        res[seq] = {m[0]: evaluate(seq, m[1], m[2], gt) for m in METHODS}

    # --- markdown table ---
    print("| Method | " + " | ".join(args.seqs) + " |")
    print("|---|" + "---|" * len(args.seqs))
    for label, *_ in METHODS:
        cells = []
        for seq in args.seqs:
            r = res[seq][label]
            cells.append(f"{r['ate'] * 100:.1f} cm" if r else "n/a")
        print(f"| {label} | " + " | ".join(cells) + " |")

    # --- figure ---
    fig = plt.figure(figsize=(18, 5.6))
    main = res[args.main_seq]
    ref = next(r for r in main.values() if r is not None)

    ax = fig.add_subplot(1, 3, 1)
    ax.plot(ref["gt_p"][:, 0], ref["gt_p"][:, 1], "k", lw=1.5, label="ground truth")
    for label, _, _, col in METHODS:
        r = main[label]
        if r is not None:
            ax.plot(r["p"][:, 0], r["p"][:, 1], col, lw=1, label=label)
    ax.plot(ref["gt_p"][0, 0], ref["gt_p"][0, 1], "go", ms=6)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title(f"{args.main_seq}: top view (no alignment)")
    ax.legend(fontsize=8, loc="best")

    ax = fig.add_subplot(1, 3, 2)
    for label, _, _, col in METHODS:
        r = main[label]
        if r is not None:
            t = (r["ts"] - r["ts"][0]) / 1e9
            ax.plot(t, r["tilt"], col, lw=1, label=label)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("tilt error (deg)")
    ax.set_title(f"{args.main_seq}: roll + pitch error")
    ax.legend(fontsize=8)

    ax = fig.add_subplot(1, 3, 3)
    w = 0.8 / len(METHODS)
    x = np.arange(len(args.seqs))
    for k, (label, _, _, col) in enumerate(METHODS):
        vals = [res[s][label]["ate"] * 100 if res[s][label] else np.nan for s in args.seqs]
        bars = ax.bar(x + (k - (len(METHODS) - 1) / 2) * w, vals, w, color=col, label=label)
        for b, v in zip(bars, vals):
            if np.isfinite(v):
                ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.0f}" if v >= 10 else f"{v:.1f}",
                        ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(args.seqs)
    ax.set_ylabel("ATE RMSE, SE3 aligned (cm)")
    ax.set_title("position error per flight")
    ax.legend(fontsize=8)

    fig.tight_layout()
    out = ROOT / "docs"
    out.mkdir(exist_ok=True)
    fig.savefig(out / "results.png", dpi=120)
    plt.close(fig)
    print(f"\nSaved {out / 'results.png'}")


if __name__ == "__main__":
    main()

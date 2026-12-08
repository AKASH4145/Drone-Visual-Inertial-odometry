# Drone Visual-Inertial Odometry

Stereo visual-inertial odometry (VIO) for a drone, written from scratch in Python and tested on real flights from the EuRoC MAV dataset.

![3D map and flight path](docs/orbit.gif)

![Results](docs/results.png)

## Motive

My previous project, [gps-denied-nav](https://github.com/AKASH4145/gps-denied-nav), finds a drone's position by matching its camera view to a satellite map. It works well, but it only gives a fix when a match is found, and it lists "fuse with an IMU in a Kalman filter" as future work. This project is that missing piece: a way to keep track of the drone's full 3D pose between fixes, through fast turns and when the camera view is bad.

## Objective

Estimate the 6-DoF pose (position and orientation) of a drone from a stereo camera and an IMU, without GPS, and measure honestly how each part of the pipeline helps:

1. Stage 1: frame-to-frame stereo visual odometry (VO)
2. Stage 2: VO with a local map and sliding-window bundle adjustment
3. Stage 3: fusing the VO with the IMU in an error-state Kalman filter (ESKF)
4. Stage 5: a dense 3D map of the room built from the stereo images and the estimated poses

## Tech stack

Python, OpenCV (KLT tracking, stereo rectification, PnP + RANSAC, StereoSGBM), NumPy, SciPy (sparse least squares for bundle adjustment, rotations), Matplotlib. `evo` for cross-checking the metrics. Runs on a CPU laptop.

## How it works

**Stage 1, stereo VO** (`02_stereo_vo.py`). Each frame: rectify the stereo pair, find corners in the left image, match them into the right image along the same row and get depth from the disparity, track them into the next frame with KLT (forward-backward checked), then solve PnP + RANSAC for the camera motion and chain the motions together.

**Stage 2, local map + bundle adjustment** (`03_local_ba.py`). Features are tracked across many frames and each one becomes a 3D landmark in a local map. Every frame is located against the map, keyframes are added when the view changes, and the last 8 keyframes and their landmarks are refined together by bundle adjustment (left and right image reprojection error, Huber loss, sparse Jacobian).

**Stage 3, ESKF VIO** (`04_eskf.py`). A loosely coupled error-state Kalman filter with a 15-dim error state (position, velocity, orientation, accelerometer bias, gyro bias). The IMU predicts the state at 200 Hz. Each camera frame, the filter is corrected with the VO's relative motion since the previous frame, using stochastic cloning to keep the previous pose in the state. Only relative motion is used, not the VO's absolute orientation, so gravity keeps roll and pitch from drifting and the IMU biases are estimated online. A chi-square test rejects VO frames that disagree with the IMU, for example when tracking fails.

**Stage 5, dense 3D map** (`06_dense_map.py`). Every 10th frame, semi-global matching (StereoSGBM) gives a depth for almost every pixel. The points are moved into the world with that frame's pose and merged into a 2 cm voxel grid. A voxel is kept only if at least 3 different frames put a point in it: real surfaces are seen again and again, stereo mismatches are one-offs. The map is exported as a coloured point cloud (PLY) and rendered as a top view and an orbit video.

Each stage was first tested on synthetic data with known ground truth (rendered stereo images of a textured room, and a simulated IMU with EuRoC-like biases and noise) before running on the real flights.

## Results

EuRoC MAV, Vicon Room 1, all three flights. ATE RMSE (absolute trajectory error) after SE3 alignment. Every method starts at the true pose and uses no ground truth after that.

| Method | V1_01_easy (58.6 m) | V1_02_medium (75.9 m) | V1_03_difficult (78.9 m) |
|---|---|---|---|
| Stage 1: frame-to-frame VO | 8.0 cm | 46.7 cm | 55.6 cm |
| Stage 2: local map + BA | **6.1 cm** | 31.6 cm | 107.2 cm |
| Stage 3: ESKF VIO | 8.2 cm | **20.8 cm** | **15.1 cm** |

Settings were tuned on V1_01 and V1_02 only. V1_03 was held out and the final pipeline was run on it once.

What the numbers show:

- On the easy flight the camera alone is already good, and the IMU adds little.
- On harder flights the VO keeps losing tracking (286 PnP failures out of 2113 frames on V1_03 for stage 1). The VIO stays at 15 to 21 cm. On V1_03 it cuts the error from 107 cm to 15 cm and rejects 194 bad VO frames.
- Tilt (roll + pitch) error on V1_03 stays under 1 deg with the IMU, while the VO alone drifts to 32 deg.
- The estimated gyro bias matches the ground truth bias within about 0.002 rad/s.
- IMU only, without the camera, drifts by hundreds of metres on V1_01, so neither sensor works alone.
- On V1_01, bundle adjustment lowers the stage 2 error from 9.8 cm (map without BA) to 6.1 cm.

### 3D map

The map is only as good as the poses used to place it. On V1_03, the same flight mapped with three sets of poses:

![Map comparison](docs/map_comparison.png)

| V1_03 map built with | Voxels confirmed by 3+ frames |
|---|---|
| Stage 2 VO poses (camera only) | 9.9% |
| Stage 3 VIO poses | 18.6% |
| Ground truth poses | 22.0% |

With camera-only poses the walls come out doubled and smeared, and the floor is placed at different heights over time (the colour is height). With VIO poses the map is close to the one built with ground truth poses. The share of voxels seen by at least 3 frames is a simple measure of how well the frames agree.

On V1_01 the three maps look almost the same, because pose errors there (6 to 8 cm) are smaller than the stereo depth noise.

## Limitations

- **Heading still drifts.** Gravity tells the filter which way is down but not which way the drone faces, so yaw drifts slowly (about 6 deg over 100 s on V1_03). A heading reference such as satellite map fixes from gps-denied-nav, or loop closure, would fix this.
- **Stage 2 is fragile on hard flights.** After a tracking failure it restarts from a guessed pose and builds new landmarks from it, so the error stays in the map. That is why it does worse than stage 1 on V1_03. It has no relocalisation.
- **A direction bias on V1_01.** On V1_01 the VO's direction of motion is off by a fixed ~5.7 deg compared with the ground truth, in both stage 1 and stage 2. I ruled out a time offset, scale, the camera-to-IMU offset and rotation, and the ground truth orientation (checked against the accelerometer). It does not appear on the synthetic data, is much smaller on V1_02, and the Kalman filter (which never sees ground truth) also cannot make the camera and IMU agree on that flight. The cause is still unknown. `02b_diagnose.py` has all the checks.
- This is VIO with a mapping step, not SLAM: there is no loop closure, so the map does not correct the poses.
- Stereo depth noise grows with distance (11 cm baseline), so walls in the map are 10 to 20 cm thick even with ground truth poses.
- Python, so not real time with bundle adjustment on (about 10 to 17 fps on a laptop CPU, ESKF alone is fast).

## Project structure

```
drone-visual-inertial-odometry/
  scripts/
    01_check_data.py       load a sequence, check stereo rectification, IMU and ground truth
    02_stereo_vo.py        stage 1: frame-to-frame stereo VO
    02b_diagnose.py        error analysis: time offset, lever arm, direction bias, rotation axes, GT vs IMU
    03_local_ba.py         stage 2: local map + sliding-window bundle adjustment (--no-ba to compare)
    04_eskf.py             stage 3: ESKF VIO (--imu-only for dead reckoning)
    05_summary_figure.py   results figure and table for this README
    06_dense_map.py        stage 5: dense stereo map, PLY export, top view, orbit video
    07_readme_media.py     map comparison image and orbit GIF for this README
  docs/
    results.png, map_comparison.png, orbit.gif
  data/                    EuRoC sequences (not in the repo)
  outputs/                 trajectories and plots (not in the repo)
  requirements.txt
```

## Setup

```powershell
git clone https://github.com/AKASH4145/drone-visual-inertial-odometry.git
cd drone-visual-inertial-odometry
python -m pip install -r requirements.txt
```

Data: download the "Vicon Room 1" archive of the EuRoC MAV dataset from the ETH Research Collection (https://doi.org/10.3929/ethz-b-000690084). It contains one zip per flight in the ASL format. Extract each into `data\<sequence>\`, so you get for example `data\V1_01_easy\mav0\cam0\data\`.

Dataset license: In Copyright, non-commercial use permitted. M. Burri et al., "The EuRoC micro aerial vehicle datasets", IJRR 2016.

## Usage

Run from the project root. Every script takes `--seq` (default `V1_01_easy`).

```powershell
python scripts\01_check_data.py
python scripts\02_stereo_vo.py --seq V1_03_difficult
python scripts\03_local_ba.py --seq V1_03_difficult
python scripts\04_eskf.py --seq V1_03_difficult
python scripts\05_summary_figure.py
python scripts\06_dense_map.py --seq V1_03_difficult
python scripts\06_dense_map.py --seq V1_03_difficult --poses vo2 --video-frames 0
python scripts\06_dense_map.py --seq V1_03_difficult --poses gt --video-frames 0
python scripts\07_readme_media.py
```

`map.ply` can be opened in CloudCompare or MeshLab.

Each script prints its results and saves trajectories (TUM format) and plots to `outputs\<stage>\<sequence>\`. The trajectories can be checked with evo:

```powershell
evo_ape tum outputs\04_eskf\V1_03_difficult\gt_tum.txt outputs\04_eskf\V1_03_difficult\vio_tum.txt -va
```

## Future plans

- Loop closure and pose-graph optimisation, to fix heading drift (this is what would make it SLAM)
- Relocalisation after tracking failures
- Tightly coupled VIO (MSCKF), using feature points directly in the filter
- Fuse with gps-denied-nav satellite fixes for an absolute position and heading
- Port the slow parts to C++ for real-time speed
- Test on the Machine Hall and Vicon Room 2 flights

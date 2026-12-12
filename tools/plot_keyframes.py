#!/usr/bin/env python3
"""Draw a slam_rgbd run on a TUM sequence the way the ORB-SLAM viewer does, plus its trajectory error.

Everything is shown in the ground-truth frame after the rigid alignment of evaluate_trajectory.py.
Left: 3D view of the map points and the keyframes as camera frustums (image rectangle and rays to
the camera centre), with the estimated trajectory. Right: top view of the whole ground-truth path
and the parts where tracking worked. Bottom: absolute trajectory error (ATE) of every tracked frame.

Requires numpy and matplotlib. Uses evaluate_trajectory.py for association and alignment.
usage: python3 tools/plot_keyframes.py DATASET RUN_DIR OUTPUT.png [--json metrics.json]
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_trajectory import associate_timestamps, evaluate, read_trajectory  # noqa: E402

WIDTH, HEIGHT, FX, FY, CX, CY = 640, 480, 525.0, 525.0, 319.5, 239.5  # slam_rgbd defaults
FRUSTUM_SCALE = 0.03  # frustum depth as a share of the scene size, so dense keyframes stay readable
SEGMENT_COLORS = ["tab:green", "tab:orange", "tab:purple", "tab:brown"]  # tracked stretches, in order


def transform(R, t, points):
    """R p + t for each row; written out because numpy's matmul raises spurious warnings on this Mac"""
    return np.column_stack([points[:, 0] * R[i, 0] + points[:, 1] * R[i, 1] + points[:, 2] * R[i, 2]
                            for i in range(3)]) + t


def read_groundtruth(path):
    """TUM ground truth; the Pioneer files repeat a few timestamps, keep the first of each"""
    truth = np.loadtxt(path, comments="#")
    return truth[np.unique(truth[:, 0], return_index=True)[1]]


def read_ply(path):
    lines = path.read_text().splitlines()
    count = next(int(line.split()[2]) for line in lines if line.startswith("element vertex"))
    start = lines.index("end_header") + 1
    return np.array([[float(v) for v in line.split()[:3]] for line in lines[start:start + count]]).reshape(-1, 3)


def rotation(q):
    """camera-to-world rotation from a TUM quaternion qx qy qz qw"""
    x, y, z, w = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def frustum(pose, align_R, align_t, depth):
    """camera centre and the four image corners at the given depth, in the ground-truth frame"""
    corners = np.array([[(u - CX) / FX, (v - CY) / FY, 1.0] for u, v in
                        [(0, 0), (WIDTH - 1, 0), (WIDTH - 1, HEIGHT - 1), (0, HEIGHT - 1)]]) * depth
    R, t = rotation(pose[4:8]), pose[1:4]
    world = np.vstack([t, transform(R, t, corners)])
    return transform(align_R, align_t, world)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("run", type=Path, help="slam_rgbd output folder")
    parser.add_argument("output", type=Path)
    parser.add_argument("--json", type=Path, help="also write the metrics here")
    args = parser.parse_args()

    truth = read_groundtruth(args.dataset / "groundtruth.txt")
    estimate = read_trajectory(args.run / "trajectory.txt")
    keyframes = read_trajectory(args.run / "keyframe_trajectory.txt")
    points = read_ply(args.run / "map.ply")
    frames = list(csv.DictReader((args.run / "frames.csv").open()))

    score = evaluate(truth, estimate)
    align_R = np.array(score["rotation_estimate_to_reference"])
    align_t = np.array(score["translation_estimate_to_reference_metres"])
    ref_idx, est_idx = associate_timestamps(truth[:, 0], estimate[:, 0], score["timestamp_tolerance_seconds"])
    aligned = transform(align_R, align_t, estimate[:, 1:4])
    errors = np.linalg.norm(aligned[est_idx] - truth[ref_idx, 1:4], axis=1)
    t0 = float(frames[0]["timestamp"])

    metrics = {key: score[key] for key in ("matched_frames", "rmse_metres", "mean_metres", "median_metres", "max_metres")}
    metrics.update(paired_frames=len(frames), tracked_frames=len(estimate),
                   lost_frames=sum(row["status"] == "LOST" for row in frames),
                   relocalized_frames=sum(row["status"] == "RELOCALIZED" for row in frames),
                   keyframes_kept=len(keyframes), map_points_kept=len(points),
                   sequence_seconds=float(frames[-1]["timestamp"]) - t0)

    world_points = transform(align_R, align_t, points)
    scene = np.vstack([np.percentile(world_points, 2, axis=0), np.percentile(world_points, 98, axis=0), aligned])
    depth = FRUSTUM_SCALE * float((scene.max(0) - scene.min(0)).max())
    frustums = [frustum(pose, align_R, align_t, depth) for pose in keyframes]
    gaps = np.where(np.diff(estimate[:, 0]) > 1.0)[0] + 1  # separately tracked stretches are not joined
    segments = np.split(np.arange(len(estimate)), gaps)
    segment_of = np.concatenate([np.full(len(part), n) for n, part in enumerate(segments)])
    segment_names = [f"tracked stretch {n + 1}" for n in range(len(segments))]

    fig = plt.figure(figsize=(12, 8.2))
    grid = fig.add_gridspec(2, 2, height_ratios=[3, 1.35], width_ratios=[1.15, 1])

    # 3D view around the map, as in the ORB-SLAM viewer
    ax = fig.add_subplot(grid[0, 0], projection="3d", computed_zorder=False)
    ax.scatter(*world_points.T, s=3, color="black", depthshade=False, label="Map points")
    for i, c in enumerate(frustums):
        for k in range(4):  # rays from the centre, then the image rectangle
            ax.plot(*np.vstack([c[0], c[k + 1]]).T, color="tab:blue", linewidth=0.6)
            ax.plot(*np.vstack([c[k + 1], c[(k + 1) % 4 + 1]]).T, color="tab:blue", linewidth=0.6,
                    label="Keyframes" if i == 0 and k == 0 else None)
    for n, part in enumerate(segments):
        ax.plot(*aligned[part].T, color=SEGMENT_COLORS[n % 4], linewidth=1.8,
                label=f"Trajectory, {segment_names[n]}" if n < 4 else None)
    box = np.vstack([np.percentile(world_points, 2, axis=0), np.percentile(world_points, 98, axis=0),
                     *[c for c in frustums]])
    lo, hi = box.min(0) - 0.3, box.max(0) + 0.3
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_zlim(lo[2], hi[2])
    ax.set_box_aspect(hi - lo)
    ax.view_init(elev=22, azim=-125)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_zlabel("z (m)")
    ax.legend(loc="upper left", fontsize=8, frameon=False)
    ax.set_title("Map points and keyframes", fontsize=11)

    # top view of the whole sequence
    top = fig.add_subplot(grid[0, 1])
    shown = (truth[:, 0] >= t0) & (truth[:, 0] <= float(frames[-1]["timestamp"]))
    top.scatter(world_points[:, 0], world_points[:, 1], s=2, color="0.7", label="Map points")
    top.plot(truth[shown, 1], truth[shown, 2], color="0.45", linewidth=1.0, label="Ground truth, whole sequence")
    top.plot(*truth[shown, 1:3][0], marker="s", color="0.45", markersize=5)
    for i, c in enumerate(frustums):
        top.plot(*np.vstack([c[0], c[1], c[2], c[0]])[:, :2].T, color="tab:blue", linewidth=0.5,
                 label="Keyframes" if i == 0 else None)
    for n, part in enumerate(segments):
        top.plot(aligned[part, 0], aligned[part, 1], color=SEGMENT_COLORS[n % 4], linewidth=2.2,
                 label=f"Trajectory, {segment_names[n]}" if n < 4 else None)
    view = np.vstack([truth[shown, 1:3], np.percentile(world_points[:, :2], 2, axis=0),
                      np.percentile(world_points[:, :2], 98, axis=0)])
    top.set_xlim(view[:, 0].min() - 0.5, view[:, 0].max() + 0.5)  # a few far points would shrink the rest
    top.set_ylim(view[:, 1].min() - 0.5, view[:, 1].max() + 0.5)
    top.set_aspect("equal")
    top.set_xlabel("x (m)")
    top.set_ylabel("y (m)")
    top.grid(True, alpha=0.3)
    top.legend(loc="lower right", fontsize=8)
    top.set_title("Top view; the square marks the start", fontsize=11)

    # trajectory error of every tracked frame
    err = fig.add_subplot(grid[1, :])
    times = estimate[est_idx, 0] - t0
    for n in range(len(segments)):
        mask = segment_of[est_idx] == n
        err.scatter(times[mask], errors[mask] * 100, s=12, color=SEGMENT_COLORS[n % 4],
                    label=f"ATE, {segment_names[n]}" if n < 4 else None)
    err.axhline(score["rmse_metres"] * 100, color="tab:red", linestyle="--", linewidth=1,
                label=f"RMSE {score['rmse_metres'] * 100:.1f} cm over {score['matched_frames']} frames")
    err.set_xlim(0, metrics["sequence_seconds"])
    err.set_ylim(bottom=0)
    err.set_xlabel("Time since the first frame (s); frames without a point were lost")
    err.set_ylabel("Position error (cm)")
    err.grid(True, alpha=0.3)
    err.legend(loc="upper center", fontsize=8, ncol=5)
    fig.tight_layout()
    fig.savefig(args.output, dpi=200)
    print(json.dumps(metrics, indent=2))
    if args.json:
        args.json.write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()

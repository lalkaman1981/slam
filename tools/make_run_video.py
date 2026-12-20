#!/usr/bin/env python3
"""Replay a slam_rgbd run on a TUM sequence as a video.

Left: the camera image with the time since the first frame, the tracking status and the
feature, match and inlier counts. Right: top view in the ground-truth frame (after the rigid
alignment of evaluate_trajectory.py); the estimated trajectory and the kept keyframes appear as
the run reaches them, and the current camera is drawn as a frustum. Bottom: position error (ATE)
of every tracked frame so far against the time since the first frame; lost time is shaded.

Requires numpy, matplotlib, Pillow and imageio-ffmpeg.
usage: python3 tools/make_run_video.py DATASET RUN_DIR OUTPUT.mp4 [--fps 30]
"""
import argparse
import csv
import sys
from pathlib import Path

import imageio_ffmpeg
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_keyframes import (FRUSTUM_SCALE, associate_timestamps, evaluate, frustum,  # noqa: E402
                            read_groundtruth, read_ply, read_trajectory, transform)

STATUS_COLORS = {"INITIALIZED": "tab:green", "OK": "tab:green", "RELOCALIZED": "tab:purple", "LOST": "tab:red"}
ESTIMATE_COLOR = "tab:orange"  # estimated trajectory and its errors; ground truth is grey
STATUS_WORDS = {"INITIALIZED": "MAP INITIALIZED", "OK": "TRACKED", "RELOCALIZED": "RELOCALIZED", "LOST": "LOST"}


def nearest(times, t):
    i = int(np.searchsorted(times, t))
    return min((j for j in (i - 1, i) if 0 <= j < len(times)), key=lambda j: abs(times[j] - t))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("run", type=Path, help="slam_rgbd output folder")
    parser.add_argument("output", type=Path)
    parser.add_argument("--fps", type=int, default=30)
    args = parser.parse_args()

    rows = list(csv.DictReader((args.run / "frames.csv").open()))
    times = np.array([float(r["timestamp"]) for r in rows])
    t0 = times[0]
    rgb = [line.split()[:2] for line in (args.dataset / "rgb.txt").read_text().splitlines()
           if line.strip() and not line.startswith("#")]
    rgb_times = np.array([float(t) for t, _ in rgb])

    truth = read_groundtruth(args.dataset / "groundtruth.txt")
    estimate = read_trajectory(args.run / "trajectory.txt")
    keyframes = read_trajectory(args.run / "keyframe_trajectory.txt")
    points = read_ply(args.run / "map.ply")
    score = evaluate(truth, estimate)
    align_R = np.array(score["rotation_estimate_to_reference"])
    align_t = np.array(score["translation_estimate_to_reference_metres"])
    aligned = transform(align_R, align_t, estimate[:, 1:4])
    world_points = transform(align_R, align_t, points)
    ref_idx, est_idx = associate_timestamps(truth[:, 0], estimate[:, 0], score["timestamp_tolerance_seconds"])
    error_of = {int(e): float(np.linalg.norm(aligned[e] - truth[r, 1:4])) for r, e in zip(ref_idx, est_idx)}
    scene = np.vstack([np.percentile(world_points, 2, axis=0), np.percentile(world_points, 98, axis=0), aligned])
    depth = FRUSTUM_SCALE * float((scene.max(0) - scene.min(0)).max())
    gaps = np.where(np.diff(estimate[:, 0]) > 1.0)[0] + 1
    segments = np.split(np.arange(len(estimate)), gaps)
    shown = (truth[:, 0] >= t0) & (truth[:, 0] <= times[-1])

    fig = plt.figure(figsize=(12.8, 7.2), dpi=100)
    grid = fig.add_gridspec(2, 2, height_ratios=[2.15, 1], width_ratios=[1, 1], hspace=0.28, wspace=0.12,
                            left=0.05, right=0.98, top=0.95, bottom=0.08)

    cam = fig.add_subplot(grid[0, 0])
    cam.axis("off")
    first = np.asarray(Image.open(args.dataset / rgb[nearest(rgb_times, times[0])][1]).convert("RGB"))
    image = cam.imshow(first)
    clock = cam.text(0.02, 0.97, "", transform=cam.transAxes, va="top", fontsize=12, color="white",
                     bbox=dict(facecolor="black", alpha=0.6, edgecolor="none"))
    status = cam.text(0.98, 0.97, "", transform=cam.transAxes, va="top", ha="right", fontsize=12, color="white",
                      fontweight="bold", bbox=dict(facecolor="tab:green", alpha=0.85, edgecolor="none"))
    counts = cam.text(0.02, 0.03, "", transform=cam.transAxes, va="bottom", fontsize=10, color="white",
                      bbox=dict(facecolor="black", alpha=0.6, edgecolor="none"))
    cam.set_title(f"{args.dataset.name.replace('rgbd_dataset_', '')}: camera", fontsize=11)

    top = fig.add_subplot(grid[0, 1])
    top.plot(truth[shown, 1], truth[shown, 2], color="0.5", linewidth=1.0, label="Ground truth")
    truth_now, = top.plot([], [], "o", color="black", markersize=5, label="Ground truth now")
    # one colour for the estimate; stretches are separate lines so lost time is not bridged
    traces = [top.plot([], [], color=ESTIMATE_COLOR, linewidth=2.0,
                       label="Estimated trajectory (tracked frames)" if n == 0 else None)[0]
              for n in range(len(segments))]
    kf_lines = []
    for i, pose in enumerate(keyframes):
        c = frustum(pose, align_R, align_t, depth)
        line, = top.plot(*np.vstack([c[0], c[1], c[2], c[0]])[:, :2].T, color="tab:blue", linewidth=0.6)
        line.set_visible(False)
        kf_lines.append((pose[0], line))
    top.plot([], [], color="tab:blue", linewidth=0.8, label="Keyframes (kept)")  # legend entry; the real ones start hidden
    current, = top.plot([], [], color="tab:red", linewidth=1.8, label="Current camera")
    view = np.vstack([truth[shown, 1:3], aligned[:, :2]])
    top.set_xlim(view[:, 0].min() - 0.2, view[:, 0].max() + 0.2)
    top.set_ylim(view[:, 1].min() - 0.2, view[:, 1].max() + 0.2)
    top.set_aspect("equal", adjustable="datalim")
    top.set_xlabel("x (m)")
    top.set_ylabel("y (m)")
    top.grid(True, alpha=0.3)
    top.legend(loc="upper left", fontsize=7, framealpha=0.85)
    top.set_title("Top view", fontsize=11)

    err = fig.add_subplot(grid[1, :])
    duration = times[-1] - t0
    err.set_xlim(0, duration)
    err.set_ylim(0, max(error_of.values()) * 100 * 1.15)
    err.set_xlabel("Time since the first frame (s); red: tracking lost")
    err.set_ylabel("Position error (cm)")
    err.grid(True, alpha=0.3)
    dots = err.scatter([], [], s=10)
    cursor = err.axvline(0, color="black", linewidth=1)
    rmse_text = err.text(0.99, 0.95, "", transform=err.transAxes, ha="right", va="top", fontsize=10)
    lost_spans = []  # (start, end) of lost runs, drawn as they happen
    start = None
    for i, r in enumerate(rows):
        if r["status"] == "LOST" and start is None:
            start = i
        if start is not None and (r["status"] != "LOST" or i == len(rows) - 1):
            end = i if r["status"] != "LOST" else i
            span = err.axvspan(times[start] - t0, times[start] - t0, color="tab:red", alpha=0.15, linewidth=0)
            lost_spans.append((times[start] - t0, times[end] - t0, span))
            start = None

    est_index = {round(t, 6): i for i, t in enumerate(estimate[:, 0])}
    writer = imageio_ffmpeg.write_frames(str(args.output), (1280, 720), fps=args.fps, macro_block_size=8,
                                         codec="libx264", pix_fmt_out="yuv420p", quality=7)
    writer.send(None)
    last_estimate = None
    for i, r in enumerate(rows):
        now = times[i] - t0
        image.set_data(np.asarray(Image.open(args.dataset / rgb[nearest(rgb_times, times[i])][1]).convert("RGB")))
        clock.set_text(f"t = {now:5.2f} s since the first frame")
        status.set_text(STATUS_WORDS[r["status"]])
        status.get_bbox_patch().set_facecolor(STATUS_COLORS[r["status"]])
        counts.set_text(f"features {r['features']}   matches {r['matches']}   inliers {r['inliers']}")

        k = est_index.get(round(times[i], 6))
        if k is not None:
            last_estimate = k
        upto = last_estimate if last_estimate is not None else -1
        for n, part in enumerate(segments):
            visible = part[part <= upto]
            traces[n].set_data(aligned[visible, 0], aligned[visible, 1])
        for stamp, line in kf_lines:
            line.set_visible(stamp <= times[i] + 1e-6)
        if k is not None:
            c = frustum(estimate[k], align_R, align_t, depth * 1.6)
            current.set_data(*np.vstack([c[0], c[1], c[2], c[0]])[:, :2].T)
        else:
            current.set_data([], [])
        g = nearest(truth[:, 0], times[i])
        truth_now.set_data([truth[g, 1]], [truth[g, 2]])

        so_far = [e for e in est_idx if e <= upto]
        if so_far:
            dots.set_offsets(np.column_stack([estimate[so_far, 0] - t0, [error_of[e] * 100 for e in so_far]]))
            dots.set_color(ESTIMATE_COLOR)
            values = np.array([error_of[e] for e in so_far])
            rmse_text.set_text(f"RMSE so far {np.sqrt(np.mean(values ** 2)) * 100:.1f} cm over {len(values)} frames")
        cursor.set_xdata([now, now])
        for begin, end, span in lost_spans:
            right = min(end, now)
            if begin <= now:
                if hasattr(span, "set_width"):  # matplotlib 3.9+ returns a Rectangle
                    span.set_x(begin)
                    span.set_width(right - begin)
                else:
                    span.set_xy([[begin, 0], [begin, 1], [right, 1], [right, 0], [begin, 0]])

        fig.canvas.draw()
        frame = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
        writer.send(np.ascontiguousarray(frame))
    writer.close()
    plt.close(fig)
    print(f"wrote {args.output} ({len(rows)} frames, {len(rows) / args.fps:.1f} s at {args.fps} fps)")


if __name__ == "__main__":
    main()

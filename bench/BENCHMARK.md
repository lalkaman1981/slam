# Pipeline benchmarks: our implementation against OpenCV

This document explains how the benchmarks in `bench/` work, how to run them, and how the compared methods differ. The timing method is the one from lab3 (`modern-cpp26-27-lab3-optional-group-11`).

## Overview

The setup has two parts.

1. **C++ binaries.** Each operation has one source file, `bench/<operation>.cpp`. CMake builds it once per variant into `bench/compiled/`:
   - `<operation>_serial` runs our code in serial mode.
   - `<operation>_simd` runs our code in SIMD mode (mapping and pipeline).
   - `<operation>_parallel` runs our code in parallel mode (features, mapping and pipeline).
   - `<operation>_opencv` runs the closest OpenCV counterpart.

   A binary reads an input file and prepares the data. It then times one call between two `get_current_time_fenced()` calls and writes the result to `sink`. It prints the elapsed time in nanoseconds to stdout and nothing else. The parallel variant starts its thread pools before the timer, because the SLAM pipeline also starts its threads once per run: the mapping `execution_context` (the hardware threads, at most 8) and person 1's extractor pool, started by one extraction on a 256 px crop of the first frame.

2. **Python driver.** `bench/run_benchmarks.py` generates synthetic inputs and runs every binary several times. It stores the times in `bench/results/times.csv` and draws one chart per operation.

The binaries and all of our code they measure are compiled with `-O2`. Person 2 has serial and SIMD (`std::simd`) versions of the RANSAC inlier count and the refinement sums; `results/pose.png` was made before the SIMD version and shows serial against OpenCV. Person 1's extractor also has a parallel version with NEON kernels (commit `966625c`):

- the `serial` variants call it with `use_simd = false` and `threads = 1`, its scalar single-thread path, which is the code the December 12 serial lines measured;
- the pipeline `simd` variant calls it with NEON on one thread;
- the `parallel` variants call it with NEON and the features share of `split_pipeline_threads` (`src/our/pipeline_threads.hpp`), 6 of the 18 threads on the M5 Max.

Person 3's mapping chart adds the SIMD and parallel modes. In the pipeline chart's parallel line, extraction runs on the extractor pool; matching and pose stay on one thread (pose with its SIMD kernels), and the 42-unknown pose-graph solve stays on one thread.

## The four charts

| Chart | Ours | OpenCV | Input size |
|---|---|---|---|
| `results/features.png` | `extractFeatures` on two frames + `match_frames` | `cv::ORB::create(1000)->detectAndCompute` on two frames + `cv::BFMatcher(NORM_HAMMING, crossCheck=true)` | image side, 500 to 3900 px |
| `results/pose.png` | `estimatePoseRansac` + `refinePose` | `cv::estimateAffine3D` (RANSAC) + rotation by SVD + `cv::solvePnPRefineLM` | correspondences, 500 to 10,000 |
| `results/mapping.png` | `solveCholesky`, serial, SIMD and parallel | `cv::solve(..., DECOMP_CHOLESKY)` | unknowns, 60 to 1200 (6 per keyframe) |
| `results/pipeline.png` | per frame: `extractFeatures`, `match_frames`, `trackFrame`; then one pose-graph solve with `solveCholesky` | per frame: ORB, BFMatcher, `estimateAffine3D`, `solvePnPRefineLM`; then the same pose-graph system solved with `cv::solve` | image side, 500 to 3700 px in steps of 400, 8 frames per sequence |

## How the methods differ

These differences matter when reading the charts. Accuracy figures come from a check run on the generated inputs on November 28, 2026.

| Step | Ours | OpenCV | Effect |
|---|---|---|---|
| Feature extraction | FAST-9 with a Harris score, grid selection, 8 levels at scale 1.3, our BRIEF pattern (person 1) | FAST with Harris ranking, its own pyramid and orientation, hand-written NEON kernels | OpenCV keeps close to the 1000 requested features (946 to 1000 per frame); ours returns 350 to 520 after the grid filter. OpenCV does more work per frame and is still faster. |
| Matching | mutual nearest neighbour, ratio test, orientation-histogram filter | brute-force Hamming with cross-check only | OpenCV returns about 500 matches per pair, ours about 120 to 155. |
| 3D-3D pose | rigid 6-DOF fit (Horn), at most 500 RANSAC iterations, refit on inliers (person 2) | 12-DOF affine fit with its own iteration rule; the 3x3 part is projected to a rotation | An affine fit needs points that are not coplanar, so the synthetic scene is a three-plane roof. |
| 3D-2D refinement | Levenberg-Marquardt with Huber weights, at most 10 iterations | Levenberg-Marquardt without a robust kernel, at most 10 iterations | With 10% outlier observations, ours ends within 1 mm of the true pose; OpenCV ends 0.17 m off. |
| Cholesky | our row-oriented solver (the constexpr template in `cholesky.hpp`, called by `solveCholesky` in `linalg.cpp`), scalar or two-lane NEON dot products. Parallel factors 32 columns at a time and splits the rows below them over the threads when a chunk gets at least 65,536 multiply-adds; smaller systems stay on one thread | `cv::solve` hands the factorization to LAPACK; on macOS that is Apple's Accelerate | All three solutions agree to about 1e-11. Accelerate is a separately optimized library, so `-O2` does not apply to it. At 1200 unknowns its process user time did not exceed wall time, so it does not appear to use extra threads. |
| Pipeline mapping | `linearizePoseGraph` (ours) + `solveCholesky` | `linearizePoseGraph` (ours) + `cv::solve` | OpenCV has no SLAM mapping; only the linear solver differs. Both chains track all 7 frame pairs within a few centimetres. With 8 frames the system has 42 unknowns, so the parallel variant runs it on one thread. |

In the pipeline chain, ours passes the previous frame's matched points to `trackFrame` as the local map, so refinement runs. The OpenCV chain refines on the RANSAC inliers, the usual practice when there is no robust kernel.

## Parallel mapping on whole sequences

The pipeline chart uses 8 frames, so its pose graph is too small for threads to help. The whole mapping step was therefore also timed on two full runs. Setup: December 3, 2026; Apple M5 Max with 18 cores in two performance levels (6 and 12); Apple clang 21; macOS 27.0.1; Release build of `integration/` (`-O3`).

Synthetic sequence: `slam_mapping_sequence`, 360 frames, total `updateMap` time, median of 3 runs.

| Mode | Threads | Time (s) | Speedup over serial |
|---|---|---|---|
| `serial` | 1 | 2.50 | 1.00 |
| `serial_simd` | 1 | 2.32 | 1.07 |
| `parallel` | 1 | 2.49 | 1.00 |
| `parallel` | 2 | 1.71 | 1.46 |
| `parallel` | 4 | 1.30 | 1.92 |
| `parallel` | 8 | 1.16 | 2.15 |

TUM fr1/desk2: `slam_rgbd`, mapping time from its `Seconds:` line, one run per configuration.

| Mode | Threads | Time (s) | Speedup over serial |
|---|---|---|---|
| `serial` | 1 | 5.05 | 1.00 |
| `serial_simd` | 1 | 4.54 | 1.11 |
| `parallel` | 2 | 3.64 | 1.39 |
| `parallel` | 4 | 2.87 | 1.76 |
| `parallel` | 8 | 2.69 | 1.87 |

The previous parallel mode (commit `357dea3`, new threads on every call) took 1.77 s on the synthetic sequence and 3.90 s on desk2 in the same session, so the 8-thread pool is about 1.5 times faster on both. Every parallel run wrote `trajectory.txt` and `map.ply` byte-identical to the serial run (checked with `cmp`).

The C++26 version of person 3's code was compared with `ab55100` on December 12, 2026, with 3 interleaved runs per mode. Its outputs on desk2 and on the synthetic sequence are byte-identical, and its mapping time is within 1% in every mode (desk2 with 8 threads: 2.73 s against 2.75 s). In the lab3 mapping chart, from 360 unknowns up, the geometric mean of the time ratio to `ab55100` is 0.99 (serial), 1.00 (SIMD) and 1.01 (parallel). Single points range from 6% faster to 6% slower. The tables and charts above were not rerun.

Going from 4 to 8 threads saves little. The work that stays serial (map commits, culling, covisibility updates and the triangular substitutions) is the likely limit. On December 3, feature extraction (about 17.2 s) and tracking (about 4.9 s) were serial in every mode, so the whole desk2 run went from about 27.2 s to 25.0 s.

Since December 20, every parallel part has its own thread pool (extraction, relocalization, mapping), and loop detection also scores the covisible neighbours in parallel. At `-O2` the whole desk2 run takes 27.91 ± 0.20 s in `serial` and 5.43 ± 0.03 s in `parallel` (mean ± SD of 10 runs). `integration/README.md` has the new mapping table, the thread split and the profile.

The features chart keeps the serial and OpenCV lines from December 12 and adds the parallel line from December 20. A rerun of `features_serial` at 500, 2000 and 3900 px on December 20 gave 57.7, 508 and 1668 ms, 6-13% below the December 12 values (61.8, 542 and 1907 ms). The code of that path did not change, so the difference is between the two sessions. In the same way, `pipeline_serial` at 3700 px took 5.99 s against 6.20 s in the CSV; `pipeline_parallel` took 0.68 s in the chart run and 0.67 s in the rerun.

The pipeline chart's SIMD line was added on December 20 (`--operations pipeline --variants simd`). At 3700 px it takes 441 ms, against 680 ms for the parallel line, and it is faster than the parallel line from 2900 px up. Person 1's extractor returns the same 803 points on 1 and 6 threads for a 3700 px frame, but takes 52 ms on 1 thread and 81 ms on 6; on a 1300 px frame 6 threads are 2.7 times faster (10 ms against 27 ms). The parallel extractor therefore scales badly on large images.

To repeat a measurement:

```
build/integration/slam_mapping_sequence /tmp/slam-map-par8 --mode parallel --threads 8
build/integration/slam_rgbd data/rgbd_dataset_freiburg1_desk2 /tmp/desk2-par8 \
  --fx 517.3 --fy 516.5 --cx 318.6 --cy 255.3 --mode parallel --threads 8
```

## Synthetic data

`run_benchmarks.py` writes everything to `bench/inputs/` once per (kind, size, seed) and reuses it. It needs only numpy; PNG files are written with the standard library's `zlib`.

- **Images:** a camera views a textured roof of three planes. The camera moves 4 cm sideways and 1.5 cm down and turns 0.6 degrees per frame. The texture is evaluated per pixel, so every resolution shows the same scene. Intrinsics scale with the image (`fx = fy = 0.8 · side`), so the field of view is the same at every size. Depth is stored as 16-bit PNG at 5000 units per metre, as person 2's code expects.
- **Pose:** random points in a 640x480 view under a known rigid motion. Pairs have 5 mm noise and 30% outliers; observations have 1 px noise and 10% outliers.
- **Cholesky:** the normal matrix of a pose graph with chain and loop edges and a prior on the first keyframe.

## Files

| path | purpose |
|---|---|
| `src/utils/time_measurements.cpp` | timing helpers, copied unchanged from lab3 |
| `bench/options_parser/` | command line parsing (`-i` input file), copied from lab3; only the `-t` help text differs |
| `bench/bench.hpp` | variant to execution mode (`BENCH_SIMD`, `BENCH_PARALLEL`), `sink`, input readers, OpenCV helpers |
| `bench/<operation>.cpp` | one benchmark per file: `features`, `pose`, `mapping`, `pipeline` |
| `bench/CMakeLists.txt` | builds each operation per variant at `-O2`; included from `integration/CMakeLists.txt` |
| `bench/run_benchmarks.py` | generates inputs, runs binaries, writes CSV and charts |
| `bench/inputs/` | generated inputs (ignored by git) |
| `bench/compiled/` | built binaries (ignored by git) |
| `bench/results/` | `times.csv` and the four `.png` charts |

The other benchmarks in `bench/` (`mapping_bench.cpp`, `pose_estimation_bench.cpp`) are separate and unchanged.

## Requirements

- CMake 3.25 or newer and a compiler with C++26 support. Everything is compiled with `-std=c++26` on Apple clang 21 (libc++ 21), which implements part of the C++26 draft.
- Boost.Program_options. On macOS: `brew install boost`.
- OpenCV 4.11 with `core`, `imgproc`, `imgcodecs`, `flann`, `features2d` and `calib3d`. Without `features2d` and `calib3d` the integration still builds and skips the benchmarks.
- Python 3 with `numpy` and `matplotlib`.

The local OpenCV was built for these benchmarks and installed in `~/.local/opencv-4.11.0`. An earlier copy under `/private/tmp` was cleared by macOS, so the install now lives in the home folder. To rebuild it from source:

```
cmake -S opencv-4.11.0 -B slam-opencv-build -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_LIST=core,imgproc,imgcodecs,flann,features2d,calib3d \
  "-DCMAKE_CXX_FLAGS_RELEASE=-O2 -DNDEBUG" "-DCMAKE_C_FLAGS_RELEASE=-O2 -DNDEBUG" \
  -DCMAKE_INSTALL_PREFIX=$HOME/.local/opencv-4.11.0
cmake --build slam-opencv-build -j && cmake --install slam-opencv-build
```

## Building

```
cmake -S integration -B build/integration -DCMAKE_BUILD_TYPE=Release \
  -DOpenCV_DIR=$HOME/.local/opencv-4.11.0/lib/cmake/opencv4
cmake --build build/integration -j
```

The binaries are written to `bench/compiled/`, independent of the build directory. Their compile commands end with `-O2`, which overrides the `-O3` that Release adds before it.

## Running

```
cd bench
python3 run_benchmarks.py --runs 5
```

- `--runs` sets the number of measured runs per case. One extra warm-up run is made first and not counted.
- `--operations` limits the run, for example `--operations mapping pose`.
- `--sizes` replaces the sizes of an operation, for example `--sizes features=500,1000 pipeline=500`.
- `--seed` sets the random seed (default 42).
- `--results` sets the output folder inside `bench/` (default `results`).
- `--variants` runs only the named variants, for example `--variants parallel`. Rows of the other variants are kept from the existing `times.csv` in the results folder, so every line is drawn again in the same chart.

The script prints the median time of every case and writes `results/times.csv` with the columns `operation, variant, size, run, time_ns`, plus the four charts.

A single binary can also be run by hand:

```
bench/compiled/mapping_simd -i bench/inputs/system_600_42.bin
```

## Adding an operation

1. Write `bench/<operation>.cpp`. Read the input and prepare everything before `get_current_time_fenced()`. Time only the measured call, add its result to `sink` afterwards, and print `to_ns(total_time)`. Put the OpenCV counterpart under `#ifdef BENCH_OPENCV`.
2. Add the operation and its variants to `bench/CMakeLists.txt`.
3. Add its input generator, sizes, variants and chart labels to `run_benchmarks.py`.
4. Add a row to the method-differences table above.

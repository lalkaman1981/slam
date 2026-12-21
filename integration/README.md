# Integrated RGB-D SLAM

The integration incorporates `origin/pose_estimation_base` at `ddd9bdd`, which already
contains `origin/master` at `15659fe`. That tree's root CMake project and placeholder
`main.cpp` are kept. Build the working pipeline using this separate CMake entry point.

Person 3's original `headers/BA` implementation now lives in `src/our/mapping` with
`.hpp` headers, the existing four-space source style and camelCase APIs consistent
with the pose-estimation module. The original synthetic driver is preserved and
adapted as `examples/mapping_sequence.cpp`.

## Build and test

Requires CMake 3.25+, threads, OpenCV 4 with `core`, `imgproc`, `imgcodecs`, and a compiler with
C++26 support; all three parts build with `-std=c++26`. Here C++26 means what Apple clang 21
(`clang-2100.1.1.101`) and its libc++ 21 implement under that flag, which is part of the C++26
draft; see [C++26 in person 3's code](#c26-in-person-3s-code) for what is missing.
Boost is unnecessary for this executable. OpenCV supplies images and image operations. All
three parts use one matrix type, `slam::Matrix` (`src/our/mapping/linalg.hpp`), and one
thread pool, `slam::execution_context`. Mapping uses its own Schur-complement bundle
adjustment and Cholesky pose-graph solver. There is no Ceres/g2o/ready-made BA or graph optimizer.

From the repository root:

```sh
cmake -S integration -B build/integration -DCMAKE_BUILD_TYPE=Release
cmake --build build/integration -j 8
ctest --test-dir build/integration --output-on-failure
```

If OpenCV is outside the normal search path, add
`-DOpenCV_DIR=/path/to/opencv/lib/cmake/opencv4`. In this workspace a minimal OpenCV
4.11 build is installed in `~/.local/opencv-4.11.0` (see `bench/BENCHMARK.md`), so the
actual configure command is:

```sh
cmake -S integration -B build/integration \
  -DOpenCV_DIR=$HOME/.local/opencv-4.11.0/lib/cmake/opencv4 \
  -DCMAKE_BUILD_TYPE=Release
```

Person 3's sources are compiled with `-Wall -Wextra -Wpedantic`. To check memory and
undefined behavior:

```sh
cmake -S integration -B build/integration-asan \
  -DOpenCV_DIR=$HOME/.local/opencv-4.11.0/lib/cmake/opencv4 \
  -DCMAKE_BUILD_TYPE=Debug -DSLAM_SANITIZERS=ON
cmake --build build/integration-asan -j 8
ctest --test-dir build/integration-asan --output-on-failure
```

To check the parallel mode for data races, use a separate ThreadSanitizer build
(`SLAM_TSAN` cannot be combined with `SLAM_SANITIZERS`):

```sh
cmake -S integration -B build/integration-tsan \
  -DOpenCV_DIR=$HOME/.local/opencv-4.11.0/lib/cmake/opencv4 \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo -DSLAM_TSAN=ON
cmake --build build/integration-tsan -j 8
ctest --test-dir build/integration-tsan --output-on-failure
```

OpenCV itself is not instrumented. On December 3, 2026 the full 360-frame
`slam_mapping_sequence --mode parallel --threads 8` run (with its loop closure) finished under
ThreadSanitizer with no reports. On December 12, 2026 all eight test suites of the C++26 build
passed under ThreadSanitizer and under AddressSanitizer/UndefinedBehaviorSanitizer.

The test suites cover the current upstream pose implementation, conversion conventions,
finite-difference BA Jacobians, SIMD parity and convergence, exact parallel parity for
1, 2, 3 and 8 threads, the thread pool, compile-time checks (`compile_time_tests`), real image extraction
through tracking and mapping, default settings, lost tracking and relocalization,
loop candidate consistency and correction, landmark fusion/culling, and exports.
The remote's old `pose_estimation_core_tests.cpp` references headers absent from that
branch and is retained unchanged; the current `pose_estimation_tests.cpp` is built.

## Run on RGB-D images

Input is a TUM-style directory with `rgb.txt`, `depth.txt`, and their image files.
Each list contains `timestamp relative/image/path` rows, optionally preceded by `#`
comments. Lists must be strictly increasing. RGB frames are greedily paired with the
nearest unused depth frame within 20 ms. Skipped/unpaired images do not enter SLAM.
Provide the sequence's pinhole intrinsics and registered 16-bit depth images.

```sh
build/integration/slam_rgbd /path/to/dataset /path/to/output \
  --fx 517.3 --fy 516.5 --cx 318.6 --cy 255.3 \
  --depth-scale 5000 --mode serial
```

`--mode parallel` gives each parallel part its own thread pool. `--feature-threads N`,
`--relocalization-threads N` and `--threads N` (mapping) set the pool sizes, counting the
main thread. By default `split_pipeline_threads` (`src/our/pipeline_threads.hpp`) divides
the hardware threads equally, 6/6/6 on an 18-core M5 Max. Other modes use one thread.

Image dimensions come from the first RGB frame. Depth units default to 5000 per metre;
another `--depth-scale` is converted at the input boundary, with invalid depths kept zero.
Additional options are `--features 1000`, `--max-frames 100` and
`--min-initial-points 60`. The upstream grid filter may return substantially fewer
features than requested. The integration defaults require 60 valid depth points to
initialize and more than 15 associated map points for keyframe insertion.

Outputs:

- `map.ply`: active 3D landmarks in the first camera's coordinate system.
- `trajectory.txt`: successfully tracked frames in TUM camera-to-world format.
- `keyframe_trajectory.txt`: active keyframes in the same format.
- `frames.csv`: initialization, tracking/relocalization/loss status, counts and timings.

Lost frames are omitted from the trajectory; they are explicitly marked in `frames.csv`.
All tracked frame poses follow later map corrections through their reference keyframes.
The CLI exits nonzero if input/export fails or fewer than two frames are tracked.

A reproducible generated-image smoke test needs no downloaded dataset:

```sh
python3 tests/generate_rgbd_fixture.py /tmp/slam-rgbd-fixture
build/integration/slam_rgbd /tmp/slam-rgbd-fixture /tmp/slam-fixture-output \
  --fx 300 --fy 300 --cx 191.5 --cy 127.5
```

## API

The public headers of all three parts, with examples, are described in the
[repository readme](../readme.md#api).

## Module boundaries and execution modes

`RgbdPipeline` calls person 1's extractor and frame matcher and person 2's depth RANSAC,
pose refinement and relocalization. It carries verified landmark associations forward,
searches the local map by projection, geometrically filters observations, and invokes
local mapping and loop closing. Keyframe images support relocalization; culled
keyframes release their cached images.

Poses and vectors are `slam::Pose` and `slam::Matrix` in all three parts, world-to-camera.
`integration_adapters` converts only the feature format. Person 1's features use pyramid-level
integer coordinates, radian angles and four 64-bit descriptor words. Mapping stores
original-image coordinates, degree angles, depth per feature and 32 descriptor bytes.
`composePose`, `inversePose`, `expSE3` and `logSE3` have one implementation, in person 2's
`pose_estimation.cpp`. Person 2's twist is (rho, phi), translation first; mapping's
`slam::expSE3`/`slam::logSE3` take (omega, upsilon) and swap the halves in `se3.cpp`.

Loop matching/scoring reuse person 1; loop hypotheses call person 2's RANSAC on
existing map points expressed in the candidate/current cameras. Person 3 then performs
reciprocal guided matching and robust bidirectional reprojection refinement. These
steps support triangulated landmarks without stored sensor-depth samples.

The CLI's `--mode` selects how the whole pipeline runs:

| Mode | Extraction (person 1) | Tracking (person 2) | Relocalization | Mapping (person 3) |
| --- | --- | --- | --- | --- |
| `serial` | scalar, one thread | scalar | one thread | scalar, one thread |
| `serial_simd` | NEON, one thread | `std::simd` kernels | one thread | two-lane FP64 SIMD, one thread |
| `parallel` | NEON, extractor pool | `std::simd` kernels | relocalization pool | mapping pool |

Tracking runs on the main thread in every mode. Its `std::simd` kernels (RANSAC inlier count,
pose system of `refinePose`) use `<simd>` where the standard library has it (GCC 16); with
Apple clang 21 `src/our/simd_compat.hpp` supplies the same operations with two FP64 lanes.
The stages of a frame do not overlap, and the main thread computes its share of each parallel
loop. The three pools are `slam::execution_context` objects; with Tracy they name their
threads `extract worker`, `track worker` and `map worker`. OpenCV keeps its own Grand Central
Dispatch threads for resizing and filtering.

The table below lists what person 3's mapping modes do.

| Mapping mode | Implementation |
| --- | --- |
| `serial` | Scalar observations, optimization and map operations |
| `serial_simd` | Two-lane FP64 vectors for projection, residuals/Jacobians, loop refinement, Schur products and Cholesky dot products; scalar tails |
| `parallel` | A thread pool started once per pipeline (`execution_context`). Split over threads: BA residuals, normal equations, Schur complement and point updates, the Cholesky factorization of large systems, landmark refinement, visible-landmark search, triangulation search and checks, fusion search, map correction, pose-graph linearization and loop candidates. Map changes are applied in serial order |

`serial_simd` runs on every platform. The backend is chosen at compile time:

| Target | Backend (`simdBackendName()`) |
| --- | --- |
| AArch64 (GCC, Clang, MSVC) | `neon`: explicit NEON intrinsics |
| x86-64, or x86 with SSE2 (GCC, Clang, MSVC) | `sse2`: explicit SSE2 intrinsics |
| Other GCC/Clang targets (32-bit ARM, RISC-V, POWER, WebAssembly, ...) | `vector-extensions`: portable GCC/Clang vectors, lowered to the target's SIMD unit or to scalar code |
| Other compilers | `scalar`: same paired algorithm on two scalars |

`slam_rgbd`, `slam_mapping_sequence` and `slam_mapping_bench` print the backend on
stderr. Configure with `-DSLAM_SIMD_BACKEND=portable` or `scalar` to force the
portable or scalar backend; `auto` (the default) uses the table above. Forcing
`scalar` separates the effect of the paired data layout from the effect of SIMD lanes.
Checked so far: all three backends on Apple arm64 and on x86-64 (Rosetta), and a
compile of the portable backend for 32-bit ARM. MSVC, RISC-V, POWER and WebAssembly
builds have not been run.

Parallel mode gives the same output as serial, bit for bit, for any thread count.
`execution_context::parallel_for` splits a range into fixed chunks
`[k * grain, (k + 1) * grain)` that do not depend on the number of threads. Each chunk
writes only its own outputs, every sum is formed in the same order as in serial code, and
map changes (new landmarks, fusion, observations) are applied in serial order after a
parallel search. Small jobs, such as the 42-unknown pose graph in the benchmarks, run as
one chunk on the calling thread. The tests compare parallel results with `==` for 1, 2, 3
and 8 threads. On the synthetic sequence `cmp` finds `trajectory.txt`,
`keyframe_trajectory.txt` and `map.ply` identical to serial. On desk2 `map.ply` is identical;
the trajectories differ by up to 1e-7 m, because tracking uses its `std::simd` kernels in
`parallel` as in `serial_simd`. `serial_simd` changes the order of some sums, so its mapping
results agree with serial to about 1e-11.

Mapping time measured on December 20, 2026 (Apple M5 Max, Apple clang 21, `-O2` with frame
pointers, Tracy off). Each configuration ran 10 times in interleaved rounds with a new random
order per round, after a warm-up run. Synthetic is the total `updateMap` time of
`slam_mapping_sequence`; desk2 is the mapping time `slam_rgbd` prints for TUM fr1/desk2 with
the default 6/6/6 split. Values are mean ± standard deviation; the 95% bootstrap intervals of
the speedups are within ±0.02.

| Mode | Threads | Synthetic (s) | Speedup | desk2 (s) | Speedup |
| --- | --- | --- | --- | --- | --- |
| `serial` | 1 | 2.645 ± 0.020 | 1.00 | 6.010 ± 0.049 | 1.00 |
| `serial_simd` | 1 | 2.342 ± 0.010 | 1.13 | 5.129 ± 0.055 | 1.17 |
| `parallel` | 2 | 1.634 ± 0.004 | 1.62 | | |
| `parallel` | 4 | 1.068 ± 0.002 | 2.48 | | |
| `parallel` | 6 | 0.920 ± 0.002 | 2.88 | 2.417 ± 0.013 | 2.49 |
| `parallel` | 8 | 0.920 ± 0.003 | 2.88 | | |

The whole desk2 run (features, tracking with relocalization, mapping) takes 27.91 ± 0.20 s in
`serial`, 16.00 ± 0.20 s in `serial_simd` and 5.43 ± 0.03 s in `parallel`. Before each part
had its own pool (extractor 8 threads, relocalization on one thread, mapping 8 threads) it
took 8.83 ± 0.03 s. The split proportional to single-thread work (7/5/6) is 3.3% slower
than 6/6/6 (95% CI 2.7 to 3.8%). Giving every pool all 18 threads is 5.0% faster (4.5 to
5.4%), because the stages do not overlap; the default keeps the pools within the core count.

Profile (`/usr/bin/sample`, 1 ms, share of mapping time on the main thread, desk2):

| Step | `serial` | `parallel`, 6 threads |
| --- | --- | --- |
| Local bundle adjustment | 47% (Schur complement 24%) | 52% (Schur complement 12%) |
| Loop detection, almost all brute-force descriptor matching | 40% | 19% |
| Fusion | 8% | 16% |
| Triangulation | 2% | 5% |
| Main thread waiting for workers | | 11% |

Effects measured at `-O2` (paired t-test over the 10 rounds, Holm correction over 35
comparisons, 95% confidence interval of the relative difference). Both builds of each pair
are compiled with `-falign-functions=64`, because the same source built with and without it
differs by 2.6 to 4.9% on the synthetic sequence, more than run-to-run noise (SD 0.2 to 1.2%).

- C++26 changes against `ab55100`: no significant difference; intervals within -1.3% and
  +0.9% in every mode on both sequences. Outputs identical.
- `[[likely]]`/`[[unlikely]]` (25 branches with more than 99% one way in clang coverage
  counts): no significant difference in 8 comparisons; intervals within -0.8% and +1.0%.
- Parallel neighbour scoring in `findLoopCandidates`: parallel mapping 24.3% faster on the
  synthetic sequence (23.8 to 24.8%) and 15.6% faster on desk2 (15.0 to 16.1%).

`bench/BENCHMARK.md` has the earlier `-O3` measurements and the comparison with the previous
parallel mode.

```sh
# End-to-end mapping on recorded synthetic features/poses with known ground truth:
build/integration/slam_mapping_sequence /tmp/slam-map-benchmark --mode all

# Isolated residual/Jacobian throughput with numerical checks:
build/integration/slam_mapping_bench

# Native scalar/SIMD/parallel Cholesky solve with a known solution:
build/integration/slam_mapping_bench --solver
```

`slam_mapping_sequence` preserves the original 360-frame room trajectory. It supplies
simulated tracking, so use `slam_rgbd` to exercise actual extraction and pose estimation.
`slam_mapping_bench` measures single kernels; the table above has whole-run mapping times. Use the same input,
configuration, compiler and machine when comparing modes.

## C++26 in person 3's code

All targets compile with `-std=c++26` (`cxx_std_26`) on Apple clang 21.0.0 (`clang-2100.1.1.101`)
with libc++ 21. C++26 in this README means the part of the C++26 draft that this compiler and
library implement; the features they lack are listed at the end of this section.

| Feature | Standard | Where | Purpose |
| --- | --- | --- | --- |
| `consteval` table builder, `constexpr std::array` | C++20 | `map.hpp`: `make_pyramid_tables`, `pyramid` | The scale, sigma² and 1/sigma² tables are computed by the compiler with the loop `createMap` used to run, so the values are unchanged. `static_assert(pyramid_scale == PYRAMID_SCALE)` in `integration_adapters.cpp` replaces the run-time pyramid check. |
| `static_assert` on former comments | C++11, HIC 7.1.10 | BA grains, Cholesky block size, descriptor size, cache line | A wrong constant stops the build. |
| `constexpr` matrices and SE(3) helpers | C++20 | `Matrix`, `dot`, `cross`, `skew`, `invert3`, `DenseMatrix`, `transformPoint`, quaternions | `tests/compile_time_tests.cpp` checks them with `static_assert`. A read outside a matrix in such a check is a compile error. |
| `if consteval` | C++23 | `constant_math.hpp`, `detail::innerProduct` | The compiler takes a plain arithmetic path; the run time keeps `std::sqrt` and the NEON/SSE2 code. With it, the whole blocked Cholesky (`cholesky.hpp`) runs inside `static_assert` on exact systems. |
| Structured binding packs | C++26 | `dot` | `auto &[... x] = a.data; return (0.0 + ... + (x * y));`. The products are expanded at compile time, in the loop's order. |
| `std::mdspan`, multidimensional `operator[]` | C++23 | `DenseMatrix` (`layout_right` mapping, `view()`), `cholesky.hpp` | Indexing goes through the standard mapping in place of hand-written `r * n + c`. |
| `std::expected` | C++23 | `solveCholesky`, `invert3` | A failed solve reports the reason and the column or row (`solve_error_t`); the tests check both. |
| Concepts | C++20 | `range_function` (`parallel_for`), `row_runner` (Cholesky), `Matrix::identity() requires (R == C)` | A wrong callable or matrix shape gives a short error at the call. |
| `= delete("reason")`, `_` | C++26 | `thread_pool.hpp`, `execution_context.hpp` | The reason appears in the compile error; lock guards are named `_`. |
| `[[likely]]`, `[[unlikely]]` | C++20 | `bundle_adjustment.cpp`, `cholesky.hpp`, `map.cpp`, `execution_context.hpp` | 25 branches that clang coverage counts show going one way in more than 99% of 0.5 to 41 million passes. No significant effect at `-O2` (see above); kept because outputs are unchanged. |
| `constexpr` thread split | C++20 | `src/our/pipeline_threads.hpp` | `split_pipeline_threads` divides the threads between the pools; `static_assert` checks the 18-thread split. |

All of these leave run-time results unchanged: the tests compare the folded `dot`, the
pyramid tables and the run-time `square_root` with the former code bit for bit. TUM
fr1/desk2 and the synthetic sequence write byte-identical `trajectory.txt`,
`keyframe_trajectory.txt` and `map.ply` to commit `ab55100` in serial, serial_simd and
parallel modes. Mapping time is within 1% of `ab55100` on both sequences (December 12,
2026, 3 interleaved runs per mode).

Not used, and why:

- **Contracts, reflection and `template for`:** Apple clang 21 does not implement them. GCC 16.1 does, with `-fcontracts` and `-freflection`. A macro wrapper would break HIC 16.1.1, so they are not in the code. With GCC 16 these checks would become contracts:
  - `parallel_for`: `pre(grain > 0)`
  - `detail::innerProduct`: `pre(a.size() == b.size())`, now an `assert`
  - `Matrix::operator()` and `DenseMatrix::operator()`: `pre(r < rows && c < cols)`
  - `thread_pool::submit`: `pre(!done_m)`
  - `quaternionToRotation`: `post(R: orthonormal)`, with the observe semantic
- **Not in libc++ 21:** `std::simd`, `<linalg>`, `submdspan`, `inplace_vector` and `std::execution`.
- **Modules:** the Command Line Tools have no `clang-scan-deps`, which CMake needs for them.
- **`[[assume]]`, `[[indeterminate]]` and compile-time `ExecutionMode` dispatch:** not done.

## Paper scope and limits

The design follows local mapping, covisibility, keyframe/point culling and loop correction
from [ORB-SLAM (2015)](https://arxiv.org/abs/1502.00956). This project follows the team's
RGB-D adaptation: metric depth initialization and fixed-scale SE(3), with virtual stereo
depth residuals. It is not a reproduction of the paper's monocular initializer, learned
BoW vocabulary, or Sim(3) scale correction. Place recognition uses descriptor similarity
over old keyframes, and the dense graph solver is intended for small experiments.

Person 3's implementation has been checked against the authors' original C++ source.
See [paper_mapping.md](paper_mapping.md) for the routine-by-routine correspondence,
the corrected mapping behavior and the explicit RGB-D/team-interface differences.
This mapping revision does not replace person 2's depth-dependent tracking or recovery.

Input must already be registered to a pinhole camera; the integration does not estimate
calibration or remove lens distortion. Real sequence tracking can be lost; successful
synthetic tests do not establish paper-level accuracy on arbitrary recordings. See
`validation.md` for the measured results and their limits.

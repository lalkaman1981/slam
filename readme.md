

ORB-SLAM-style RGB-D SLAM in three parts: ORB features and matching, RGB-D tracking with
relocalization, and mapping with local bundle adjustment, loop closing and a pose graph. Each
part has a serial, a SIMD and a parallel mode. All parts use one matrix type (`slam::Matrix`,
`slam::Pose`) and one thread pool (`slam::execution_context`).
[integration/README.md](integration/README.md) covers the modes, the tests and the paper scope.

## Prerequisites

- Apple clang 21 (Command Line Tools), used with `-std=c++26`. C++26 here means what Apple
  clang 21.0.0 (`clang-2100.1.1.101`) and its libc++ 21 implement, which is part of the C++26
  draft: contracts, reflection, `std::simd` and `<linalg>` are missing. Other compilers have not
  been tested.
- CMake 3.25 or newer.
- OpenCV 4 with `core`, `imgproc` and `imgcodecs`; the OpenCV benchmark variants also need
  `features2d` and `calib3d`.
- Boost.Program_options and Python 3 with `numpy` and `matplotlib`, for the benchmarks only.

### Compilation

The working pipeline builds from the `integration/` entry point:

```sh
cmake -S integration -B build/integration -DCMAKE_BUILD_TYPE=Release \
  -DOpenCV_DIR=$HOME/.local/opencv-4.11.0/lib/cmake/opencv4
cmake --build build/integration -j 8
ctest --test-dir build/integration --output-on-failure
```

Leave out `-DOpenCV_DIR` if OpenCV is on the default search path. `./compile.sh` builds the root
project with the tracking tests and microbenchmarks; `./compile.sh -h` lists its options.

### Installation

On macOS:

```sh
xcode-select --install          # Apple clang 21
brew install cmake boost opencv
```

[bench/BENCHMARK.md](bench/BENCHMARK.md) describes the minimal OpenCV 4.11 build in
`~/.local/opencv-4.11.0` used for the measurements below.

### Usage

Run on a TUM RGB-D sequence (a directory with `rgb.txt`, `depth.txt` and the images):

```sh
build/integration/slam_rgbd data/rgbd_dataset_freiburg1_desk2 output/desk2 \
  --fx 517.3 --fy 516.5 --cx 318.6 --cy 255.3 --depth-scale 5000 --mode parallel
```

`--mode` is `serial`, `serial_simd` or `parallel`. The program writes `trajectory.txt` and
`keyframe_trajectory.txt` (TUM format, camera to world), `map.ply` (landmarks) and
`frames.csv` (status, counts and stage times per frame) to the output directory. Mapping alone
on the synthetic 360-frame sequence with known ground truth:

```sh
build/integration/slam_mapping_sequence output/synthetic --mode all
```

### API

Include directories: `src/our` and `src/our/mapping`. Link `slam_pipeline` for the whole system,
`slam_mapping` for mapping, or `slam_frontend` for features and tracking. The sections below
cover the public headers. These headers are internal and used only by the library sources, tests
and benchmarks: `*_internal.hpp`, `map.hpp`, `bundle_adjustment.hpp`, `loop_closing.hpp`,
`pose_graph.hpp`, `cholesky.hpp`, `execution.hpp`, `integration_adapters.hpp`,
`teammate_interfaces.hpp`, `parallel_extractor.hpp`, `kernels.hpp`, `compile_time.hpp` and
`simd_compat.hpp`.

Conventions: a pose is `slam::Pose {Mat3 R; Vec3 t}`, and `T_cw` maps world to camera. `K` is
`slam::Mat3{{fx, 0, cx, 0, fy, cy, 0, 0, 1}}`. `mode` is `slam::ExecutionMode::Serial` (the
default), `SerialSimd` or `Parallel`. Depth images are `CV_16UC1` with 5000 units per metre.

#### `rgbd_pipeline.hpp`, namespace `slam`

```cpp
slam::RgbdPipeline pipeline({.camera = {517.3, 516.5, 318.6, 255.3, 640, 480}, .mode = slam::ExecutionMode::Parallel});
const slam::PipelineResult result = pipeline.process(image, depth, timestamp);
slam::exportTrajectory(pipeline.map(), "trajectory.txt");
```

| Member | Arguments | Returns |
| --- | --- | --- |
| `RgbdPipeline(const PipelineConfig &config = {})` | see `PipelineConfig` below | throws `std::invalid_argument` for an invalid configuration |
| `PipelineResult process(const cv::Mat &image, const cv::Mat &depth, double timestamp)` | `image`: 8-bit gray, BGR or BGRA of the camera size; `depth`: registered to `image`; `timestamp`: seconds, strictly increasing | the frame's pose and statistics; throws `std::invalid_argument` for wrong input |
| `const Map &map() const` | | keyframes, landmarks and frame records |
| `const pipeline_threads_t &threads() const` | | threads per pool: `features`, `relocalization`, `mapping` |

`PipelineConfig`: `camera` (`CameraIntrinsics`: `fx`, `fy`, `cx`, `cy`, `width`, `height`, `bf`),
`mode`, `maxFeatures` (1000), `relocalizationCandidates` (5), `mapping` (`MapConfig`), and
`featureThreads`, `relocalizationThreads`, `threads` (mapping): pool sizes in `Parallel`,
caller included, where 0 divides the hardware threads equally.

`PipelineResult`: `initialized`, `tracked`, `relocalized`, `features`, `matches`, `inliers`,
`T_cw`, `mapping` (`MapUpdateResult`), `featureSeconds`, `trackingSeconds` (includes
`relocalizationSeconds`), `mappingSeconds`.

#### `map_pipeline.hpp`, namespace `slam`

| Function | Arguments | Returns |
| --- | --- | --- |
| `Map createMap(const CameraIntrinsics &camera, const MapConfig &config = {})` | `config`: keyframe, point creation, culling, bundle adjustment and loop closing parameters | empty map |
| `MapUpdateResult updateMap(Map &map, const Frame &frame, const TrackingResult &tracking, const execution_context &context)` | `frame`: `id`, `timestamp`, level-0 `keypoints`, `descriptors`, `depths` (≤ 0 for none); `tracking`: `ok`, `T_cw`, landmark id per keypoint or -1; `context`: one for the whole sequence | inserted keyframe, new, fused and culled points, `localBA`, `loop` |
| `bool exportTrajectory(const Map &map, const std::string &path)` | | every tracked frame, TUM format, camera to world; `false` if the file cannot be opened |
| `bool exportKeyframeTrajectory(const Map &map, const std::string &path)` | | active keyframes, same format |
| `bool exportMap(const Map &map, const std::string &path)` | | landmarks as an ASCII PLY point cloud |

#### `execution_context.hpp`, namespace `slam`

| Member | Arguments | Returns |
| --- | --- | --- |
| `execution_context(ExecutionMode mode)` | `Parallel` takes the hardware threads, at most 8 | |
| `execution_context(ExecutionMode mode, size_t threads)`, `(mode, threads, const char *name)` | `threads` counts the caller, more than 1 only in `Parallel`; `name`: profiler name of the workers, a string literal, "map worker" if omitted | throws `std::invalid_argument` for other thread counts |
| `void parallel_for(size_t count, size_t grain, F f) const` | `f(begin, end)` for chunks of `grain` indices of `[0, count)` | after all chunks; rethrows the exception of the first failed chunk |

#### `pose_estimation.hpp`, global namespace

| Function | Arguments | Returns |
| --- | --- | --- |
| `TrackResult trackFrame(frame, reference, referenceT_rw, matches, mapPoints, mapMatches, K, mode)` | `Frame {features, depth}`; `matches`: reference index to frame index; `mapPoints` (world) and `mapMatches` (frame index to point index), may be empty | `status` (`OK`, `LOST`), `T_cw`, verified `inlierMatches` |
| `TrackResult relocalizeFrame(frame, candidates, K, mode)` | `RelocalizationCandidate {keyframe, T_cw, matches}`, keyframe index to frame index | the candidate with the most inliers, or `LOST` |
| `optional<RansacResult> verifyLoopGeometry(current, candidate, matches, K, mode)` | `matches`: candidate index to current index | `T_ba` (candidate to current) and the inlier mask |
| `optional<RansacResult> estimatePoseRansac(pairs, mode, threshold = 0.03, maxIterations = 500, confidence = 0.99, seed = 42)` | `PointPair3D {a, b}`, `b = R a + t` | `T_ba`, `inliers`, `numInliers`; `nullopt` below 15 inliers |
| `optional<Pose> estimateRigidTransform(pairs)` | at least 3 pairs | Horn's closed form; `nullopt` if the rotation is ambiguous |
| `vector<double> computeAlignmentErrors(pairs, T_ba)` | | `norm(R a + t - b)` per pair |
| `vector<MapObservation> buildMapObservations(frame, mapPoints, mapMatches)` | | level-0 pixel and information `1.3^(-2 level)` per match |
| `optional<RefineResult> refinePose(observations, initialT_cw, K, mode, maxIterations = 10)` | `MapObservation {pointWorld, pixel, information}` | `T_cw`, `initialRms`, `finalRms` (pixels), `numInliers`; Levenberg-Marquardt with a Huber loss |
| `optional<double> readValidDepth(frame, cv::Point pixel)` | | metres; `nullopt` without depth or outside 0.1 to 8 m |
| `Vec3 backProject(Vec2 pixel, double depth, K)` | | camera point |
| `optional<Vec2> project(Vec3 pointCamera, K)` | | pixel; `nullopt` for Z ≤ 0 |
| `vector<Vec3> transformPoints(points, pose)` | | `R p + t` per point |
| `composePose(A, B)`, `inversePose(T)`, `::expSE3(xi)`, `::logSE3(T)` | `xi = (rho, phi)`, translation first | |

Call `::expSE3` and `::logSE3` with the global qualifier: `slam::expSE3` takes the same `Vec6` in
(omega, upsilon) order, and argument-dependent lookup finds both. Constants: `DEPTH_SCALE`,
`MIN_DEPTH`, `MAX_DEPTH`, `RANSAC_THRESHOLD`, `MIN_INLIERS`.

#### `feature_extractor.hpp` and `processor.hpp`, global namespace

| Function | Arguments | Returns |
| --- | --- | --- |
| `vector<ORB_Descriptor> extractFeatures(const cv::Mat &gray, const OrbParams &params = {})` | `gray`: `CV_8UC1` | `candidate {score, coords, level}` (pixels of that level), 256-bit `descriptor`, `orientation` in radians |
| `vector<ORB_Descriptor> extractFeatures(const cv::Mat &gray, int top_k)` | | the same with default parameters and this `top_k` |
| `orb_matches_t match_frames(features1, features2, bool angle_check = false)` | also `(features1, features2, MatchParams)` and `(gray1, gray2, angle_check)` | index in 1 to index in 2; ratio test both ways and mutual check |
| `orb_matches_t match_frame2map(frame, candidates, search_radius = 15, level_tolerance = 1, scale = 1.3, dist_thrs = 100, alpha = 0.9, angle_check = false)` | `MapCandidate {descriptor, predicted_x, predicted_y, predicted_level}` | frame index to candidate index |
| `double score_keyframe_similarity(a, b)` | | mutual matches divided by the smaller feature count |
| `int hamming_distance(d1, d2)` | | bits that differ |
| `pair<int, int> scale_coords(coords, double rescale = 1.3)` | | `round(coords * rescale)`; with `1.3^level` gives level-0 pixels |
| `cv::Mat prepare_image(path or cv::Mat)` | | `CV_8UC1` image |
| `cv::Mat load_image(const std::string &path, bool gray = true)` | | throws `std::runtime_error` if the file cannot be read |

`OrbParams`: `fast_threshold` (20), `fast_arc` (12), `levels` (8), `scale` (1.3), `top_k` (16000
corners before the grid filter), `grid_side` (8), `max_in_cell` (3), `harris_k`, `harris_radius`,
`blur_ksize`, `blur_sigma`, `use_simd` (true), `threads` (8, where 0 takes all hardware threads).
`use_simd` and `threads` change only the speed. Calls with the same `use_simd` and `threads`
share one pool and run one at a time.

#### `linalg.hpp` and `se3.hpp`, namespace `slam`

`Matrix<R, C>` stores `std::array<double, R * C> data` row by row and has `(r, c)` and `[i]` access, `+`,
`-`, `*` (matrix and scalar), `transpose()` and `identity()`. Aliases: `Vec2`, `Vec3`, `Vec6`,
`Mat3`, `Mat6`. Helpers: `makeVec3`, `dot`, `norm`, `cross`, `skew`, `transformPoint(T, p)`.
`Pose` is the identity by default. `solveCholesky(const DenseMatrix &A, span<const double> b,
context)` returns `std::expected<std::vector<double>, solve_error_t>`.
`symmetricEigen(A, values, vectors)` returns the eigenvalues in ascending order, with column `k`
of `vectors` for `values[k]`.

### Important!

- Mapping output in `parallel` mode is bit-identical to `serial` for any thread count. On desk2
  the trajectories of `serial_simd` and `parallel` differ from `serial` by up to 1e-7 m,
  because tracking uses its `std::simd` kernels in those modes.
- `src/our/simd_compat.hpp` supplies the part of `std::simd` that tracking uses, since libc++ 21
  has no `<simd>`. If the standard library has `<simd>`, the header uses it.
- `tests/pose_estimation_core_tests.cpp` and `bench/pose_estimation_bench.cpp` refer to headers
  that are not in the repository and are not built.

#pragma once
// bench/'s pose input format (run_benchmarks.py, record_pose_input.cpp): "fx fy cx cy", "N",
// N lines "ax ay az bx by bz" (3D-3D pairs), "M", M lines "X Y Z u v" (3D-2D observations, information 1).
#include "pose_estimation_internal.hpp"

#include <fstream>
#include <vector>

struct PoseInput {
	slam::Mat3 K;
	std::vector<PointPair3D> pairs;
	std::vector<MapObservation> observations;
};

// empty pairs if the file is missing or truncated
inline PoseInput readPoseInput(const char* path) {
	std::ifstream file(path);
	PoseInput in;
	double fx, fy, cx, cy;
	size_t n, m;
	if (!(file >> fx >> fy >> cx >> cy >> n)) return in;
	in.K = slam::Mat3{{fx, 0, cx, 0, fy, cy, 0, 0, 1}};
	in.pairs.resize(n);
	for (size_t i = 0; i < n; ++i) {
		PointPair3D& p = in.pairs[i];
		file >> p.a[0] >> p.a[1] >> p.a[2] >> p.b[0] >> p.b[1] >> p.b[2];
		p.idxA = p.idxB = i;
	}
	if (file >> m) {
		in.observations.resize(m);
		for (MapObservation& o : in.observations) file >> o.pointWorld[0] >> o.pointWorld[1] >> o.pointWorld[2] >> o.pixel[0] >> o.pixel[1];
	}
	if (!file) in.pairs.clear();
	return in;
}

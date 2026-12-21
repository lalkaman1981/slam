// Records one real frame pair A -> B in bench/'s pose input format (pose_input.hpp):
//   pairs = build3DCorrespondences(A, B); observations = the pairs' A points (world = camera A) seen in B.
// Run: bin/slam_record_pose_input RGB_A DEPTH_A RGB_B DEPTH_B OUT   (slam_rgbd's default calibration)
#include "pose_estimation_internal.hpp"

#include <cstdio>
#include <fstream>
#include <opencv2/imgcodecs.hpp>

static Frame readFrame(const char* rgb, const char* depth) {
	const cv::Mat gray = cv::imread(rgb, cv::IMREAD_GRAYSCALE);
	return {gray.empty() ? std::vector<ORB_Descriptor>{} : extractFeatures(gray), cv::imread(depth, cv::IMREAD_ANYDEPTH)};
}

int main(int argc, char** argv) {
	if (argc != 6) { std::printf("usage: %s RGB_A DEPTH_A RGB_B DEPTH_B OUT\n", argv[0]); return 1; }
	const Frame a = readFrame(argv[1], argv[2]), b = readFrame(argv[3], argv[4]);
	if (a.features.empty() || b.features.empty() || a.depth.type() != CV_16UC1 || b.depth.type() != CV_16UC1) {
		std::printf("cannot read the images\n");
		return 1;
	}
	const slam::Mat3 K{{525, 0, 319.5, 0, 525, 239.5, 0, 0, 1}};
	const auto pairs = build3DCorrespondences(a, b, match_frames(a.features, b.features), K);
	std::vector<slam::Vec3> mapPoints;
	orb_matches_t mapMatches;  // B feature -> map point
	for (const auto& p : pairs) {
		mapMatches[p.idxB] = mapPoints.size();
		mapPoints.push_back(p.a);
	}
	const auto observations = buildMapObservations(b, mapPoints, mapMatches);

	std::ofstream out(argv[5]);
	out.precision(17);
	out << K(0, 0) << ' ' << K(1, 1) << ' ' << K(0, 2) << ' ' << K(1, 2) << '\n' << pairs.size() << '\n';
	for (const auto& p : pairs) out << p.a[0] << ' ' << p.a[1] << ' ' << p.a[2] << ' ' << p.b[0] << ' ' << p.b[1] << ' ' << p.b[2] << '\n';
	out << observations.size() << '\n';
	for (const auto& o : observations)
		out << o.pointWorld[0] << ' ' << o.pointWorld[1] << ' ' << o.pointWorld[2] << ' ' << o.pixel[0] << ' ' << o.pixel[1] << '\n';
	std::printf("%zu features A, %zu features B, %zu pairs, %zu observations -> %s\n",
	            a.features.size(), b.features.size(), pairs.size(), observations.size(), argv[5]);
	return out ? 0 : 1;
}

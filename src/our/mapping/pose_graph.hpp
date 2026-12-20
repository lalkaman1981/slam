#pragma once

#include <map>
#include <vector>

#include "linalg.hpp"
#include "slam_types.hpp"

namespace slam {

// Essential Graph (ORB-SLAM Sec. VII-D); nodes are SE(3) because RGB-D fixes the scale to one.
enum class GraphEdgeType { Odometry, Covisibility, Loop };

struct GraphEdge {
    std::size_t from = 0; // node index i
    std::size_t to = 0;   // node index j
    Pose measurement;     // T_ij = T_iw * T_wj, measured when the graph is built
    GraphEdgeType type = GraphEdgeType::Odometry;
    Mat6 information = Mat6::identity();
};

struct PoseGraph {
    std::vector<int> keyframeIds;
    std::map<int, std::size_t> nodeIndex;
    std::vector<Pose> poses; // T_iw
    std::vector<bool> fixed;
    std::vector<GraphEdge> edges;
};

struct EdgeLinearization {
    Vec6 residual{};
    Mat6 jacobianFrom{};
    Mat6 jacobianTo{};
};

struct GraphSystem {
    DenseMatrix H;
    std::vector<double> b;
    std::vector<int> variableOfNode; // -1 for fixed nodes
    double chi2 = 0.0;
};

struct PoseGraphResult {
    double initialChi2 = 0.0;
    double finalChi2 = 0.0;
    int iterations = 0;
};

std::size_t addGraphNode(PoseGraph &graph, int keyframeId, const Pose &T_iw, bool fixed);
void addOdometryEdge(PoseGraph &graph, int a, int b, const Pose &relativePose);
void addCovisibilityEdge(PoseGraph &graph, int a, int b, const Pose &relativePose);
void addLoopEdge(PoseGraph &graph, int a, int b, const Pose &relativePose);

// e_ij = log_SE3(T_ij * T_jw * T_iw^-1), paper appendix.
Vec6 computeGraphResidual(const GraphEdge &edge, const std::vector<Pose> &poses);
// Numerical central differences w.r.t. left increments of both poses.
EdgeLinearization linearizeEdge(const GraphEdge &edge, const std::vector<Pose> &poses);
GraphSystem linearizePoseGraph(const PoseGraph &graph, const execution_context &context);
bool solveGraphIncrement(const GraphSystem &system, double lambda, std::vector<double> &delta,
                         const execution_context &context);
double poseGraphChi2(const PoseGraph &graph);
// Levenberg-Marquardt; fixed nodes (at least the first keyframe) are not moved.
PoseGraphResult optimizePoseGraph(PoseGraph &graph, int iterations, const execution_context &context);

} // namespace slam

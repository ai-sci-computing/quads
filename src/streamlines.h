/**
 * @file streamlines.h
 * @brief Per-face cross-field streamline tracer for interactive previews.
 *
 * Given per-vertex cross-field angles α, trace polylines that follow one
 * arm of the 4-fold cross field. Designed to run fast enough to re-trace
 * on every mouse hover during a singularity drag.
 *
 * Each face gets a constant representative direction (arm 0, derived from
 * α at corner 0 of the face), expressed in the face's in-plane 2D basis.
 * Tracing is 2D inside a face; on edge-cross, the direction is projected
 * into the neighbor face's plane and snapped to whichever of the four
 * cross arms best matches it. This handles the π/2 ambiguity in α without
 * needing a globally consistent lift.
 */
#pragma once

#include "mesh.h"
#include <array>
#include <vector>

/**
 * @brief Precomputed per-face local 2D frame.
 *
 * `e1` is along the halfedge `v0 → v1` (projected into the face plane and
 * normalized); `e2 = N × e1`. `V2` holds the three vertex positions in
 * this 2D frame (rows indexed by corner). `neighbor[c]` is the face
 * across the edge from corner `c` to corner `(c+1)%3`, or `-1` on the
 * boundary.
 */
struct FaceFrame {
    Vec3 origin;                    ///< = V.row(F(f, 0))
    Vec3 N;                         ///< unit face normal
    Vec3 e1, e2;                    ///< orthonormal basis in face plane
    Eigen::Matrix<double, 3, 2> V2; ///< rows c = 2D coords of F(f, c)
    std::array<int, 3> neighbor;    ///< neighbor across edge (c, c+1)
};

std::vector<FaceFrame> build_face_frames(const Mesh& mesh);

/**
 * @brief Per-face arm-0 direction (unit 3D vector, in face plane).
 *
 * Uses α at the face's corner 0 combined with θ(f, 0) to place arm 0
 * relative to e1. The result is constant within each face and must be
 * recomputed whenever α changes.
 */
std::vector<Vec3> compute_face_arm0(const Mesh& mesh,
                                     const Eigen::MatrixXd& theta,
                                     const std::vector<FaceFrame>& frames,
                                     const VecXd& alpha);

/**
 * @brief Pick ~`target_count` evenly spaced face indices as streamline seeds.
 */
std::vector<int> choose_streamline_seeds(int nF, int target_count);

/**
 * @brief Pick `target_count` random face indices from `candidate_faces`.
 *
 * Uses a caller-supplied RNG so the seed set is reproducible across
 * frames within one drag (pass the same RNG-seeded engine). If
 * `candidate_faces` is empty, behaves as random over all faces [0, nF).
 */
std::vector<int> choose_streamline_seeds_random(
    int nF, int target_count,
    const std::vector<int>& candidate_faces,
    unsigned rng_seed);

/**
 * @brief Polyline set in polyscope-compatible format.
 *
 * `nodes` is an Nx3 matrix of 3D points; `edges` is a list of integer
 * (i, j) pairs into the node list. Consecutive points in a streamline
 * are linked in `edges`; different streamlines are disjoint in `edges`.
 */
struct StreamlineSet {
    Eigen::MatrixXd nodes;
    std::vector<std::array<int, 2>> edges;
};

/**
 * @brief Trace streamlines from each seed face. For every seed, emits
 *        two polylines: one along the arm-0 family (forward + backward
 *        from the seed centroid) and one along the orthogonal arm-1
 *        family. This conveys both stripe directions of the cross field.
 */
StreamlineSet trace_streamlines(const Mesh& mesh,
                                 const std::vector<FaceFrame>& frames,
                                 const std::vector<Vec3>& face_arm0,
                                 const std::vector<int>& seed_faces,
                                 double step_size,
                                 int max_steps_per_direction);

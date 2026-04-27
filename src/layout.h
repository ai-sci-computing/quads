/**
 * @file layout.h
 * @brief Planar placement of the stripe-pattern parametrization.
 *
 * Each non-branch face is placed in (u, v) space at its
 * (α_psi, α_phi)/(2π) corners plus an integer offset, propagated by BFS
 * across shared edges so adjacent placements agree exactly. Each branch
 * face is fan-subdivided at its 12-gon centroid (walked on the 4-fold
 * cover): three sub-triangles, each a flat triangle with two base-vertex
 * corners and the centroid.
 *
 * Units: one unit in (u, v) = half a stripe period (= π in α). This
 * matches the polyscope checker visualization, so the integer lattice
 * in (u, v) lines up with the stripes visible on the surface.
 */
#pragma once

#include "mesh.h"
#include "stripe_pattern.h"

#include <array>

/// Flat triangle in (u, v) with its 3D correspondence.
struct PlacementTri {
    std::array<Eigen::Vector2d, 3> uv;   ///< planar
    std::array<Eigen::Vector3d, 3> xyz;  ///< 3D positions
    /// Mesh face this placement came from (non-branch *and* branch alike).
    /// -1 only for uninitialized placements.
    int base_face = -1;
    /// Mesh face id if this is a sub-triangle of a branch face; -1 otherwise.
    /// When >= 0, corner 2 = branch-face centroid (the singularity location).
    int branch_face = -1;
    /// For branch sub-triangles only: the base-face corner c such that
    /// sub-triangle corner 0 = mesh.F(branch_face, c), corner 1 = F(_, c+1).
    /// Determines that sub-triangle side 0→1 is the base-mesh edge
    /// (F[f,c], F[f,c+1]); sides 1→2 and 2→0 are internal radials. -1 for
    /// non-branch placements.
    int branch_corner = -1;
};

/**
 * @brief Place every non-branch face and every branch sub-triangle.
 *
 * Non-branch faces that can't be reached by BFS (disconnected after
 * removing branch faces) and branch faces that have no placed
 * non-branch neighbor to anchor against are skipped.
 *
 * @return One placement per non-branch face, three per branch face
 *         (fan around the 12-gon centroid).
 */
std::vector<PlacementTri> build_placement_triangles(
    const Mesh& mesh,
    const StripePatternResult& sp,
    const FaceTextureCoords& ftc,
    const VecXcd& psi,
    const VecXcd& phi,
    const OmegaOnCover& omega);

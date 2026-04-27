/**
 * @file quad_extract.h
 * @brief Integer-grid quad extraction from the planar parametrization.
 *
 * The planar layout lives in (u, v) where one unit = one stripe period.
 * Integer lattice points are quad-mesh vertices; unit-length lattice
 * edges are quad-mesh edges.
 *
 * Algorithm:
 *   1. For each placement triangle, enumerate integer (n_u, n_v) inside
 *      its planar image and barycentric-lift to 3D.
 *   2. Dedupe by (n_u, n_v) — the integer coords are the global identifier.
 *   3. Emit a quad for each unit cell whose four corners are all present.
 */
#pragma once

#include "layout.h"

struct QuadMesh {
    Eigen::MatrixXd V;                           ///< |V| × 3
    std::vector<std::array<int, 2>> E;           ///< grid edges
    std::vector<std::vector<int>>   F;           ///< polygon faces (mostly quads; n-gons near singularities)
};

QuadMesh extract_quads(const std::vector<PlacementTri>& tris,
                        bool use_branch_centroid_attractor = false);

/**
 * @brief Cleanup pass: drop non-quads and any quad vertex-incident to
 *        a branch placement triangle, then iteratively drop ear/floater
 *        quads (≥3 boundary edges) and reflex-corner quads (any vertex
 *        with k=1 incidence). Leaves the dropped regions as holes for
 *        the Steiner filler to close; smoothes the boundaries so the
 *        filler sees clean simple cycles.
 *
 * "Vertex-incident" to a branch triangle = at least one of the quad's
 * 3D vertices lies on or inside the triangle (3D coplanar + barycentric-
 * inside test with a small tolerance).
 */
void purify_quads(QuadMesh& q, const std::vector<PlacementTri>& plane_tris);

/**
 * @brief Steiner-point hole filler. For each open boundary cycle in
 *        `q.F`, the cycle vertices are kept fixed (no T-junctions on
 *        the boundary). Walker output is decomposed at pinch vertices
 *        into simple sub-cycles, then each sub-cycle is filled by
 *        one of three paths picked by hole size:
 *
 *        - Small (n_rings = 1): recursive shortest-diagonal split of
 *          the cycle polygon into quads — no Steiner vertices.
 *        - Medium (n_rings = 2): single centroid Steiner + fan.
 *        - Large (n_rings ≥ 3): concentric rings interpolated linearly
 *          from boundary toward centroid (`n_rings = ⌈max_radial /
 *          (max_edge_factor · avg_edge)⌉`), tiled with quads, and
 *          the innermost ring polygon split recursively.
 *
 *        Per-cycle parity is topologically locked: an odd-length cycle
 *        forces exactly one triangle in the fill. The triangle is
 *        placed at the most acute corner, not at the cycle centroid,
 *        so it doesn't dominate the eye.
 *
 *        Fill quads are emitted with reversed winding so each shared
 *        edge has opposite directed half-edges in the kept and fill
 *        quads — keeps the result manifold.
 *
 *        After all quads are emitted, the patch interior plus the
 *        cycle boundary (Steiner verts + their kept-mesh 1-ring) is
 *        tangentially smoothed with 10 iterations of a face-barycenter
 *        Laplacian.
 *
 *        If `mesh` is non-null, every Steiner point is projected to
 *        the closest point on `mesh` via an inline triangle BVH —
 *        used both for initial placement and for the smoothing step.
 */
void fill_holes_steiner(QuadMesh& q,
                         double max_edge_factor = 1.4,
                         const Mesh* mesh = nullptr);

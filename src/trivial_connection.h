/**
 * @file trivial_connection.h
 * @brief Trivial-connection representation of an n-direction field.
 *
 * A cross field u on L^n is stored as
 *
 *   - η per edge (real, in L^n angle-scale): the modification to the
 *     Levi-Civita transport that makes u parallel. Tree-integrating
 *     `n·α_j = n·α_i + n·ρ_e + η_e` reproduces u exactly (up to an
 *     overall phase seeded at one vertex). On the initial load,
 *     η_e = wrap_{(-π, π]}(arg(u_j) − arg(u_i) − n·ρ_e), i.e. the
 *     wrapped connection 1-form of u itself.
 *
 *   - k per face (int): the integer index of u at that face. Together
 *     with η, encodes the full field — holonomies on any homology
 *     generator are already baked into η, so no period / homology
 *     basis bookkeeping is needed for normal operation.
 *
 *   - alpha_ref: phase seed at vertex 0 for tree reconstruction. Only
 *     relevant when a concrete vector field is wanted back; the
 *     connection itself is phase-free.
 *
 * Modifications (dragging / placing singularities) change k → k_new.
 * The corresponding update to η is the minimum-Hodge-norm 1-form
 * η_diff whose per-face curl matches 2π·(k_new − k_old), found by
 * solving a face Poisson Δ₂ γ = 2π · k_diff with the barycentric-dual
 * face Laplacian, then reading η_diff_e = (γ_fL − γ_fR) / w_e.
 */
#pragma once

#include "mesh.h"
#include "solvers.h"
#include <vector>

/**
 * @brief An n-direction field stored as a flat connection with defects.
 */
struct TrivialConnection {
    VecXd eta;                   ///< |E|, real; L^n angle scale
    Eigen::VectorXi face_index;  ///< |F|, integer per-face index k_f
    double alpha_ref = 0.0;      ///< phase of α at vertex 0 (for reconstruction)
};

/**
 * @brief Turn a unit-modulus section u of L^n into a TrivialConnection.
 *
 * η_e  = wrap_{(-π, π]}(arg(u_j) − arg(u_i) − n·ρ_e)
 * k_f  = round((Σ_f η_e + n·Ω_f) / 2π)   (same as compute_field_index)
 * α_ref = arg(u_0) / n
 *
 * After this, `reconstruct_alpha(tc)` reproduces α = arg(u)/n to the
 * 2π/n cover ambiguity (u = exp(i·n·α) is reproduced exactly).
 */
TrivialConnection absorb_field(const Mesh& mesh, const VecXcd& u,
                                const VecXd& transport, int n);

/**
 * @brief Reconstruct per-vertex α by walking the primal spanning tree
 *        from vertex 0 (seeded at tc.alpha_ref) with step
 *          α_j = α_i + ρ_e + η_e / n.
 */
VecXd reconstruct_alpha(const Mesh& mesh, const VecXd& transport,
                         const TrivialConnection& tc, int n);

/**
 * @brief Minimum-Hodge-norm edge 1-form η_diff realizing a curvature
 *        change of 2π · k_diff per face.
 *
 * Solves Δ₂ γ = 2π · k_diff on faces (barycentric-dual face Laplacian;
 * kernel of constants is pinned at face 0). Then
 *   η_diff_e = (γ_fL − γ_fR) / w_e
 * on the canonical directed edge v0 → v1, with fL the face that has
 * this directed edge on its CCW boundary.
 *
 * Requires Σ k_diff = 0. Returns a zero vector if k_diff is all zero.
 */
VecXd compute_curvature_patch(const Mesh& mesh,
                               const Eigen::VectorXi& k_diff);

/**
 * @brief Prefactored face Laplacian for repeated curvature-patch solves.
 *
 * The face Laplacian `L` depends only on the mesh's edge weights, so we
 * can factorize it once and re-use the solver for many `k_diff` right-
 * hand sides. Used during interactive singularity drag (see `main.cpp`)
 * to avoid re-factorizing on every hover.
 */
struct FacePoissonSolver {
    SpMat L;
    SpdSolver solver;                      ///< non-copyable; factorizes `L`
    VecXd w;                               ///< barycentric Hodge edge weights
    std::vector<int> fL_per_edge;          ///< face on the canonical v0→v1 side, -1 if boundary
    std::vector<int> fR_per_edge;          ///< other side

    FacePoissonSolver() = default;
    explicit FacePoissonSolver(const Mesh& mesh);
};

/// Cached-solver version of `compute_curvature_patch`. See that function
/// for the mathematical setup.
VecXd solve_curvature_patch(const Mesh& mesh,
                             const FacePoissonSolver& fs,
                             const Eigen::VectorXi& k_diff);

/**
 * @brief Apply the patch: η ← η + compute_curvature_patch(k_new − tc.k),
 *        then re-absorb to canonicalize (wrap η per edge, re-derive k
 *        from the reconstructed field). After this, tc.eta has every
 *        entry in (−π, π], and tc.face_index is the actual realized
 *        singularity set — which may differ from `k_new` by a handful
 *        of faces when the requested move's η-patch combines with GO's
 *        η to exceed π on some edge near another singularity.
 */
void apply_face_index_change(const Mesh& mesh, const VecXd& transport,
                              TrivialConnection& tc,
                              const Eigen::VectorXi& k_new, int n);

// =============================================================================
// Homology tools — retained for future explicit period edits. The default
// load path does NOT use these anymore; η already bakes in holonomies.
// =============================================================================

struct DirectedEdge {
    int edge;
    int sign;
};

struct HomologyBasis {
    std::vector<int> tree_edges;
    std::vector<int> cotree_edges;
    std::vector<int> generator_edges;
    std::vector<std::vector<DirectedEdge>> cycles;
};

HomologyBasis tree_cotree_homology_basis(const Mesh& mesh);

double integrate_edge_form_along_cycle(
    const std::vector<DirectedEdge>& cycle, const VecXd& edge_form);

/**
 * @file cross_field.h
 * @brief Smooth n=4 cross field on a closed triangle mesh.
 *
 * Implements Algorithm 3 of Knöppel et al., "Globally Optimal Direction
 * Fields" (SIGGRAPH 2013): the smoothest section of the line bundle L^4
 * over the mesh, computed as the smallest generalized eigenvector of
 * the connection Laplacian against the mass matrix. The cross field is
 * stored as a complex coefficient u_v ∈ L^4 per vertex, with cross
 * angle α_v = arg(u_v) / 4 picking one of the four arms.
 *
 * Singularities are vertices where u vanishes; the per-singularity
 * index is computed from the 1-form ω of u (the angle defect plus
 * connection holonomy on each face).
 */
#pragma once

#include "mesh.h"

/// Smooth cross field on the input mesh, plus per-vertex singularity
/// information.
struct CrossFieldResult {
    /// Complex coefficient per vertex (L^4 representation: u^4
    /// rotates by 1 under a 90° rotation of the cross).
    VecXcd u;

    /// Direction angle per vertex (one of the 4 cross arms, picked as
    /// arg(u_v) / 4).
    VecXd angles;

    /// Vertex indices where u_v ≈ 0 — i.e. cross-field singularities.
    std::vector<int> singularities;

    /// Index of each singularity, multiplied by 4 (so a ±1/4 singularity
    /// shows as ±1). Aligned with `singularities`.
    std::vector<int> singularity_index;
};

/**
 * @brief Compute the smoothest cross field on `mesh`.
 *
 * Solves the n=4 generalized eigenproblem on the connection Laplacian
 * (Globally Optimal Direction Fields, Alg. 3, with curvature-alignment
 * energy `λ_e = 0` and source field `s = 0`):
 *
 *     (A − λ_e M) u = M q,
 *
 * where A is the L^4 connection Laplacian, M the mass matrix, and the
 * smallest eigenvalue gives the smoothest u. Returns u, the per-vertex
 * cross angle, and the singularity vertices and indices.
 */
CrossFieldResult compute_cross_field(const Mesh& mesh);

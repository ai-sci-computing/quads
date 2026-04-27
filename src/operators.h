/**
 * @file operators.h
 * @brief Discrete differential operators for n-direction fields on triangle meshes.
 *
 * Implements the operators from:
 * - Knöppel et al., "Globally Optimal Direction Fields" (SIGGRAPH 2013)
 * - Knöppel et al., "Stripe Patterns on Surfaces" (SIGGRAPH 2015)
 *
 * Key quantities:
 * - Rescaled vertex angles (intrinsic polar coordinates)
 * - Parallel transport angles between adjacent tangent spaces
 * - Gaussian curvature (angle defects)
 * - Hopf differential (principal curvature alignment for cross fields)
 * - Energy matrix A and mass matrix M for the n-field eigenvalue problem
 */
#pragma once

#include "mesh.h"

/**
 * @brief Compute rescaled intrinsic angles at each face corner.
 *
 * For each vertex, the angles of incident edges are rescaled so that
 * they sum to 2*pi (interior) or pi (boundary). This provides intrinsic
 * polar coordinates in each tangent space independent of the embedding.
 *
 * @param mesh The triangle mesh.
 * @return |F| x 3 matrix. Entry (f,c) is the rescaled cumulative angle
 *         of the outgoing edge from vertex F(f,c) to F(f,(c+1)%3),
 *         measured from vertex F(f,c)'s reference direction.
 *
 * @see Stripe Patterns paper, Section 3.1 and Algorithm 2.
 */
Eigen::MatrixXd compute_vertex_angles(const Mesh& mesh);

/**
 * @brief Compute parallel transport angles for each edge.
 *
 * The transport angle rho_ij encodes how to rotate the tangent reference
 * frame at vertex i to align with the frame at vertex j, using the
 * shared edge as a common direction.
 *
 * For an n-vector field, the transport coefficient is exp(i*n*rho_ij).
 *
 * @param mesh The triangle mesh.
 * @param theta Rescaled vertex angles from compute_vertex_angles().
 * @return Vector of size |E|. Entry e is rho for edge from E(e,0) to E(e,1).
 *
 * @see Globally Optimal Direction Fields, Equation 12.
 */
VecXd compute_transport_angles(const Mesh& mesh, const Eigen::MatrixXd& theta);

/**
 * @brief Barycentric-dual Hodge star on primal edges.
 *
 * For primal edge e between faces f_L, f_R with opposite vertices v_L, v_R:
 *
 *   w_e = (|v_L − M_e| + |v_R − M_e|) / (3·|e|),    M_e = midpoint of e
 *
 * This is |dual_e| / |e| for the barycentric dual (dual edge = centroid →
 * edge-midpoint → centroid, through the two triangles), and is always
 * strictly positive — unlike the circumcentric cot-weight Hodge, which
 * can go negative on obtuse triangles. For boundary edges (f_R missing),
 * only the interior half contributes.
 */
VecXd compute_barycentric_hodge_edge(const Mesh& mesh);

/**
 * @brief Per-face tangent-bundle curvature Ω_f.
 *
 * Computed directly from the rescaled interior angles of the triangle:
 *
 *   Ω_f = (Σ_c face_angles(f,c) · 2π / angle_sums(F(f,c))) − π.
 *
 * This is equivalent to (and a numerically clean replacement for)
 * wrap_{(-π,π]}(Σ ρ_signed around f), but has no branch ambiguity on
 * triangles with |Γ_f − π| > π (sharp cones). By construction
 * Σ_f Ω_f = 2π|V| − π|F| = 2π·χ (discrete Gauss-Bonnet, exactly).
 */
VecXd compute_face_curvatures(const Mesh& mesh);

/**
 * @brief Compute Gaussian curvature (angle defect) at each vertex.
 *
 * For interior vertices: K_v = 2*pi - sum_of_angles.
 * For boundary vertices: K_v = pi - sum_of_angles.
 *
 * By the discrete Gauss-Bonnet theorem, sum(K_v) = 2*pi*chi.
 *
 * @param mesh The triangle mesh.
 * @return Vector of size |V| with angle defects.
 */
VecXd compute_angle_defects(const Mesh& mesh);

/**
 * @brief Compute the Hopf differential Q as a 2-vector field.
 *
 * The Hopf differential is the trace-free part of the shape operator,
 * encoding principal curvature directions. It is naturally a 2-vector
 * field (section of L^2), computed from dihedral angles and edge
 * directions in the intrinsic 2-vector representation.
 *
 * For alignment with an n-direction field, raise to the (n/2)-th power:
 * - n=2 (line fields): use Q directly.
 * - n=4 (cross fields): use Q^2 (square each coefficient).
 *
 * @param mesh The triangle mesh.
 * @param theta Rescaled vertex angles.
 * @param transport Parallel transport angles.
 * @return Complex vector of size |V|, PL coefficients of Q in the
 *         2-vector representation.
 *
 * @see Globally Optimal Direction Fields, Appendix D.5.
 */
VecXcd compute_hopf_differential(const Mesh& mesh, const Eigen::MatrixXd& theta,
                                  const VecXd& transport);

/**
 * @brief Build the energy matrix A for n-direction fields.
 *
 * A is a |V| x |V| Hermitian positive-semidefinite matrix encoding
 * the Dirichlet energy of an n-vector field with parallel transport.
 *
 * For s=0 (Dirichlet energy), this is the cotan-Laplacian with
 * transport coefficients exp(i*n*rho_ij) on off-diagonal entries.
 *
 * @param mesh The triangle mesh.
 * @param transport Parallel transport angles.
 * @param n The symmetry order (4 for cross fields).
 * @param s Smoothness parameter: 0=Dirichlet, 1=holomorphic, -1=anti-holomorphic.
 * @return Hermitian sparse matrix of size |V| x |V|.
 *
 * @see Globally Optimal Direction Fields, Equations 15, 17-18.
 */
SpMatC build_energy_matrix(const Mesh& mesh, const VecXd& transport,
                            int n, double s);

/**
 * @brief Build the diagonal (lumped) mass matrix.
 *
 * M_ii = vertex_area[i] = (1/3) * sum of incident triangle areas.
 *
 * @param mesh The triangle mesh.
 * @return Diagonal sparse matrix of size |V| x |V|.
 */
SpMatC build_mass_matrix(const Mesh& mesh);

/**
 * @brief Per-face integer index of an n-direction field.
 *
 * Implements Eq. 19 of Globally Optimal Direction Fields (App. B):
 *
 *   u_j = e^{i·ω_ij} · r_ij · u_i,  ω_ij ∈ (-π, π],  r_ij = e^{i·n·ρ_ij}
 *   Ω_TM = wrap_{(-π,π]}(ρ_ij + ρ_jk + ρ_ki)    // on TM, not L^n
 *   index_face = (ω_ij + ω_jk + ω_ki + n·Ω_TM) / (2π)
 *
 * The transport curvature is computed on TM (as the wrapped sum of ρ's)
 * and scaled by n afterwards, to preserve 2π·k contributions that would
 * be lost by wrapping on L^n directly. Discrete Poincaré–Hopf guarantees
 *   Σ_faces index_face = 2·n·χ
 * on a closed surface. Values are real but should be very close to
 * integers — the residual is a useful sanity check.
 *
 * @param mesh The triangle mesh.
 * @param u Unit-norm section of L^n (one complex coefficient per vertex).
 * @param transport ρ_ij per edge.
 * @param n Symmetry order (4 for cross fields).
 * @return Vector of size |F| with the (unrounded) per-face index.
 */
VecXd compute_field_index(const Mesh& mesh, const VecXcd& u,
                           const VecXd& transport, int n);

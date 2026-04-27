/**
 * @file stripe_pattern.h
 * @brief Stripe pattern parametrization on the 4-fold cover of a cross field.
 *
 * Extends the stripe pattern method (Knöppel et al. 2015) from the double
 * cover (n=2 line fields) to the 4-fold branched cover (n=4 cross fields).
 * Conjugate symmetry under the deck transformation tau^2 reduces the cover
 * system to (psi, phi) in C^2 per base vertex.
 *
 * The 4-fold cover has 4 sheets per base vertex, corresponding to the 4 arms
 * of the cross. A function f on the cover with f o tau^2 = bar(f) is stored
 * as two complex numbers per base vertex:
 *   f(i_0) = psi_i,   f(i_2) = bar(psi_i)
 *   f(i_1) = phi_i,   f(i_3) = bar(phi_i)
 *
 * Edge coupling depends on the sheet shift k_ij in {0,1,2,3}:
 *   k_ij = round(2*(alpha_i + rho_ij - alpha_j) / pi) mod 4
 * where alpha is the cross field angle and rho is the basic transport.
 *
 * The stripe energy per base edge (summed over all 4 cover edges, using
 * conjugate symmetry) takes the form 2*w*(|T_1|^2 + |T_2|^2) where T_1,
 * T_2 depend on k_ij. See build_stripe_energy_matrix() for details.
 */
#pragma once

#include "mesh.h"
#include "cross_field.h"

/// Extract cross field angle alpha_i = arg(u_i)/4 at each vertex.
VecXd cross_field_angles(const CrossFieldResult& cf);

/**
 * @brief Compute Z_4 sheet shift k_ij in {0,1,2,3} for each base edge.
 *
 * Sheet k at i connects to sheet (k + k_ij) mod 4 at j.
 */
Eigen::VectorXi compute_sheet_shifts(const Mesh& mesh,
                                      const VecXd& transport,
                                      const VecXd& alpha);

/**
 * @brief Detect branch faces: those around which the directed sum of sheet
 *        shifts is nonzero mod 4. These correspond to singularities of the
 *        cross field. On the 4-fold cover a branch face opens up to a
 *        hexagonal boundary cycle. In the stripe energy, a branch face
 *        contributes nothing (its cotan weights to adjacent edges are zeroed).
 */
std::vector<bool> detect_branch_faces(const Mesh& mesh,
                                       const Eigen::VectorXi& k_shift);

/**
 * @brief Precomputed stripe 1-form ω on the 4-fold cover.
 *
 * Stored per halfedge × starting sheet ∈ {0, 1}. Sheets 2, 3 are recovered
 * by the τ² symmetry as the negation of sheets 0, 1 respectively.
 *
 * A halfedge is identified by `(face f, corner c)` with `c ∈ {0,1,2}`, going
 * from `F(f, c)` to `F(f, (c+1) % 3)`. `values(f, 2*c + s)` is the real-valued
 * ω on that directed edge with starting sheet `s`.
 *
 * ω on this struct is the canonical input to all downstream pipeline stages
 * (energy matrix, spinning form, textures). Modifying ω is done by writing
 * into `values` directly.
 */
struct OmegaOnCover {
    Eigen::MatrixXd values;  // |F| × 6 real-valued ω, indexed by [f, 2c + s]
};

/**
 * @brief Compute ω on the cover from the raw inputs (ν per vertex, α, θ,
 *        transport). The canonical "from scratch" assembly of ω, matching
 *        the formula used everywhere else in the pipeline:
 *
 *    ω_halfedge(v_a → v_b, s) = (1/2) · ℓ · [ ν_a cos(α_a + s·π/2 − θ_ab)
 *                                            − ν_b cos(α_b + s_next·π/2 − θ_ba) ]
 *
 * where `s_next = (s + k_ab) mod 4` is the sheet at `v_b`.
 */
OmegaOnCover compute_omega_on_cover(const Mesh& mesh,
                                     const Eigen::MatrixXd& theta,
                                     const VecXd& transport,
                                     const VecXd& alpha,
                                     const VecXd& nu,
                                     const Eigen::VectorXi& k_shift);

/// Accessor for the halfedge × starting-sheet value. `s ∈ {0,1,2,3}`.
inline double omega_halfedge(const OmegaOnCover& omega, int f, int c, int s) {
    int sp = s & 1;
    double v = omega.values(f, 2 * c + sp);
    return (s & 2) ? -v : v;  // τ² flips sign for sheets 2, 3
}

/**
 * @brief Hodge-project ω onto closed 1-forms on the 4-fold cover.
 *
 * Returns ω_new = ω − δβ where β solves the τ²-antisymmetric 2-form
 * Laplacian on the cover:
 *   (A W⁻¹ Aᵀ) u = −d ω,    β = area · u,    δβ = −W⁻¹ Aᵀ u.
 * Here A = d₁ is signed face-edge incidence on the cover, W = cotan weights
 * inherited from the base, and the τ²-antisymmetric restriction (β ≡ 0 on
 * branch hexagons, β(τ²·F) = −β(F) elsewhere) lets us store β as two reals
 * per non-branch base face.
 *
 * Result: `d ω_new = 0` on every non-branch face (to machine precision).
 * Topological curl lives in the branch hexagons.
 */
OmegaOnCover hodge_project_closed(const Mesh& mesh,
                                   const Eigen::VectorXi& k_shift,
                                   const OmegaOnCover& omega);

/**
 * @brief Coexact 1-form η that kills the stripe-pattern winding on every
 *        non-branch face.
 *
 * After solving the stripe eigenproblem, some non-branch faces end up
 * with per-face winding Σσ = 2π·n_ijk for nonzero n_ijk — the "rounding
 * tension" that breaks isoline matching across shared edges. On the
 * τ²-antisymmetric cover, n_ijk defects come in τ²-opposite pairs and
 * sum to zero, so a coexact correction η = δβ exists that cancels them
 * exactly.
 *
 * This function solves the same face-Laplacian that `hodge_project_closed`
 * uses, but with RHS = Σσ per non-branch face (per sheet s ∈ {0,1}).
 * Adding the returned η to σ during per-face α integration gives
 * Σ(σ+η) = 0 on every non-branch face. Branch faces retain their
 * topologically required winding.
 */
OmegaOnCover compute_stripe_defect_patch(const Mesh& mesh,
                                          const Eigen::VectorXi& k_shift,
                                          const OmegaOnCover& omega,
                                          const VecXcd& psi,
                                          const VecXcd& phi);

/**
 * @brief Integrate the defect 1-form η along a BFS spanning tree of
 *        the 4-fold cover to get γ per (vertex, sheet).
 *
 * Used alongside `compute_stripe_defect_patch` to update (ψ, φ)
 * consistently: if ψ_v ← ψ_v · e^{iγ(v,0)} and φ_v ← φ_v · e^{iγ(v,1)},
 * then arg(Y_new) = arg(Y) + γ at each cover vertex, so the stripe
 * phase α moves in lock-step with the σ correction. Sheets 2, 3 are
 * τ²-antisymmetric to 0, 1 (stored implicitly).
 *
 * @return |V|×2 matrix: column 0 = γ at (v, sheet 0), column 1 = γ at (v, sheet 1).
 */
Eigen::MatrixXd integrate_defect_gamma(const Mesh& mesh,
                                         const Eigen::VectorXi& k_shift,
                                         const OmegaOnCover& eta);

/**
 * @brief Assemble the stripe pattern energy matrix for the conjugate-symmetric
 *        system on the 4-fold cover.
 *
 * Variables per vertex: (Re psi, Im psi, Re phi, Im phi) — 4 real DOF.
 * Result is a 4|V| x 4|V| symmetric real matrix A such that
 *   x^T A x = sum over base edges of 2*w_ij*(|T_1|^2 + |T_2|^2)
 * where T_1, T_2 are the per-edge stripe residuals determined by k_ij and ω.
 */
SpMat build_stripe_energy_matrix(const Mesh& mesh,
                                  const Eigen::VectorXi& k_shift,
                                  const OmegaOnCover& omega);

/// Assemble the lumped mass matrix for the stripe pattern's real system.
/// B_ii = (1/3) of incident triangle areas, duplicated for psi and phi.
SpMat build_stripe_mass_matrix(const Mesh& mesh);

/**
 * @brief Result of the stripe pattern solve.
 */
struct StripePatternResult {
    /// Per-vertex texture coordinate (u, v) in R^2.
    /// u_tex[v] encodes the first stripe coordinate (alpha for one family),
    /// v_tex[v] encodes the second (for the orthogonal family).
    Eigen::MatrixXd texture_coords; // |V| x 2

    /// Raw complex solution (psi_i, phi_i) per vertex.
    VecXcd psi;  // |V| complex
    VecXcd phi;  // |V| complex

    /// Per-face flag: true if the face is a branch triangle (sheet shifts
    /// around it sum to non-zero mod 4). These correspond to singularities.
    std::vector<bool> branch_face; // |F|

    /// The 1-form ω on the cover used for this solve. Downstream consumers
    /// (textures, spinning forms, viz) should use this rather than recompute.
    OmegaOnCover omega;

    /// Sheet shifts per base edge, cached for downstream viz/integration.
    Eigen::VectorXi k_shift;
};

/**
 * @brief Per-stage wall-clock breakdown of compute_stripe_pattern, in ms.
 *        Filled in only if a non-null pointer is passed.
 */
struct StripeTiming {
    double omega_ms       = 0;  // sheet shifts + ω assembly
    double hodge_ms       = 0;  // hodge_project_closed (0 if disabled)
    double matrix_ms      = 0;  // build_stripe_energy_matrix + mass
    double factorize_ms   = 0;  // SimplicialLDLT::compute
    double iterate_ms     = 0;  // inverse power iteration loop
    int    iters_run      = 0;  // actual iterations executed
    double final_residual = 0;  // ‖Ax − λBx‖ / ‖A‖_F on exit
};

/**
 * @brief Solve the 4-fold cover stripe pattern for a given cross-field
 *        angle per vertex.
 *
 * @param mesh      Triangle mesh (closed, for now).
 * @param alpha     Cross-field angle per vertex (L^n representative:
 *                  `α_v = arg(u_v)/4` for a section u of L^4).
 * @param frequency Target stripe frequency nu (uniform; controls stripe spacing).
 * @param hodge_project  If true, replace ω with its Hodge projection onto
 *                       closed 1-forms before feeding the eigensolve.
 * @param initial_x If non-null and of size 4·|V|, used as the starting
 *                  vector for inverse iteration (otherwise random init).
 * @param max_iter  Maximum number of inverse iterations.
 * @param omega_add If non-null, an extra 1-form added to ω before the
 *                  eigensolve — used for defect-patch updates.
 * @param timing    If non-null, filled with per-stage wall times.
 * @param tol       Convergence tolerance: stop when the eigenpair
 *                  residual `‖A x − λ B x‖ / ‖A‖_F` drops below `tol`.
 * @return Stripe pattern result with texture coordinates.
 */
StripePatternResult compute_stripe_pattern(const Mesh& mesh,
                                            const VecXd& alpha,
                                            double frequency,
                                            bool hodge_project = false,
                                            const VecXd* initial_x = nullptr,
                                            int max_iter = 30,
                                            const OmegaOnCover* omega_add = nullptr,
                                            StripeTiming* timing = nullptr,
                                            double tol = 1e-5);

/**
 * @brief Per-face sums of the two spinning forms around triangle boundaries.
 *
 * For each non-branch base triangle, traverse its three directed edges
 * (F[f,0]→F[f,1]→F[f,2]→F[f,0]) starting on a chosen sheet s0 at vertex
 * F[f,0], and accumulate per-edge
 *
 *   σ_ab = ω_ab − arg(e^{iω_ab} · Y_va_sheet / Y_vb_sheet)
 *
 * where:
 *   Y_v_sheet ∈ {ψ_v, φ_v, ψ̄_v, φ̄_v} for sheet ∈ {0, 1, 2, 3}
 *   ω_ab = omega_halfedge(ω, f, c, s)
 *   sheet at vb = (sheet at va + directed_k_shift) mod 4
 *
 * Because arg(·) wraps the complex quotient while ω stays unwrapped, the
 * sum over a closed loop (non-branch triangle) lies in 2π·ℤ by
 * construction. Deviations from integers detect bugs in the k_ij table
 * couplings or the solved (ψ, φ).
 *
 * Branch triangles (sheet doesn't close after three edges) are marked
 * NaN — their correct treatment needs the hexagon sub-triangulation.
 *
 * @return (sum_psi, sum_phi): two vectors of size |F| holding the
 *         spinning-form sums for s0=0 (ψ-family) and s0=1 (φ-family).
 */
struct SpinningFormSums {
    VecXd sum_psi;  // spinning form starting on sheet 0 (ψ-family), per face
    VecXd sum_phi;  // starting on sheet 1 (φ-family), per face
};

SpinningFormSums compute_spinning_form_sums(
    const Mesh& mesh,
    const Eigen::VectorXi& k_shift,
    const OmegaOnCover& omega,
    const VecXcd& psi,
    const VecXcd& phi);

/**
 * @brief Per-face, per-corner texture-coordinate angles (α).
 *
 * For each non-branch triangle, accumulate the spinning form around its
 * boundary to get three corner α values, once starting on sheet 0 (ψ-family)
 * and once on sheet 1 (φ-family). These are the paper's α^{jk}_i, α^{ki}_j,
 * α^{ij}_k values (Alg. 7). Adjacent triangles produce values at shared
 * vertices that differ by 2π·ℤ, so cos(α) is globally continuous.
 *
 * Branch faces: all three corners set to NaN.
 *
 * @return Two |F|×3 matrices: rows are faces, columns are corners.
 */
struct FaceTextureCoords {
    Eigen::MatrixXd alpha_psi;   // |F| × 3
    Eigen::MatrixXd alpha_phi;   // |F| × 3
    Eigen::VectorXi index_psi;   // |F|, winding number n_ijk
    Eigen::VectorXi index_phi;   // |F|
};

FaceTextureCoords compute_per_face_texture_coords(
    const Mesh& mesh,
    const Eigen::VectorXi& k_shift,
    const OmegaOnCover& omega,
    const VecXcd& psi,
    const VecXcd& phi,
    const OmegaOnCover* eta = nullptr);


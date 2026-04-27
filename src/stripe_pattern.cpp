/**
 * @file stripe_pattern.cpp
 * @brief Implementation of the 4-fold cover stripe pattern.
 *
 * Pipeline stages all consume a precomputed `OmegaOnCover` rather than
 * recomputing ω from (α, ν, θ, ρ) at every call. Canonical construction of
 * ω from the field/frequency is `compute_omega_on_cover`; after that the
 * 1-form is the stable interface across the energy matrix, spinning form,
 * and texture routines.
 */
#include "stripe_pattern.h"
#include "operators.h"
#include <cmath>
#include <chrono>
#include <functional>
#include <iostream>

#include "solvers.h"
#include <queue>

VecXd cross_field_angles(const CrossFieldResult& cf) {
    int nV = (int)cf.u.size();
    VecXd alpha(nV);
    for (int v = 0; v < nV; v++)
        alpha[v] = std::arg(cf.u[v]) / 4.0;
    return alpha;
}

Eigen::VectorXi compute_sheet_shifts(const Mesh& mesh,
                                      const VecXd& transport,
                                      const VecXd& alpha) {
    Eigen::VectorXi k_shift(mesh.nE);
    for (int ei = 0; ei < mesh.nE; ei++) {
        int i = mesh.edges[ei].v0;
        int j = mesh.edges[ei].v1;
        double d = alpha[i] + transport[ei] - alpha[j];
        double k = d * 2.0 / M_PI;
        int ki = (int)std::round(k);
        ki = ((ki % 4) + 4) % 4;
        k_shift[ei] = ki;
    }
    return k_shift;
}

std::vector<bool> detect_branch_faces(const Mesh& mesh,
                                       const Eigen::VectorXi& k_shift) {
    std::vector<bool> is_branch(mesh.nF, false);
    for (int f = 0; f < mesh.nF; f++) {
        int sum = 0;
        for (int c = 0; c < 3; c++) {
            int va = mesh.F(f, c);
            int vb = mesh.F(f, (c + 1) % 3);
            for (auto& [nb, ei] : mesh.adj[va]) {
                if (nb == vb) {
                    int k = k_shift[ei];
                    sum += (mesh.edges[ei].v0 == va) ? k : -k;
                    break;
                }
            }
        }
        int mod = ((sum % 4) + 4) % 4;
        is_branch[f] = (mod != 0);
    }
    return is_branch;
}

OmegaOnCover compute_omega_on_cover(const Mesh& mesh,
                                     const Eigen::MatrixXd& theta,
                                     const VecXd& transport,
                                     const VecXd& alpha,
                                     const VecXd& nu,
                                     const Eigen::VectorXi& k_shift) {
    (void)transport;  // k_shift already encodes the transport-based sheet coupling
    OmegaOnCover out;
    out.values = Eigen::MatrixXd::Zero(mesh.nF, 6);

    auto hedge_angle = [&](int f, int c_src, int c_tgt) -> double {
        int v = mesh.F(f, c_src);
        double scale = 2.0 * M_PI / mesh.angle_sums[v];
        if (c_tgt == (c_src + 1) % 3) return theta(f, c_src);
        else return theta(f, c_src) + mesh.face_angles(f, c_src) * scale;
    };

    for (int f = 0; f < mesh.nF; f++) {
        for (int c = 0; c < 3; c++) {
            int cn = (c + 1) % 3;
            int va = mesh.F(f, c);
            int vb = mesh.F(f, cn);

            int ei = -1;
            for (auto& [nb, eidx] : mesh.adj[va])
                if (nb == vb) { ei = eidx; break; }
            if (ei < 0) continue;
            int k_fwd = k_shift[ei];
            int k_ab = (mesh.edges[ei].v0 == va) ? k_fwd : ((4 - k_fwd) % 4);

            double theta_ab = hedge_angle(f, c,  cn);
            double theta_ba = hedge_angle(f, cn, c);
            double ell = (mesh.V.row(va) - mesh.V.row(vb)).norm();

            for (int s = 0; s < 2; s++) {
                int s_next = ((s + k_ab) % 4 + 4) % 4;
                double a_va = 0.5 * ell * nu[va]
                              * std::cos(alpha[va] + s      * M_PI_2 - theta_ab);
                double a_vb = 0.5 * ell * nu[vb]
                              * std::cos(alpha[vb] + s_next * M_PI_2 - theta_ba);
                out.values(f, 2 * c + s) = a_va - a_vb;
            }
        }
    }
    return out;
}

// ===========================================================================
// Hodge projection of ω onto closed 1-forms (direct-modification path).
// ===========================================================================

namespace {

// For each face corner, find corner of vertex in neighboring face helper.
int corner_of(const Mesh& mesh, int f, int v) {
    for (int c = 0; c < 3; c++) if (mesh.F(f, c) == v) return c;
    return -1;
}

// accum_k[f, c] = Σ directed k_shift from corner 0 to corner c in face f's
// CCW walk. accum_k(f, 0) = 0 by convention.
Eigen::MatrixXi compute_accum_k(const Mesh& mesh,
                                  const Eigen::VectorXi& k_shift) {
    Eigen::MatrixXi A = Eigen::MatrixXi::Zero(mesh.nF, 3);
    for (int f = 0; f < mesh.nF; f++) {
        int cur = 0;
        for (int c = 0; c < 2; c++) {
            int va = mesh.F(f, c);
            int vb = mesh.F(f, c + 1);
            int ei = -1;
            for (auto& [nb, eidx] : mesh.adj[va])
                if (nb == vb) { ei = eidx; break; }
            if (ei < 0) { A(f, c + 1) = cur; continue; }
            int k_fwd = k_shift[ei];
            int k_dir = (mesh.edges[ei].v0 == va) ? k_fwd : ((4 - k_fwd) % 4);
            cur += k_dir;
            A(f, c + 1) = cur;
        }
    }
    return A;
}

} // anonymous namespace

OmegaOnCover hodge_project_closed(const Mesh& mesh,
                                   const Eigen::VectorXi& k_shift,
                                   const OmegaOnCover& omega) {
    auto is_branch = detect_branch_faces(mesh, k_shift);
    auto accum_k = compute_accum_k(mesh, k_shift);

    // Use the barycentric (dual-over-primal length) Hodge star on edges.
    // Cotan weights can vanish or flip sign on right-angled / obtuse
    // triangles — common on structured tori — which makes 1/cotan_w
    // explode and the M = A W⁻¹ Aᵀ matrix unusable. The barycentric
    // weight is always positive and well-scaled, so W⁻¹ is benign. This
    // matches the weight used by `trivial_connection.cpp`'s face
    // Poisson solver.
    VecXd w_edge = compute_barycentric_hodge_edge(mesh);

    // Contiguous index for non-branch faces.
    std::vector<int> nb_idx(mesh.nF, -1);
    int num_nb = 0;
    for (int f = 0; f < mesh.nF; f++)
        if (!is_branch[f]) nb_idx[f] = num_nb++;
    const int N = 2 * num_nb;

    // --- Assemble M = A W⁻¹ Aᵀ  (τ²-antisym 2-form Laplacian on faces) ---
    std::vector<Triplet> M_trips;
    M_trips.reserve(mesh.nE * 8);
    for (int ei = 0; ei < mesh.nE; ei++) {
        auto& ed = mesh.edges[ei];
        if (ed.f0 < 0 || ed.f1 < 0) continue;

        int c_va_f0 = corner_of(mesh, ed.f0, ed.v0);
        int c_va_f1 = corner_of(mesh, ed.f1, ed.v0);
        if (c_va_f0 < 0 || c_va_f1 < 0) continue;
        int acc_f0 = accum_k(ed.f0, c_va_f0);
        int acc_f1 = accum_k(ed.f1, c_va_f1);

        double edge_w = w_edge[ei];
        if (edge_w < 1e-30) continue;
        double inv_c = 1.0 / edge_w;

        bool nb0 = !is_branch[ed.f0];
        bool nb1 = !is_branch[ed.f1];

        for (int a = 0; a < 2; a++) {
            int s_va  = ((a + acc_f0) % 4 + 4) % 4;
            int s0_f1 = ((s_va - acc_f1) % 4 + 4) % 4;
            int b_r   = s0_f1 % 2;
            double sign_f1 = (s0_f1 < 2) ? +1.0 : -1.0;

            if (nb0) {
                int row = 2 * nb_idx[ed.f0] + a;
                M_trips.push_back({row, row, inv_c});
                if (nb1) {
                    int col = 2 * nb_idx[ed.f1] + b_r;
                    M_trips.push_back({row, col, -sign_f1 * inv_c});
                    M_trips.push_back({col, row, -sign_f1 * inv_c});
                }
            }
            if (nb1) {
                int col = 2 * nb_idx[ed.f1] + b_r;
                M_trips.push_back({col, col, inv_c});
            }
        }
    }

    SpMat M(N, N);
    M.setFromTriplets(M_trips.begin(), M_trips.end());

    // --- RHS: b = -d ω restricted to non-branch faces ---
    VecXd b = VecXd::Zero(N);
    for (int f = 0; f < mesh.nF; f++) {
        if (is_branch[f]) continue;
        int row_base = 2 * nb_idx[f];
        for (int a = 0; a < 2; a++) {
            double sum = 0;
            int s = a;
            for (int c = 0; c < 3; c++) {
                sum += omega_halfedge(omega, f, c, s);
                int va = mesh.F(f, c);
                int vb = mesh.F(f, (c + 1) % 3);
                int ei = -1;
                for (auto& [nb, eidx] : mesh.adj[va])
                    if (nb == vb) { ei = eidx; break; }
                int k_fwd = k_shift[ei];
                int k_dir = (mesh.edges[ei].v0 == va) ? k_fwd : ((4 - k_fwd) % 4);
                s = ((s + k_dir) % 4 + 4) % 4;
            }
            b[row_base + a] = -sum;
        }
    }

    // --- Solve M u = b (small diagonal regularization for PSD safety) ---
    double trace = 0;
    for (int k = 0; k < M.outerSize(); k++)
        for (SpMat::InnerIterator it(M, k); it; ++it)
            if (it.row() == it.col()) trace += std::abs(it.value());
    double reg = 1e-12 * trace / std::max(N, 1);
    SpMat M_reg = M;
    for (int i = 0; i < N; i++) M_reg.coeffRef(i, i) += reg;

    // Per-family sum of b — should be ~0 if b is in range of M
    // (i.e., orthogonal to the τ²-antisym constant kernel directions).
    double sum_b_psi = 0, sum_b_phi = 0;
    for (int f = 0; f < mesh.nF; f++) {
        if (is_branch[f]) continue;
        sum_b_psi += b[2 * nb_idx[f] + 0];
        sum_b_phi += b[2 * nb_idx[f] + 1];
    }
    std::cout << "[hodge_project] M trace = " << trace
              << "   Σb(ψ)=" << sum_b_psi
              << "   Σb(φ)=" << sum_b_phi << "\n";

    SpdSolver solver;
    solver.compute(M_reg);
    if (solver.info() != Eigen::Success) {
        std::cerr << "hodge_project_closed: factorization failed\n";
        return omega;
    }
    VecXd u = solver.solve(b);
    VecXd Mu_minus_b = M * u - b;
    std::cout << "[hodge_project] solve: ||b|| = " << b.norm()
              << "   ||u|| = " << u.norm()
              << "   ||Mu−b||/||b|| = "
              << (b.norm() > 0 ? Mu_minus_b.norm() / b.norm() : 0.0) << "\n";

    // --- Compute ω_new = ω - δβ per halfedge × sheet ∈ {0, 1} ---
    // δβ(halfedge) = -(1/cotan_w) * (u_here - u_other)
    // with cover-face u lookup via τ²-antisymmetric storage.
    OmegaOnCover omega_new = omega;

    for (int f = 0; f < mesh.nF; f++) {
        for (int c = 0; c < 3; c++) {
            int va = mesh.F(f, c);
            int vb = mesh.F(f, (c + 1) % 3);
            int ei = -1;
            for (auto& [nb, eidx] : mesh.adj[va])
                if (nb == vb) { ei = eidx; break; }
            if (ei < 0) continue;
            auto& ed = mesh.edges[ei];

            // Find opposite face f'.
            int fp = (ed.f0 == f) ? ed.f1 : ed.f0;

            double edge_w = w_edge[ei];
            if (edge_w < 1e-30) continue;
            double inv_c = 1.0 / edge_w;

            int acc_f_at_c = accum_k(f, c);

            // Opposite-face corner of va (if fp valid & non-branch).
            int c_va_fp = (fp >= 0) ? corner_of(mesh, fp, va) : -1;
            int acc_fp_at_va = (c_va_fp >= 0) ? accum_k(fp, c_va_fp) : 0;

            for (int s = 0; s < 2; s++) {
                // This face's cover face s_0.
                int s0_f = ((s - acc_f_at_c) % 4 + 4) % 4;
                double u_f = 0;
                if (!is_branch[f]) {
                    double sign_f = (s0_f < 2) ? +1.0 : -1.0;
                    u_f = sign_f * u[2 * nb_idx[f] + (s0_f % 2)];
                }

                double u_fp = 0;
                if (fp >= 0 && !is_branch[fp] && c_va_fp >= 0) {
                    int s0_fp = ((s - acc_fp_at_va) % 4 + 4) % 4;
                    double sign_fp = (s0_fp < 2) ? +1.0 : -1.0;
                    u_fp = sign_fp * u[2 * nb_idx[fp] + (s0_fp % 2)];
                }

                double dbeta = -inv_c * (u_f - u_fp);
                omega_new.values(f, 2 * c + s) -= dbeta;
            }
        }
    }

    // Diagnostic: ||dω|| before vs. after on non-branch faces.
    auto dω_norm = [&](const OmegaOnCover& om) {
        double s2 = 0;
        int count = 0;
        for (int f = 0; f < mesh.nF; f++) {
            if (is_branch[f]) continue;
            for (int a = 0; a < 2; a++) {
                double sum = 0;
                int s = a;
                for (int c = 0; c < 3; c++) {
                    sum += omega_halfedge(om, f, c, s);
                    int va = mesh.F(f, c), vb = mesh.F(f, (c + 1) % 3);
                    int ei = -1;
                    for (auto& [nb, eidx] : mesh.adj[va])
                        if (nb == vb) { ei = eidx; break; }
                    int k_fwd = k_shift[ei];
                    int k_dir = (mesh.edges[ei].v0 == va)
                                ? k_fwd : ((4 - k_fwd) % 4);
                    s = ((s + k_dir) % 4 + 4) % 4;
                }
                s2 += sum * sum;
                count++;
            }
        }
        return std::pair<double, int>{std::sqrt(s2), count};
    };
    auto [d_before, n_faces] = dω_norm(omega);
    auto [d_after, n_faces2] = dω_norm(omega_new);
    std::cout << "[hodge_project] ||dω|| " << d_before
              << " → " << d_after
              << "  (over " << n_faces << " (face,sheet)s; N=" << N
              << ", num_nb=" << num_nb << ")\n";

    return omega_new;
}

OmegaOnCover compute_stripe_defect_patch(const Mesh& mesh,
                                          const Eigen::VectorXi& k_shift,
                                          const OmegaOnCover& omega,
                                          const VecXcd& psi,
                                          const VecXcd& phi) {
    auto is_branch = detect_branch_faces(mesh, k_shift);
    auto accum_k = compute_accum_k(mesh, k_shift);
    auto sf = compute_spinning_form_sums(mesh, k_shift, omega, psi, phi);
    const double TWO_PI = 2.0 * M_PI;

    OmegaOnCover eta;
    eta.values = Eigen::MatrixXd::Zero(mesh.nF, 6);

    // --------------------------------------------------------------------
    // Build η as a τ²-antisymmetric integer 1-cochain by routing the
    // rounded stripe-defect integers n_{f,s} = round(Σσ/2π) along dual
    // paths from each singular cover face to a root branch face.
    //
    // Representation of the cover stays on the base mesh: the "cover"
    // is implicit via sheet indices s ∈ {0,1,2,3}, with sheets 2, 3
    // stored as τ²-antisymmetric extensions of 0, 1 in eta.values.
    //
    // dual BFS: nodes (base face, sheet), roots = (branch face, any s);
    //   edges = base-edge adjacency with sheet shifted by k_dir.
    //
    // Path integration: each singular (f, s ∈ {0,1}) with nonzero n_int
    // walks its parent chain back to a branch face, adding -2π·n_int to
    // η on each crossed halfedge. The outgoing halfedge of the child
    // face (at corner c_in_me, starting vertex = shared vertex v_b with
    // parent) is the one we write to — its +η contribution to dη(child)
    // telescopes with the subsequent step's -η (via the τ²-antisymmetric
    // opposite halfedge in the next face up), leaving a clean -2π·n_int
    // at the source singular face and 0 at intermediate non-branch
    // faces. The τ²-partner path at sheets {2,3} is handled implicitly
    // by the sign convention in storage, so we only iterate s ∈ {0,1}.
    //
    // Because η is an integer cochain (times 2π), its period along any
    // integer 1-cycle is in 2π·ℤ by construction.
    // --------------------------------------------------------------------

    // Pick a sink face to absorb the net routed charge. Prefer a branch
    // face (its N-gon ∮η = 0 by τ²-antisymmetry handles any incoming
    // flux); otherwise fall back to a non-singular non-branch face
    // (requires n = 0 at both sheets so target dη = 0 is consistent with
    // "no routing out of the sink").
    int f_root = -1;
    bool root_is_branch = false;
    for (int f = 0; f < mesh.nF; f++) if (is_branch[f]) {
        f_root = f; root_is_branch = true; break;
    }
    if (f_root < 0) {
        for (int f = 0; f < mesh.nF; f++) {
            if (is_branch[f]) continue;
            int n0 = (int)std::round(sf.sum_psi[f] / TWO_PI);
            int n1 = (int)std::round(sf.sum_phi[f] / TWO_PI);
            if (n0 == 0 && n1 == 0) { f_root = f; break; }
        }
    }
    if (f_root < 0) {
        std::cout << "[kill_defects] no sink available; skipping\n";
        return eta;
    }
    if (!root_is_branch) {
        std::cout << "[kill_defects] no branches; using non-branch face "
                  << f_root << " as sink\n";
    }

    struct Parent {
        int pf;      // parent base face, −1 if (this) is a root
        int ps;      // parent sheet
        int c_in_me; // corner in THIS (child) face where v_b sits; the
                     // halfedge at this corner goes from the shared
                     // vertex v_b into the child's interior — modifying
                     // it adds a +η contribution to dη(child)
    };
    std::vector<std::array<Parent, 4>> par(mesh.nF);
    std::vector<std::array<bool, 4>> seen(mesh.nF);
    for (int f = 0; f < mesh.nF; f++)
        for (int s = 0; s < 4; s++) {
            par[f][s] = {-1, -1, -1};
            seen[f][s] = false;
        }

    std::queue<std::pair<int, int>> bq;
    if (root_is_branch) {
        for (int f = 0; f < mesh.nF; f++) {
            if (!is_branch[f]) continue;
            for (int s = 0; s < 4; s++) {
                seen[f][s] = true;
                bq.push({f, s});
            }
        }
    } else {
        for (int s = 0; s < 4; s++) {
            seen[f_root][s] = true;
            bq.push({f_root, s});
        }
    }

    while (!bq.empty()) {
        auto [f, s] = bq.front(); bq.pop();
        for (int c = 0; c < 3; c++) {
            int va = mesh.F(f, c), vb = mesh.F(f, (c + 1) % 3);
            int ei = -1;
            for (auto& [nb, idx] : mesh.adj[va])
                if (nb == vb) { ei = idx; break; }
            if (ei < 0) continue;
            auto& ed = mesh.edges[ei];
            int fp = (ed.f0 == f) ? ed.f1 : ed.f0;
            if (fp < 0) continue;
            if (is_branch[fp]) continue;  // already root-visited

            int c_vb_fp = corner_of(mesh, fp, vb);
            if (c_vb_fp < 0) continue;

            int k_fwd = k_shift[ei];
            int k_dir = (ed.v0 == va) ? k_fwd : ((4 - k_fwd) % 4);
            int s_va = ((s + accum_k(f, c)) % 4 + 4) % 4;
            int s_vb = (s_va + k_dir) % 4;
            int s_fp = ((s_vb - accum_k(fp, c_vb_fp)) % 4 + 4) % 4;

            if (seen[fp][s_fp]) continue;
            seen[fp][s_fp] = true;
            par[fp][s_fp] = {f, s, c_vb_fp};
            bq.push({fp, s_fp});
        }
    }

    int n_b_nonzero = 0, n_pathed = 0, n_skipped = 0;
    for (int f_src = 0; f_src < mesh.nF; f_src++) {
        if (is_branch[f_src]) continue;
        for (int s_src = 0; s_src < 2; s_src++) {
            double sigma = (s_src == 0) ? sf.sum_psi[f_src]
                                         : sf.sum_phi[f_src];
            int n_int = (int)std::round(sigma / TWO_PI);
            if (n_int == 0) continue;
            n_b_nonzero++;

            if (!seen[f_src][s_src] || par[f_src][s_src].pf < 0) {
                n_skipped++;
                continue;
            }
            n_pathed++;

            double amount = -TWO_PI * (double)n_int;
            int cf = f_src, cs = s_src;
            while (par[cf][cs].pf != -1) {
                Parent p = par[cf][cs];
                int c_me = p.c_in_me;
                // Child's halfedge at c_me goes v_b → v_a (into child
                // interior, *away from* parent). Add +amount so
                // dη(child) gets +amount from this halfedge.
                int s_at_vb = ((cs + accum_k(cf, c_me)) % 4 + 4) % 4;
                {
                    int sp = s_at_vb & 1;
                    double sign = (s_at_vb < 2) ? +1.0 : -1.0;
                    eta.values(cf, 2 * c_me + sp) += sign * amount;
                }
                // Parent's halfedge goes v_a → v_b (the opposite
                // direction across the same shared edge). For η to be a
                // consistent 1-cochain, that halfedge's stored value
                // must pick up −amount. Without this, dη(parent) is
                // left short by +amount — invisible to cycle-period
                // sums (every edge visited once) but visible to per-
                // face dη, which is computed from the parent face's
                // own halfedges only.
                int v_a = mesh.F(cf, (c_me + 1) % 3);
                int c_va_pf = corner_of(mesh, p.pf, v_a);
                if (c_va_pf >= 0) {
                    int s_at_va_pf = ((p.ps + accum_k(p.pf, c_va_pf))
                                      % 4 + 4) % 4;
                    int sp = s_at_va_pf & 1;
                    double sign = (s_at_va_pf < 2) ? +1.0 : -1.0;
                    eta.values(p.pf, 2 * c_va_pf + sp) += sign * (-amount);
                }
                cf = p.pf;
                cs = p.ps;
            }
        }
    }
    std::cout << "[kill_defects] path integration: "
              << n_pathed << " routed, "
              << n_skipped << " skipped (disconnected), "
              << n_b_nonzero << " total singular (f,s ∈ {0,1})\n";

    // --------------------------------------------------------------------
    // Stage B: harmonic relaxation.
    //
    // Subtract an exact form dφ to project η onto coclosed. Preserves
    // dη = −b (since ddφ = 0) and integer periods (∮ dφ = 0 on closed
    // cycles), and spreads the concentrated path charge smoothly over
    // the mesh.
    //
    // Solve the τ²-antisymmetric vertex Laplacian
    //   Δ_0 φ = d_0ᵀ W_E η     on cover vertices (v, a ∈ {0,1})
    // then replace η(halfedge) ← η(halfedge) − (φ(end) − φ(start)).
    // --------------------------------------------------------------------
    {
        const int NV = 2 * mesh.nV;
        std::vector<Triplet> L_trips;
        L_trips.reserve(mesh.nE * 8);
        VecXd rhs = VecXd::Zero(NV);

        for (int ei = 0; ei < mesh.nE; ei++) {
            auto& ed = mesh.edges[ei];
            if (ed.f0 < 0 || ed.f1 < 0) continue;

            int f_he = -1, c_he = -1;
            for (int f : {ed.f0, ed.f1}) {
                if (f < 0) continue;
                for (int c = 0; c < 3; c++) {
                    if (mesh.F(f, c) == ed.v0
                        && mesh.F(f, (c + 1) % 3) == ed.v1) {
                        f_he = f; c_he = c; break;
                    }
                }
                if (f_he >= 0) break;
            }
            if (f_he < 0) continue;

            double cot0 = 1.0 / std::tan(ed.beta0);
            double cot1 = 1.0 / std::tan(ed.beta1);
            double w_ei = 0.5 * (cot0 + cot1);
            if (std::abs(w_ei) < 1e-30) continue;

            int k_fwd = k_shift[ei];
            for (int a = 0; a < 2; a++) {
                int a_next = (a + k_fwd) % 4;
                int a_next_s = a_next & 1;
                double sgn = (a_next < 2) ? +1.0 : -1.0;
                double eta_val = omega_halfedge(eta, f_he, c_he, a);

                int r0 = 2 * ed.v0 + a;
                int r1 = 2 * ed.v1 + a_next_s;
                L_trips.push_back({r0, r0, w_ei});
                L_trips.push_back({r1, r1, w_ei});
                L_trips.push_back({r0, r1, -sgn * w_ei});
                L_trips.push_back({r1, r0, -sgn * w_ei});

                rhs[r0] -= w_ei * eta_val;
                rhs[r1] += sgn * w_ei * eta_val;
            }
        }

        SpMat L(NV, NV);
        L.setFromTriplets(L_trips.begin(), L_trips.end());

        double trace_L = 0;
        for (int k = 0; k < L.outerSize(); k++)
            for (SpMat::InnerIterator it(L, k); it; ++it)
                if (it.row() == it.col()) trace_L += std::abs(it.value());
        double reg = 1e-12 * trace_L / std::max(NV, 1);
        SpMat L_reg = L;
        for (int i = 0; i < NV; i++) L_reg.coeffRef(i, i) += reg;

        SpdSolver L_solver;
        L_solver.compute(L_reg);
        if (L_solver.info() != Eigen::Success) {
            std::cerr << "[kill_defects] harmonic relax: LDLT failed\n";
        } else {
            VecXd phi = L_solver.solve(rhs);

            double sum_dphi2 = 0, sum_eta_before2 = 0, sum_eta_after2 = 0;
            for (int f = 0; f < mesh.nF; f++) {
                for (int c = 0; c < 3; c++) {
                    int v_start = mesh.F(f, c);
                    int v_end = mesh.F(f, (c + 1) % 3);
                    int ei = -1;
                    for (auto& [nb, eidx] : mesh.adj[v_start])
                        if (nb == v_end) { ei = eidx; break; }
                    if (ei < 0) continue;
                    int k_fwd = k_shift[ei];
                    int k_dir = (mesh.edges[ei].v0 == v_start)
                                ? k_fwd : ((4 - k_fwd) % 4);

                    for (int s = 0; s < 2; s++) {
                        int s_next = (s + k_dir) % 4;
                        int s_next_s = s_next & 1;
                        double sgn = (s_next < 2) ? +1.0 : -1.0;
                        double phi_start = phi[2 * v_start + s];
                        double phi_end = sgn * phi[2 * v_end + s_next_s];
                        double dphi = phi_end - phi_start;

                        double eta_before = eta.values(f, 2 * c + s);
                        eta.values(f, 2 * c + s) -= dphi;
                        double eta_after = eta.values(f, 2 * c + s);

                        sum_dphi2 += dphi * dphi;
                        sum_eta_before2 += eta_before * eta_before;
                        sum_eta_after2 += eta_after * eta_after;
                    }
                }
            }
            std::cout << "[kill_defects] harmonic relax: "
                      << "||η||² " << sum_eta_before2
                      << " → " << sum_eta_after2
                      << "   ||dφ||² = " << sum_dphi2 << "\n";
        }
    }

    // Diagnostic: Σ η around each branch face's N-gon boundary on the
    // cover. For `e^{iγ}` to be single-valued on closed cover loops that
    // encircle a branch, this must be an integer multiple of 2π.
    double max_branch_defect = 0;
    int n_branch = 0;
    for (int f = 0; f < mesh.nF; f++) {
        if (!is_branch[f]) continue;
        // Figure out how many laps (how big is the N-gon): the number
        // of times we go around the base triangle before returning to
        // the starting sheet. k_sum = sum of directed k_shift around
        // the triangle; n_laps = 4 / gcd(k_sum mod 4, 4).
        int k_sum = 0;
        for (int c = 0; c < 3; c++) {
            int va = mesh.F(f, c), vb = mesh.F(f, (c + 1) % 3);
            int ei = -1;
            for (auto& [nb, eidx] : mesh.adj[va])
                if (nb == vb) { ei = eidx; break; }
            int k_fwd = k_shift[ei];
            int k_dir = (mesh.edges[ei].v0 == va) ? k_fwd : ((4 - k_fwd) % 4);
            k_sum += k_dir;
        }
        int k_mod = ((k_sum % 4) + 4) % 4;
        int n_laps = (k_mod == 0) ? 1 : (k_mod == 2 ? 2 : 4);

        // Walk the N-gon accumulating η for both families.
        for (int fam = 0; fam < 2; fam++) {
            int s = fam;
            double sum = 0;
            for (int lap = 0; lap < n_laps; lap++) {
                for (int c = 0; c < 3; c++) {
                    sum += omega_halfedge(eta, f, c, s);
                    int va = mesh.F(f, c), vb = mesh.F(f, (c + 1) % 3);
                    int ei = -1;
                    for (auto& [nb, eidx] : mesh.adj[va])
                        if (nb == vb) { ei = eidx; break; }
                    int k_fwd = k_shift[ei];
                    int k_dir = (mesh.edges[ei].v0 == va)
                                ? k_fwd : ((4 - k_fwd) % 4);
                    s = ((s + k_dir) % 4 + 4) % 4;
                }
            }
            double wrapped = sum - 2.0 * M_PI * std::round(sum / (2.0 * M_PI));
            max_branch_defect = std::max(max_branch_defect, std::abs(wrapped));
        }
        n_branch++;
    }
    std::cout << "[kill_defects] max |Σ η around branch N-gon − nearest 2π·ℤ| = "
              << max_branch_defect << " over " << n_branch << " branches\n";

    // Verify dη matches −2π·round(Σσ/2π) on non-branch faces. For the
    // path construction dη is assembled telescope-wise, so the residual
    // should be exactly zero (to floating-point eps) on every
    // (face, sheet) that was successfully routed.
    {
        double max_res = 0;
        int n_nb_checked = 0;
        for (int f = 0; f < mesh.nF; f++) {
            if (is_branch[f]) continue;
            for (int s0 = 0; s0 < 2; s0++) {
                double sum = 0;
                int s = s0;
                for (int c = 0; c < 3; c++) {
                    sum += omega_halfedge(eta, f, c, s);
                    int va = mesh.F(f, c), vb = mesh.F(f, (c + 1) % 3);
                    int ei = -1;
                    for (auto& [nb, eidx] : mesh.adj[va])
                        if (nb == vb) { ei = eidx; break; }
                    int k_fwd = k_shift[ei];
                    int k_dir = (mesh.edges[ei].v0 == va)
                                ? k_fwd : ((4 - k_fwd) % 4);
                    s = ((s + k_dir) % 4 + 4) % 4;
                }
                double sigma = (s0 == 0) ? sf.sum_psi[f] : sf.sum_phi[f];
                double target = -TWO_PI * std::round(sigma / TWO_PI);
                max_res = std::max(max_res, std::abs(sum - target));
                n_nb_checked++;
            }
        }
        std::cout << "[kill_defects] max |Σ η (nb face) − (−2π·n)| = "
                  << max_res << " over " << n_nb_checked << " (face,sheet)s\n";
    }

    // Diagnostic: η-periods on the full 4-fold cover graph.
    //
    // Build the cover as a graph: vertices (v, s) ∈ base × {0,1,2,3}, an
    // edge (v0, s) → (v1, (s + k_dir) mod 4) per base edge with directed
    // shift k_dir, η-value from omega_halfedge(η, f_he, c_he, s).
    //
    // Spanning forest → for each non-tree edge, its fundamental cycle is
    // a Z-linear combination of cover-face boundaries (periods in 2π·ℤ
    // by construction: non-branch faces have ∮η = 2π·integer_defect,
    // branch N-gons cancel to 0 via τ²-antisymmetry) plus the 2g_cover
    // homology generators. Any |period mod 2π| > 0 must come from the
    // harmonic component of η, i.e., from global periods the coexact
    // Poisson solve did not constrain.
    {
        const int NVc = 4 * mesh.nV;
        struct CEdge { int src, dst; double val; };
        std::vector<CEdge> cedges;
        cedges.reserve(4 * mesh.nE);
        for (int ei = 0; ei < mesh.nE; ei++) {
            auto& ed = mesh.edges[ei];
            int f_he = -1, c_he = -1;
            for (int f : {ed.f0, ed.f1}) {
                if (f < 0) continue;
                for (int c = 0; c < 3; c++) {
                    if (mesh.F(f, c) == ed.v0 &&
                        mesh.F(f, (c + 1) % 3) == ed.v1) {
                        f_he = f; c_he = c; break;
                    }
                }
                if (f_he >= 0) break;
            }
            if (f_he < 0) continue;
            int k_fwd = k_shift[ei];
            for (int s = 0; s < 4; s++) {
                int s_next = ((s + k_fwd) % 4 + 4) % 4;
                double val = omega_halfedge(eta, f_he, c_he, s);
                cedges.push_back({ed.v0 * 4 + s, ed.v1 * 4 + s_next, val});
            }
        }

        std::vector<int> par(NVc);
        for (int i = 0; i < NVc; i++) par[i] = i;
        std::function<int(int)> find_root = [&](int x) -> int {
            while (par[x] != x) { par[x] = par[par[x]]; x = par[x]; }
            return x;
        };

        std::vector<bool> is_tree(cedges.size(), false);
        std::vector<std::vector<std::pair<int, int>>> tadj(NVc);
        for (int i = 0; i < (int)cedges.size(); i++) {
            int ra = find_root(cedges[i].src);
            int rb = find_root(cedges[i].dst);
            if (ra != rb) {
                par[ra] = rb;
                is_tree[i] = true;
                tadj[cedges[i].src].push_back({cedges[i].dst, i});
                tadj[cedges[i].dst].push_back({cedges[i].src, -(i + 1)});
            }
        }

        std::vector<double> pot(NVc, 0.0);
        std::vector<bool> visited(NVc, false);
        int n_components = 0;
        for (int root = 0; root < NVc; root++) {
            if (visited[root]) continue;
            n_components++;
            visited[root] = true;
            std::queue<int> bq;
            bq.push(root);
            while (!bq.empty()) {
                int v = bq.front(); bq.pop();
                for (auto& [nb, se] : tadj[v]) {
                    if (visited[nb]) continue;
                    visited[nb] = true;
                    int ei = (se >= 0) ? se : (-se - 1);
                    double sgn = (se >= 0) ? +1.0 : -1.0;
                    pot[nb] = pot[v] + sgn * cedges[ei].val;
                    bq.push(nb);
                }
            }
        }

        const double TWO_PI = 2.0 * M_PI;
        double max_abs_frac = 0, rms = 0;
        int n_non_tree = 0, n_frac_big = 0;
        double biggest_periods[3] = {0, 0, 0};  // top 3 |frac|
        for (int i = 0; i < (int)cedges.size(); i++) {
            if (is_tree[i]) continue;
            if (find_root(cedges[i].src) != find_root(cedges[i].dst)) continue;
            n_non_tree++;
            double period = cedges[i].val
                            + pot[cedges[i].src] - pot[cedges[i].dst];
            double frac = period
                          - TWO_PI * std::round(period / TWO_PI);
            double af = std::abs(frac);
            rms += frac * frac;
            max_abs_frac = std::max(max_abs_frac, af);
            if (af > 1e-6) n_frac_big++;
            if (af > biggest_periods[0]) {
                biggest_periods[2] = biggest_periods[1];
                biggest_periods[1] = biggest_periods[0];
                biggest_periods[0] = af;
            } else if (af > biggest_periods[1]) {
                biggest_periods[2] = biggest_periods[1];
                biggest_periods[1] = af;
            } else if (af > biggest_periods[2]) {
                biggest_periods[2] = af;
            }
        }
        rms = std::sqrt(rms / std::max(1, n_non_tree));

        std::cout << "[kill_defects] cover η-periods: "
                  << n_non_tree << " non-tree edges, "
                  << n_components << " cmp, "
                  << "max |p mod 2π| = " << max_abs_frac
                  << " (top3: " << biggest_periods[0]
                  << ", " << biggest_periods[1]
                  << ", " << biggest_periods[2] << ")"
                  << ", rms = " << rms
                  << ", #|frac|>1e-6 = " << n_frac_big << "\n";
    }

    return eta;
}

Eigen::MatrixXd integrate_defect_gamma(const Mesh& mesh,
                                         const Eigen::VectorXi& k_shift,
                                         const OmegaOnCover& eta) {
    Eigen::MatrixXd gamma = Eigen::MatrixXd::Zero(mesh.nV, 2);

    // Find a branch triangle and use one of its vertices as the root.
    // The branch's "half-cycle" integral (from sheet 0 to sheet 2, or
    // sheet 1 to sheet 3) pins the two initial γ values at the root:
    // γ(v', 0) + γ(v', 2) = 0  ⇒  γ(v', 0) = −(half-cycle integral)/2.
    int f_branch = -1;
    int k_sum_mod = 0;
    for (int f = 0; f < mesh.nF; f++) {
        int k_sum = 0;
        for (int c = 0; c < 3; c++) {
            int va = mesh.F(f, c), vb = mesh.F(f, (c + 1) % 3);
            int ei = -1;
            for (auto& [nb, eidx] : mesh.adj[va]) if (nb == vb) { ei = eidx; break; }
            int k_fwd = k_shift[ei];
            int k_dir = (mesh.edges[ei].v0 == va) ? k_fwd : ((4 - k_fwd) % 4);
            k_sum += k_dir;
        }
        int m = ((k_sum % 4) + 4) % 4;
        if (m != 0) { f_branch = f; k_sum_mod = m; break; }
    }
    if (f_branch < 0) return gamma;  // no branches, no correction needed

    const int v_root = mesh.F(f_branch, 0);

    // Walk the cover from (v_root, s_start) along the branch triangle,
    // accumulating η. `n_edges` is how many cover edges to walk.
    // Returns (total integral, γ value picked up halfway at the midpoint
    // where we pass through (v_root, s_mid) — only meaningful when
    // n_edges is even and the midpoint is v_root again on a new sheet).
    auto walk_cover = [&](int s_start, int n_edges) -> std::pair<double, double> {
        int c_cur = 0, s_cur = s_start;
        double total = 0, midpoint = 0;
        for (int step = 0; step < n_edges; step++) {
            total += omega_halfedge(eta, f_branch, c_cur, s_cur);
            int va = mesh.F(f_branch, c_cur);
            int vb = mesh.F(f_branch, (c_cur + 1) % 3);
            int ei = -1;
            for (auto& [nb, eidx] : mesh.adj[va]) if (nb == vb) { ei = eidx; break; }
            int k_fwd = k_shift[ei];
            int k_dir = (mesh.edges[ei].v0 == va) ? k_fwd : ((4 - k_fwd) % 4);
            s_cur = ((s_cur + k_dir) % 4 + 4) % 4;
            c_cur = (c_cur + 1) % 3;
            if (step + 1 == n_edges / 2) midpoint = total;
        }
        return {total, midpoint};
    };

    // Pin γ(v_root, 0) and γ(v_root, 1) from a single cover walk of half
    // the cover cell boundary. Only one "scalar" (the translational shift
    // C) is free; the second γ value is already known at the midpoint.
    //
    // k_sum_mod == 1: walk 6 cover edges from (v', 0). Step 3 lands on
    //   (v', 1) — γ(v', 1) tentative = I (first-half integral). Step 6
    //   lands on (v', 2) — γ(v', 2) tentative = I + J (total).
    //   τ² antisymmetry γ(v', 2) = −γ(v', 0) forces C = −(I+J)/2.
    //   Final: γ(v', 0) = C, γ(v', 1) = I + C = (I−J)/2.
    //
    // k_sum_mod == 3: similar but sheet sequence 0 → 3 → 2. With
    //   γ(v', 0) = C, walk gives γ(v', 3) = C + I and γ(v', 2) = C+I+J.
    //   τ²-antisymmetry γ(v', 2) = −γ(v', 0) forces C = −(I+J)/2, and
    //   γ(v', 1) = −γ(v', 3) = (J−I)/2.
    //
    // k_sum_mod == 2: 6-gon cover cell, half = 3 edges. One walk pins
    //   γ(v', 0) via γ(v', 2) = −γ(v', 0). γ(v', 1) can't be reached from
    //   (v', 0) via this cell (different ψ/φ family), so a second 3-edge
    //   walk from (v', 1) gives its own pin.
    if (k_sum_mod == 1) {
        auto [total, half] = walk_cover(0, 6);
        double I = half, J = total - half;
        gamma(v_root, 0) = -0.5 * (I + J);
        gamma(v_root, 1) =  0.5 * (I - J);
    } else if (k_sum_mod == 3) {
        auto [total, half] = walk_cover(0, 6);
        double I = half, J = total - half;
        gamma(v_root, 0) = -0.5 * (I + J);
        gamma(v_root, 1) =  0.5 * (J - I);
    } else {  // k_sum_mod == 2
        auto [I, _I] = walk_cover(0, 3); (void)_I;
        auto [J, _J] = walk_cover(1, 3); (void)_J;
        gamma(v_root, 0) = -0.5 * I;
        gamma(v_root, 1) = -0.5 * J;
    }

    // Spanning-tree BFS on the BASE mesh. For each tree edge v → w with
    // directed k_dir, walking sheet 0 at v lands on sheet k_dir at w,
    // and walking sheet 1 lands on sheet k_dir+1. Recover γ(w, 0) and
    // γ(w, 1) using τ² antisymmetry γ(w, s+2) = −γ(w, s) when needed.
    std::vector<bool> visited(mesh.nV, false);
    visited[v_root] = true;
    std::queue<int> q;
    q.push(v_root);
    while (!q.empty()) {
        int v = q.front(); q.pop();
        double g_psi_v = gamma(v, 0);
        double g_phi_v = gamma(v, 1);
        for (auto& [nb, ei] : mesh.adj[v]) {
            if (visited[nb]) continue;
            auto& ed = mesh.edges[ei];
            int k_fwd = k_shift[ei];
            int k_dir = (ed.v0 == v) ? k_fwd : ((4 - k_fwd) % 4);

            int f_he = -1, c_he = -1;
            for (int f : {ed.f0, ed.f1}) {
                if (f < 0) continue;
                for (int c = 0; c < 3; c++) {
                    if (mesh.F(f, c) == v && mesh.F(f, (c + 1) % 3) == nb) {
                        f_he = f; c_he = c; break;
                    }
                }
                if (f_he >= 0) break;
            }
            if (f_he < 0) continue;

            double eta_s0 = omega_halfedge(eta, f_he, c_he, 0);
            double eta_s1 = omega_halfedge(eta, f_he, c_he, 1);
            double g_at_kdir   = g_psi_v + eta_s0;   // γ(w, k_dir)
            double g_at_kdir_1 = g_phi_v + eta_s1;   // γ(w, k_dir + 1)

            switch (k_dir) {
                case 0: gamma(nb, 0) =  g_at_kdir;
                        gamma(nb, 1) =  g_at_kdir_1; break;
                case 1: gamma(nb, 1) =  g_at_kdir;     // γ(w, 1)
                        gamma(nb, 0) = -g_at_kdir_1;   // γ(w, 0) = −γ(w, 2)
                        break;
                case 2: gamma(nb, 0) = -g_at_kdir;     // γ(w, 0) = −γ(w, 2)
                        gamma(nb, 1) = -g_at_kdir_1;   // γ(w, 1) = −γ(w, 3)
                        break;
                case 3: gamma(nb, 1) = -g_at_kdir;     // γ(w, 1) = −γ(w, 3)
                        gamma(nb, 0) =  g_at_kdir_1;   // γ(w, 0)
                        break;
            }
            visited[nb] = true;
            q.push(nb);
        }
    }
    return gamma;
}

// ===========================================================================
// Stripe energy matrix
// ===========================================================================
//
// Each base edge contributes a block of the form
//   E_ij = 2 w_ij * (|T_1|^2 + |T_2|^2)
// where
//   T_1 = Y_j_(sheet k_ij) - e^{iω(s=0)} · ψ_i     (starting sheet 0 at i)
//   T_2 = Y_j_(sheet 1+k_ij) - e^{iω(s=1)} · φ_i   (starting sheet 1 at i)
// with Y_j_sheet selected from {ψ_j, φ_j, ψ̄_j, φ̄_j} for sheet ∈ {0,1,2,3}.
// The ω values come directly from the precomputed OmegaOnCover.
//
// Complex multiplication and conjugation are encoded as 2×2 real matrices on
// the (Re, Im) pair; the per-edge 8×8 block lives in R^{(i,j)×4}.

namespace {

enum Sel {
    SEL_PSI = 0,      // (Re psi, Im psi)
    SEL_PSI_BAR = 1,  // (Re psi, -Im psi)
    SEL_PHI = 2,      // (Re phi, Im phi)
    SEL_PHI_BAR = 3,  // (Re phi, -Im phi)
};

Eigen::Matrix2d Rot(double w) {
    Eigen::Matrix2d R;
    double c = std::cos(w), s = std::sin(w);
    R << c, -s,
         s,  c;
    return R;
}

Eigen::Matrix<double, 2, 4> selector(Sel s) {
    Eigen::Matrix<double, 2, 4> S;
    S.setZero();
    switch (s) {
        case SEL_PSI:     S(0, 0) = 1; S(1, 1) =  1; break;
        case SEL_PSI_BAR: S(0, 0) = 1; S(1, 1) = -1; break;
        case SEL_PHI:     S(0, 2) = 1; S(1, 3) =  1; break;
        case SEL_PHI_BAR: S(0, 2) = 1; S(1, 3) = -1; break;
    }
    return S;
}

/// One term |Y_j - e^{iw} Y_i|^2 as an 8×8 block ordered (u_i, u_j).
Eigen::Matrix<double, 8, 8> term_block(Sel si, Sel sj, double w) {
    Eigen::Matrix<double, 2, 4> Si = selector(si);
    Eigen::Matrix<double, 2, 4> Sj = selector(sj);
    Eigen::Matrix2d R = Rot(w);

    Eigen::Matrix<double, 8, 8> B;
    B.setZero();
    B.block<4, 4>(0, 0) = Si.transpose() * Si;
    B.block<4, 4>(4, 4) = Sj.transpose() * Sj;
    B.block<4, 4>(0, 4) = -Si.transpose() * R.transpose() * Sj;
    B.block<4, 4>(4, 0) = -Sj.transpose() * R * Si;
    return B;
}

/// Sheet index (mod 4) → which of {ψ, φ, ψ̄, φ̄} represents it.
Sel sel_for_sheet(int sheet) {
    int s = ((sheet % 4) + 4) % 4;
    switch (s) {
        case 0: return SEL_PSI;
        case 1: return SEL_PHI;
        case 2: return SEL_PSI_BAR;
        case 3: return SEL_PHI_BAR;
    }
    return SEL_PSI;
}

/// Find the halfedge (f, c) going va → vb on one of the two adjacent faces.
std::pair<int, int> find_halfedge(const Mesh& mesh,
                                    const Mesh::EdgeData& ed, int va, int vb) {
    for (int f : {ed.f0, ed.f1}) {
        if (f < 0) continue;
        for (int c = 0; c < 3; c++)
            if (mesh.F(f, c) == va && mesh.F(f, (c + 1) % 3) == vb)
                return {f, c};
    }
    return {-1, -1};
}

struct SigmaStep {
    double sigma;
    double omega;
    Complex Y_va;
    Complex Y_vb;
    int s_next;
};

/// Walk one directed edge of face `f` starting at corner `c`, current sheet `s`.
/// Uses the precomputed ω value at this halfedge directly.
SigmaStep edge_sigma(const Mesh& mesh,
                     const Eigen::VectorXi& k_shift,
                     const OmegaOnCover& om,
                     const VecXcd& psi,
                     const VecXcd& phi,
                     int f, int c, int s) {
    int va = mesh.F(f, c);
    int vb = mesh.F(f, (c + 1) % 3);

    int ei = -1;
    for (auto& [nb, eidx] : mesh.adj[va])
        if (nb == vb) { ei = eidx; break; }
    int k_fwd = k_shift[ei];
    int k_ab = (mesh.edges[ei].v0 == va) ? k_fwd : ((4 - k_fwd) % 4);
    int s_next = ((s + k_ab) % 4 + 4) % 4;

    double omega = omega_halfedge(om, f, c, s);

    auto Y_at = [](Complex psi_v, Complex phi_v, int sheet) -> Complex {
        switch (((sheet % 4) + 4) % 4) {
            case 0: return psi_v;
            case 1: return phi_v;
            case 2: return std::conj(psi_v);
            case 3: return std::conj(phi_v);
        }
        return 0;
    };
    Complex Y_va = Y_at(psi[va], phi[va], s);
    Complex Y_vb = Y_at(psi[vb], phi[vb], s_next);

    Complex q = std::exp(Complex(0, omega)) * Y_va / Y_vb;
    double sigma = omega - std::arg(q);
    return {sigma, omega, Y_va, Y_vb, s_next};
}

} // anonymous namespace

SpMat build_stripe_energy_matrix(const Mesh& mesh,
                                  const Eigen::VectorXi& k_shift,
                                  const OmegaOnCover& omega) {
    const int nV = mesh.nV;
    const int N = 4 * nV;
    std::vector<Triplet> triplets;
    triplets.reserve(mesh.nE * 64);

    auto is_branch = detect_branch_faces(mesh, k_shift);

    auto add_block = [&](int i, int j, const Eigen::Matrix<double, 8, 8>& B) {
        for (int a = 0; a < 8; a++) {
            int row = (a < 4) ? 4 * i + a : 4 * j + (a - 4);
            for (int b = 0; b < 8; b++) {
                int col = (b < 4) ? 4 * i + b : 4 * j + (b - 4);
                double val = B(a, b);
                if (val != 0.0) triplets.push_back({row, col, val});
            }
        }
    };

    for (int ei = 0; ei < mesh.nE; ei++) {
        auto& ed = mesh.edges[ei];
        int i = ed.v0, j = ed.v1;

        double w = 0;
        if (ed.f0 >= 0 && !is_branch[ed.f0])
            w += 0.5 / std::tan(ed.beta0);
        if (ed.f1 >= 0 && !is_branch[ed.f1])
            w += 0.5 / std::tan(ed.beta1);
        if (w == 0) continue;

        // Halfedge i → j (canonical direction since i = ed.v0).
        auto [f_he, c_he] = find_halfedge(mesh, ed, i, j);
        if (f_he < 0) continue;

        int k_ij = k_shift[ei];
        double w0 = omega_halfedge(omega, f_he, c_he, 0);
        double w1 = omega_halfedge(omega, f_he, c_he, 1);

        Sel si0 = SEL_PSI,       sj0 = sel_for_sheet(k_ij);          // T_1
        Sel si1 = SEL_PHI,       sj1 = sel_for_sheet(1 + k_ij);      // T_2

        Eigen::Matrix<double, 8, 8> B = Eigen::Matrix<double, 8, 8>::Zero();
        B += term_block(si0, sj0, w0);
        B += term_block(si1, sj1, w1);
        B *= 2.0 * w;
        add_block(i, j, B);
    }

    SpMat A(N, N);
    A.setFromTriplets(triplets.begin(), triplets.end());
    return A;
}

SpMat build_stripe_mass_matrix(const Mesh& mesh) {
    const int nV = mesh.nV;
    const int N = 4 * nV;
    std::vector<Triplet> triplets;
    triplets.reserve(N);
    for (int v = 0; v < nV; v++) {
        double m = mesh.vertex_areas[v];
        for (int d = 0; d < 4; d++)
            triplets.push_back({4 * v + d, 4 * v + d, m});
    }
    SpMat B(N, N);
    B.setFromTriplets(triplets.begin(), triplets.end());
    return B;
}

SpinningFormSums compute_spinning_form_sums(
    const Mesh& mesh,
    const Eigen::VectorXi& k_shift,
    const OmegaOnCover& omega,
    const VecXcd& psi,
    const VecXcd& phi) {

    auto is_branch = detect_branch_faces(mesh, k_shift);

    SpinningFormSums out;
    out.sum_psi = VecXd::Zero(mesh.nF);
    out.sum_phi = VecXd::Zero(mesh.nF);

    for (int f = 0; f < mesh.nF; f++) {
        if (is_branch[f]) {
            out.sum_psi[f] = std::nan("");
            out.sum_phi[f] = std::nan("");
            continue;
        }
        for (int s0 = 0; s0 < 2; s0++) {
            int s = s0;
            double sigma_sum = 0.0;
            for (int c = 0; c < 3; c++) {
                auto step = edge_sigma(mesh, k_shift, omega, psi, phi, f, c, s);
                sigma_sum += step.sigma;
                s = step.s_next;
            }
            (s0 == 0 ? out.sum_psi : out.sum_phi)[f] = sigma_sum;
        }
    }
    return out;
}

FaceTextureCoords compute_per_face_texture_coords(
    const Mesh& mesh,
    const Eigen::VectorXi& k_shift,
    const OmegaOnCover& omega,
    const VecXcd& psi,
    const VecXcd& phi,
    const OmegaOnCover* eta) {

    auto is_branch = detect_branch_faces(mesh, k_shift);

    // If η is supplied, feed it through as ω → ω + η. The key: ω
    // appears inside edge_sigma's arg wrap, not just as an additive
    // contribution, so shifting the result σ by η is not equivalent.
    // By summing ω and η in the 1-form passed to edge_sigma we get the
    // right thing out: the new σ̃ = (ω+η) − arg(e^{i(ω+η)} · Y_a/Y_b).
    OmegaOnCover omega_plus_eta;
    if (eta) {
        omega_plus_eta.values = omega.values + eta->values;
    }
    const OmegaOnCover& omega_use = eta ? omega_plus_eta : omega;

    FaceTextureCoords out;
    out.alpha_psi = Eigen::MatrixXd::Zero(mesh.nF, 3);
    out.alpha_phi = Eigen::MatrixXd::Zero(mesh.nF, 3);
    out.index_psi = Eigen::VectorXi::Zero(mesh.nF);
    out.index_phi = Eigen::VectorXi::Zero(mesh.nF);

    for (int f = 0; f < mesh.nF; f++) {
        if (is_branch[f]) {
            for (int c = 0; c < 3; c++) {
                out.alpha_psi(f, c) = std::nan("");
                out.alpha_phi(f, c) = std::nan("");
            }
            continue;
        }
        for (int s0 = 0; s0 < 2; s0++) {
            int s = s0;
            auto seed = edge_sigma(mesh, k_shift, omega_use, psi, phi, f, 0, s);
            double alpha_0 = std::arg(seed.Y_va);
            double alpha_1 = 0, alpha_2 = 0;

            double alpha_c = alpha_0;
            for (int c = 0; c < 3; c++) {
                auto step = edge_sigma(mesh, k_shift, omega_use, psi, phi, f, c, s);
                alpha_c += step.sigma;
                if (c == 0) alpha_1 = alpha_c;
                if (c == 1) alpha_2 = alpha_c;
                s = step.s_next;
            }

            // Face winding (diagnostic). NOTE: we no longer spread
            // 2π·n_ijk/3 across the corners — that centering is useful
            // for visibly closing a single stripe around a triangle, but
            // on a 2D grid viz it injects fractional-2π shifts between
            // neighbors with different n_ijk, producing seams on ~1 in
            // 5000 faces. We keep α_c as walked; adjacent triangles then
            // agree at shared vertices up to 2π·ℤ as the docstring
            // promises.
            double raw = (alpha_c - alpha_0) / (2.0 * M_PI);
            int n_ijk = (int)std::round(raw);

            auto& out_alpha = (s0 == 0) ? out.alpha_psi : out.alpha_phi;
            out_alpha(f, 0) = alpha_0;
            out_alpha(f, 1) = alpha_1;
            out_alpha(f, 2) = alpha_2;
            ((s0 == 0) ? out.index_psi : out.index_phi)(f) = n_ijk;
        }
    }
    return out;
}

StripePatternResult compute_stripe_pattern(const Mesh& mesh,
                                            const VecXd& alpha,
                                            double frequency,
                                            bool hodge_project,
                                            const VecXd* initial_x,
                                            int max_iter,
                                            const OmegaOnCover* omega_add,
                                            StripeTiming* timing,
                                            double tol) {
    using Clock = std::chrono::steady_clock;
    auto elapsed_ms = [](Clock::time_point t0) {
        return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    };

    auto t_omega = Clock::now();
    auto theta = compute_vertex_angles(mesh);
    auto transport = compute_transport_angles(mesh, theta);
    auto k_shift = compute_sheet_shifts(mesh, transport, alpha);

    VecXd nu = VecXd::Constant(mesh.nV, frequency);
    auto omega = compute_omega_on_cover(mesh, theta, transport, alpha, nu, k_shift);
    if (timing) timing->omega_ms = elapsed_ms(t_omega);

    if (hodge_project) {
        auto t_h = Clock::now();
        auto omega_proj = hodge_project_closed(mesh, k_shift, omega);
        omega = omega_proj;
        if (timing) timing->hodge_ms = elapsed_ms(t_h);
    }

    // Re-solve path: if an additive ω-correction is supplied, shift the
    // transport before assembling the energy matrix. The eigenvector
    // rotates to be optimal against ω+η, so the winding defects the
    // η was constructed to cancel actually vanish in the new (ψ, φ).
    if (omega_add) {
        omega.values = omega.values + omega_add->values;
    }

    auto t_mat = Clock::now();
    auto A = build_stripe_energy_matrix(mesh, k_shift, omega);
    auto B = build_stripe_mass_matrix(mesh);

    // Smallest generalized eigenvector via inverse power iteration, with a
    // small diagonal regularization for safety on closed surfaces.
    double eps = 1e-10;
    SpMat A_reg = A;
    for (int v = 0; v < mesh.nV; v++)
        for (int d = 0; d < 4; d++)
            A_reg.coeffRef(4 * v + d, 4 * v + d) += eps * mesh.vertex_areas[v];
    if (timing) timing->matrix_ms = elapsed_ms(t_mat);

    auto t_fact = Clock::now();
    SpdSolver solver;
    solver.compute(A_reg);
    if (timing) timing->factorize_ms = elapsed_ms(t_fact);
    if (solver.info() != Eigen::Success) {
        std::cerr << "stripe pattern: factorization failed\n";
        return {};
    }

    auto t_it = Clock::now();
    Eigen::VectorXd x;
    if (initial_x && initial_x->size() == 4 * mesh.nV)
        x = *initial_x;
    else
        x = Eigen::VectorXd::Random(4 * mesh.nV);

    // Residual-based convergence: once the eigenpair (λ, x) satisfies
    //   ‖A x − λ B x‖₂ ≤ tol · ‖A‖_F,
    // further inverse iterations just polish the direction against the
    // second-smallest eigenvalue, which we don't need. With tol = 1e-5
    // the stripe pattern is visually indistinguishable from max_iter = 30.
    const double A_fnorm = (tol > 0) ? A.norm() : 0.0;
    int iters_run = 0;
    double residual = std::numeric_limits<double>::infinity();
    for (int iter = 0; iter < max_iter; iter++) {
        Eigen::VectorXd rhs = B * x;
        x = solver.solve(rhs);
        double xBx = x.dot(rhs);  // x_new' B x_old  — unnormalized; use for next line
        // Proper B-norm of x_new:
        double norm2 = x.dot(B * x);
        if (norm2 > 0) x /= std::sqrt(norm2);
        iters_run++;

        if (tol > 0 && A_fnorm > 0 && iter >= 1) {
            Eigen::VectorXd Ax = A * x;
            double rayleigh = x.dot(Ax);
            residual = (Ax - rayleigh * (B * x)).norm() / A_fnorm;
            if (residual <= tol) break;
        }
        (void)xBx;
    }
    if (timing) {
        timing->iterate_ms = elapsed_ms(t_it);
        timing->iters_run = iters_run;
        timing->final_residual = residual;
    }

    StripePatternResult result;
    result.branch_face = detect_branch_faces(mesh, k_shift);
    result.omega = omega;
    result.k_shift = k_shift;
    result.psi.resize(mesh.nV);
    result.phi.resize(mesh.nV);
    for (int v = 0; v < mesh.nV; v++) {
        result.psi[v] = Complex(x[4 * v + 0], x[4 * v + 1]);
        result.phi[v] = Complex(x[4 * v + 2], x[4 * v + 3]);
    }

    // Unit-modulus normalization: only the argument matters downstream.
    for (int v = 0; v < mesh.nV; v++) {
        double ap = std::abs(result.psi[v]);
        double af = std::abs(result.phi[v]);
        if (ap > 1e-15) result.psi[v] /= ap;
        if (af > 1e-15) result.phi[v] /= af;
    }

    result.texture_coords.resize(mesh.nV, 2);
    for (int v = 0; v < mesh.nV; v++) {
        result.texture_coords(v, 0) = std::arg(result.psi[v]);
        result.texture_coords(v, 1) = std::arg(result.phi[v]);
    }

    // Diagnostics.
    double rayleigh = x.transpose() * (A * x);
    double im_norm2 = 0, total_norm2 = 0;
    for (int v = 0; v < mesh.nV; v++) {
        total_norm2 += x[4*v+0]*x[4*v+0] + x[4*v+1]*x[4*v+1]
                     + x[4*v+2]*x[4*v+2] + x[4*v+3]*x[4*v+3];
        im_norm2 += x[4*v+1]*x[4*v+1] + x[4*v+3]*x[4*v+3];
    }
    (void)rayleigh; (void)im_norm2; (void)total_norm2;
    return result;
}

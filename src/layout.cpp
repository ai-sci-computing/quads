#include "layout.h"

#include <cmath>
#include <queue>

namespace {

// 1/π — units such that one integer step in (u, v) is half a stripe
// period (stripe period = 2π in α). Matches the polyscope grid
// visualization's checker cells, so the extracted quad mesh lines up
// with the stripes visible on the surface.
constexpr double kInvPi = 1.0 / M_PI;

Complex Y_at(Complex psi_v, Complex phi_v, int sheet) {
    int s = ((sheet % 4) + 4) % 4;
    if (s == 0) return psi_v;
    if (s == 1) return phi_v;
    if (s == 2) return std::conj(psi_v);
    return std::conj(phi_v);
}

int other_face(const Mesh& mesh, int f, int c) {
    int va = mesh.F(f, c);
    int vb = mesh.F(f, (c + 1) % 3);
    for (auto& [w, eidx] : mesh.adj[va]) {
        if (w != vb) continue;
        int f0 = mesh.edges[eidx].f0, f1 = mesh.edges[eidx].f1;
        return (f0 == f) ? f1 : f0;
    }
    return -1;
}

int corner_of(const Mesh& mesh, int g, int v) {
    for (int cc = 0; cc < 3; cc++)
        if (mesh.F(g, cc) == v) return cc;
    return -1;
}

int directed_k(const Mesh& mesh, const Eigen::VectorXi& k_shift,
               int va, int vb) {
    int ei = -1;
    for (auto& [w, eidx] : mesh.adj[va])
        if (w == vb) { ei = eidx; break; }
    int k_fwd = k_shift[ei];
    return (mesh.edges[ei].v0 == va) ? k_fwd : ((4 - k_fwd) % 4);
}

// Geometrically correct cone parametrization for one branch face,
// retained as documentation. NOT called by the live pipeline.
//
// This is the Stripe Patterns 2015 §4.3 branch-face construction
// lifted to the 4-fold cover. One continuous σ-walk goes CCW twice
// around the base triangle (6 edges total), recording α at 7 step
// points α[0..6]. Per sub-chart c (covering V_c, V_{c+1}, centroid):
//
//   uv[0] at V_c        = (α[c]   / π, α[c+3] / π)
//   uv[1] at V_{c+1}    = (α[c+1] / π, α[c+4] / π)
//   uv[2] at centroid   = (β_m / π, β_m / π)  with β_m = (α[0] + α[6]) / 2
//
// β_m / π is integer at machine precision; u = v at every cone
// centroid encodes the cone's monodromy in a single non-identity
// transition (R_90^{k_sum} + ℤ²) on the V_0 closing radial.
//
// Why it isn't wired up: the construction inherently produces
// sub-chart data with a non-trivial transition across one radial.
// The legacy lattice-grid extractor and the polyscope
// SurfaceCornerParameterizationQuantity both assume "one (u, v) per
// face corner on a fixed mesh," so consuming this would require
// subdividing the rendered mesh (3 sub-triangles per branch face)
// and tracking the closing-radial transition explicitly. Branch
// quads are dropped by purify_quads regardless, so a correct cone
// texture would only matter for visualization, not the final mesh.
//
// First implemented in commit b96e241 inside the QEx-lite extractor;
// preserved here as the forward-pointing reference for any future
// QEx-style stitched extractor or subdivided-mesh renderer.
struct [[maybe_unused]] BranchSubchartUv {
    std::array<Eigen::Vector2d, 3> corner_uv;  // V_0, V_1, V_2
    Eigen::Vector2d centroid_uv;               // u = v
};

[[maybe_unused]] BranchSubchartUv compute_branch_subcell_uv_halfloop(
    const Mesh& mesh,
    const StripePatternResult& sp,
    const VecXcd& psi,
    const VecXcd& phi,
    const OmegaOnCover& omega,
    int f) {
    std::array<double, 7> alpha_steps;
    int c_cur = 0, s_cur = 0;
    int va0 = mesh.F(f, 0);
    double alpha = std::arg(Y_at(psi[va0], phi[va0], s_cur));
    alpha_steps[0] = alpha;
    for (int c = 0; c < 6; c++) {
        int va = mesh.F(f, c_cur);
        int vb = mesh.F(f, (c_cur + 1) % 3);
        int k_ab = directed_k(mesh, sp.k_shift, va, vb);
        int s_next = ((s_cur + k_ab) % 4 + 4) % 4;
        double omega_val = omega_halfedge(omega, f, c_cur, s_cur);
        Complex Y_from = Y_at(psi[va], phi[va], s_cur);
        Complex Y_to   = Y_at(psi[vb], phi[vb], s_next);
        Complex q = std::exp(Complex(0, omega_val)) * Y_from / Y_to;
        double sigma = omega_val - std::arg(q);
        alpha += sigma;
        alpha_steps[c + 1] = alpha;
        c_cur = (c_cur + 1) % 3;
        s_cur = s_next;
    }
    double beta_m = 0.5 * (alpha_steps[0] + alpha_steps[6]);
    BranchSubchartUv out;
    for (int c = 0; c < 3; c++)
        out.corner_uv[c] = Eigen::Vector2d(alpha_steps[c]     * kInvPi,
                                            alpha_steps[c + 3] * kInvPi);
    out.centroid_uv = Eigen::Vector2d(beta_m * kInvPi, beta_m * kInvPi);
    return out;
}

}  // namespace

std::vector<PlacementTri> build_placement_triangles(
    const Mesh& mesh,
    const StripePatternResult& sp,
    const FaceTextureCoords& ftc,
    const VecXcd& psi,
    const VecXcd& phi,
    const OmegaOnCover& omega) {

    // Detect branch faces from the FTC's NaN sentinels (matches what main.cpp
    // used to do inline, and is consistent with sp.branch_face).
    std::vector<bool> is_branch(mesh.nF, false);
    for (int f = 0; f < mesh.nF; f++)
        for (int c = 0; c < 3; c++)
            if (!std::isfinite(ftc.alpha_psi(f, c))
                || !std::isfinite(ftc.alpha_phi(f, c)))
                { is_branch[f] = true; break; }

    // --- BFS integer offsets for non-branch faces.
    //
    // For a shared corner between f and g, α's agree up to 2π·ℤ. In units
    // of periods (u = α/(2π)) that's ℤ, so per-face offsets are integers.
    // Greedy region growing: place the face with the most already-placed
    // neighbors next; this hugs the main cluster instead of shooting off.
    std::vector<std::array<int, 2>> off(mesh.nF, {0, 0});
    std::vector<bool> placed(mesh.nF, false);

    int root = -1;
    for (int f = 0; f < mesh.nF; f++)
        if (!is_branch[f]) { root = f; break; }

    if (root >= 0) {
        std::vector<int> n_pnbr(mesh.nF, 0);
        std::priority_queue<std::pair<int, int>> pq;
        placed[root] = true;

        auto bump = [&](int f) {
            if (f < 0 || placed[f] || is_branch[f]) return;
            n_pnbr[f]++;
            pq.push({n_pnbr[f], f});
        };
        for (int c = 0; c < 3; c++) bump(other_face(mesh, root, c));

        while (!pq.empty()) {
            auto [score, f] = pq.top();
            pq.pop();
            if (placed[f] || is_branch[f]) continue;
            if (score != n_pnbr[f]) continue;  // stale

            for (int c = 0; c < 3; c++) {
                int g = other_face(mesh, f, c);
                if (g < 0 || !placed[g] || is_branch[g]) continue;
                int va = mesh.F(f, c);
                int cg = corner_of(mesh, g, va);
                if (cg < 0) continue;
                double fu = ftc.alpha_psi(f, c)  * kInvPi;
                double fv = ftc.alpha_phi(f, c)  * kInvPi;
                double gu = ftc.alpha_psi(g, cg) * kInvPi + off[g][0];
                double gv = ftc.alpha_phi(g, cg) * kInvPi + off[g][1];
                off[f][0] = (int)std::llround(gu - fu);
                off[f][1] = (int)std::llround(gv - fv);
                placed[f] = true;
                break;
            }
            if (!placed[f]) continue;
            for (int c = 0; c < 3; c++) bump(other_face(mesh, f, c));
        }
    }

    // --- Branch faces: walk the N-gon cover cell, pick the lap whose
    // corner α best aligns with a placed neighbour, store (u, v) at
    // the three base corners and at the centroid.
    //
    // NOTE: the (u, v) placed here are a placeholder — they are NOT
    // the geometrically correct cone parametrization. The right
    // construction (Stripe Patterns 2015 §4.3 lifted to the 4-fold
    // cover) is `compute_branch_subcell_uv_halfloop` above; it
    // produces sub-chart data with a non-identity transition on one
    // closing radial, which the legacy lattice-grid extractor and
    // the current GUI grid quantity can't consume without mesh
    // subdivision. Branch quads are dropped by purify_quads anyway,
    // so this placeholder doesn't reach the final mesh.
    std::vector<std::array<Eigen::Vector2d, 3>> bc_uv(mesh.nF);
    std::vector<Eigen::Vector2d> bc_center(mesh.nF, Eigen::Vector2d::Zero());
    std::vector<bool> branch_placed(mesh.nF, false);

    for (int f = 0; f < mesh.nF; f++) {
        if (!is_branch[f]) continue;

        int anchor_c = -1, anchor_g = -1, anchor_cg = -1;
        for (int c = 0; c < 3; c++) {
            int g = other_face(mesh, f, c);
            if (g < 0 || is_branch[g] || !placed[g]) continue;
            int va = mesh.F(f, c);
            int cg = corner_of(mesh, g, va);
            if (cg < 0) continue;
            anchor_c = c; anchor_g = g; anchor_cg = cg;
            break;
        }
        if (anchor_c < 0) continue;

        double target_u = ftc.alpha_psi(anchor_g, anchor_cg) * kInvPi
                          + off[anchor_g][0];
        double target_v = ftc.alpha_phi(anchor_g, anchor_cg) * kInvPi
                          + off[anchor_g][1];

        // N = 3·n_laps edges on the cover cycle. n_laps is the order of
        // the sheet-shift permutation around f: 4 for ±1/4 singularities,
        // 2 for ±1/2 (k_sum ≡ 2 mod 4).
        int k_sum = 0;
        for (int c = 0; c < 3; c++) {
            int va = mesh.F(f, c), vb = mesh.F(f, (c + 1) % 3);
            k_sum += directed_k(mesh, sp.k_shift, va, vb);
        }
        int k_mod = ((k_sum % 4) + 4) % 4;
        int n_laps = (k_mod == 2) ? 2 : 4;

        // lap_uv[family][lap][corner] is α / (2π) at that cover vertex.
        // Family 0 starts sheet 0 (ψ side), family 1 starts sheet 1 (φ side).
        std::array<std::vector<std::array<double, 3>>, 2> lap_uv;
        for (int family = 0; family < 2; family++) {
            lap_uv[family].assign(n_laps, {0.0, 0.0, 0.0});
            int c_cur = 0, s_cur = family;
            int va0 = mesh.F(f, 0);
            double alpha = std::arg(Y_at(psi[va0], phi[va0], s_cur));
            for (int lap = 0; lap < n_laps; lap++) {
                lap_uv[family][lap][0] = alpha * kInvPi;
                for (int c = 0; c < 3; c++) {
                    int va = mesh.F(f, c_cur);
                    int vb = mesh.F(f, (c_cur + 1) % 3);
                    int k_ab = directed_k(mesh, sp.k_shift, va, vb);
                    int s_next = ((s_cur + k_ab) % 4 + 4) % 4;
                    double omega_val = omega_halfedge(omega, f, c_cur, s_cur);
                    Complex Y_from = Y_at(psi[va], phi[va], s_cur);
                    Complex Y_to   = Y_at(psi[vb], phi[vb], s_next);
                    Complex q = std::exp(Complex(0, omega_val)) * Y_from / Y_to;
                    double sigma = omega_val - std::arg(q);
                    alpha += sigma;
                    c_cur = (c_cur + 1) % 3;
                    s_cur = s_next;
                    if (c < 2)
                        lap_uv[family][lap][c + 1] = alpha * kInvPi;
                }
            }
        }

        int best_lap = 0;
        double best_resid = 1e30;
        int best_off_u = 0, best_off_v = 0;
        for (int lap = 0; lap < n_laps; lap++) {
            double a_u = lap_uv[0][lap][anchor_c];
            double a_v = lap_uv[1][lap][anchor_c];
            int s_u = (int)std::llround(target_u - a_u);
            int s_v = (int)std::llround(target_v - a_v);
            double r_u = target_u - a_u - s_u;
            double r_v = target_v - a_v - s_v;
            double dist = r_u * r_u + r_v * r_v;
            if (dist < best_resid) {
                best_resid = dist;
                best_lap = lap;
                best_off_u = s_u;
                best_off_v = s_v;
            }
        }

        for (int c = 0; c < 3; c++)
            bc_uv[f][c] = Eigen::Vector2d(
                lap_uv[0][best_lap][c] + best_off_u,
                lap_uv[1][best_lap][c] + best_off_v);

        double sum_u = 0, sum_v = 0;
        for (int lap = 0; lap < n_laps; lap++)
            for (int c = 0; c < 3; c++) {
                sum_u += lap_uv[0][lap][c];
                sum_v += lap_uv[1][lap][c];
            }
        int N = 3 * n_laps;
        bc_center[f] = Eigen::Vector2d(
            sum_u / N + best_off_u,
            sum_v / N + best_off_v);
        branch_placed[f] = true;
    }

    // --- Emit placements.
    std::vector<PlacementTri> out;
    out.reserve(mesh.nF * 2);

    for (int f = 0; f < mesh.nF; f++) {
        if (placed[f]) {
            PlacementTri t;
            t.base_face = f;
            for (int c = 0; c < 3; c++) {
                t.uv[c] = Eigen::Vector2d(
                    ftc.alpha_psi(f, c) * kInvPi + off[f][0],
                    ftc.alpha_phi(f, c) * kInvPi + off[f][1]);
                t.xyz[c] = mesh.V.row(mesh.F(f, c)).transpose();
            }
            out.push_back(std::move(t));
        } else if (branch_placed[f]) {
            Eigen::Vector3d centroid_3d =
                (mesh.V.row(mesh.F(f, 0))
                 + mesh.V.row(mesh.F(f, 1))
                 + mesh.V.row(mesh.F(f, 2))).transpose() / 3.0;
            for (int c = 0; c < 3; c++) {
                int cn = (c + 1) % 3;
                PlacementTri t;
                t.uv[0] = bc_uv[f][c];
                t.uv[1] = bc_uv[f][cn];
                t.uv[2] = bc_center[f];
                t.xyz[0] = mesh.V.row(mesh.F(f, c)).transpose();
                t.xyz[1] = mesh.V.row(mesh.F(f, cn)).transpose();
                t.xyz[2] = centroid_3d;
                t.base_face = f;
                t.branch_face = f;
                t.branch_corner = c;
                out.push_back(std::move(t));
            }
        }
    }
    return out;
}

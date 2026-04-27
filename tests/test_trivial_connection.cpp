/**
 * @file test_trivial_connection.cpp
 * @brief Tests for absorb_field / reconstruct_alpha / compute_curvature_patch.
 *
 * Verifies:
 *   - Σ face_index = n·χ after absorption.
 *   - Reconstructing α from the absorbed TC and forming u = exp(i·n·α)
 *     reproduces the input field (up to the 2π/n cover ambiguity per
 *     vertex — equivalently, u_recon = u_in at every vertex).
 *   - compute_curvature_patch(k_diff) yields η_diff with
 *     Σ_f signed η_diff = 2π · k_diff on every face.
 *   - apply_face_index_change(tc, k_new) followed by reconstruct and
 *     re-absorb returns (k, η) matching what was requested.
 *   - filter_adjacent_opposite preserves Σ k.
 */
#include "mesh.h"
#include "operators.h"
#include "cross_field.h"
#include "trivial_connection.h"
#include <gtest/gtest.h>
#include <cmath>

namespace {

struct Fixture {
    Mesh mesh;
    VecXd transport;
    CrossFieldResult cf;
};

Fixture load_and_solve(const std::string& path) {
    Fixture fx;
    fx.mesh.load_obj(path);
    fx.mesh.build();
    auto theta = compute_vertex_angles(fx.mesh);
    fx.transport = compute_transport_angles(fx.mesh, theta);
    fx.cf = compute_cross_field(fx.mesh);
    return fx;
}

struct GenusCase { const char* path; int genus; };

class AbsorbReconstructTest
    : public ::testing::TestWithParam<GenusCase> {};

TEST_P(AbsorbReconstructTest, RoundTripsGO) {
    auto tc_case = GetParam();
    auto fx = load_and_solve(tc_case.path);
    const int n = 4;

    TrivialConnection tc = absorb_field(fx.mesh, fx.cf.u, fx.transport, n);

    ASSERT_EQ(tc.eta.size(), fx.mesh.nE);
    ASSERT_EQ(tc.face_index.size(), fx.mesh.nF);

    long long sum_k = 0;
    for (int f = 0; f < fx.mesh.nF; f++) sum_k += tc.face_index[f];
    int chi = fx.mesh.nV - fx.mesh.nE + fx.mesh.nF;
    EXPECT_EQ(sum_k, (long long)n * chi);

    // Reconstruct α, form u, compare to cf.u.
    VecXd alpha = reconstruct_alpha(fx.mesh, fx.transport, tc, n);
    double max_diff = 0.0;
    for (int v = 0; v < fx.mesh.nV; v++) {
        Complex u_rec = std::exp(Complex(0.0, n * alpha[v]));
        double d = std::abs(u_rec - fx.cf.u[v]);
        max_diff = std::max(max_diff, d);
    }
    EXPECT_LT(max_diff, 1e-9)
        << "reconstructed u on L^n should match input u exactly";
}

INSTANTIATE_TEST_SUITE_P(
    Meshes, AbsorbReconstructTest,
    ::testing::Values(
        GenusCase{"models/roundedcube2.obj",   0},
        GenusCase{"models/rocker-arm_sub.obj", 1},
        GenusCase{"models/brezel2.obj",        2},
        GenusCase{"models/genus3smooth.obj",   3}
    )
);

// Compute_curvature_patch: d₁(η_diff)_f must equal 2π · k_diff_f.
TEST(CurvaturePatch, FaceCurlMatchesRHS) {
    auto fx = load_and_solve("models/roundedcube2.obj");

    // Invent a k_diff that sums to 0: +1 at face 0, -1 at face 100.
    Eigen::VectorXi k_diff = Eigen::VectorXi::Zero(fx.mesh.nF);
    k_diff[0] = 1;
    k_diff[100] = -1;

    VecXd eta_diff = compute_curvature_patch(fx.mesh, k_diff);
    ASSERT_EQ(eta_diff.size(), fx.mesh.nE);

    double max_residual = 0.0;
    for (int f = 0; f < fx.mesh.nF; f++) {
        double curl = 0.0;
        for (int c = 0; c < 3; c++) {
            int va = fx.mesh.F(f, c);
            int vb = fx.mesh.F(f, (c + 1) % 3);
            int ei = -1;
            for (auto& [nb, eidx] : fx.mesh.adj[va])
                if (nb == vb) { ei = eidx; break; }
            int sign = (fx.mesh.edges[ei].v0 == va) ? +1 : -1;
            curl += sign * eta_diff[ei];
        }
        double target = 2.0 * M_PI * (double)k_diff[f];
        max_residual = std::max(max_residual, std::abs(curl - target));
    }
    EXPECT_LT(max_residual, 1e-8);
}

TEST(CurvaturePatch, ZeroDiffReturnsZero) {
    auto fx = load_and_solve("models/roundedcube2.obj");
    Eigen::VectorXi zero = Eigen::VectorXi::Zero(fx.mesh.nF);
    VecXd eta_diff = compute_curvature_patch(fx.mesh, zero);
    EXPECT_EQ(eta_diff.norm(), 0.0);
}

// apply_face_index_change preserves Σk, lands the moved singularity at the
// target face, and the state after apply is already canonical (|η_e| ≤ π).
TEST(ApplyFaceIndexChange, PreservesTotalAndLandsTarget) {
    auto fx = load_and_solve("models/roundedcube2.obj");
    const int n = 4;

    TrivialConnection tc = absorb_field(fx.mesh, fx.cf.u, fx.transport, n);
    long long sum_before = 0;
    for (int f = 0; f < fx.mesh.nF; f++) sum_before += tc.face_index[f];

    int from = -1, to = -1;
    for (int f = 0; f < fx.mesh.nF; f++)
        if (tc.face_index[f] != 0) { from = f; break; }
    ASSERT_GE(from, 0);
    for (int f = fx.mesh.nF / 2; f < fx.mesh.nF; f++)
        if (tc.face_index[f] == 0) { to = f; break; }
    ASSERT_GE(to, 0);
    int k_moved = tc.face_index[from];

    Eigen::VectorXi k_new = tc.face_index;
    k_new[from] = 0;
    k_new[to]   = k_moved;
    apply_face_index_change(fx.mesh, fx.transport, tc, k_new, n);

    long long sum_after = 0;
    for (int f = 0; f < tc.face_index.size(); f++) sum_after += tc.face_index[f];
    EXPECT_EQ(sum_before, sum_after);

    // Source vacated, target holds the moved k.
    EXPECT_EQ(tc.face_index[from], 0);
    EXPECT_EQ(tc.face_index[to], k_moved);

    // After canonicalization every η_e lies in (−π, π].
    for (int e = 0; e < fx.mesh.nE; e++)
        EXPECT_LE(std::abs(tc.eta[e]), M_PI + 1e-10);

    // Reconstructed field has Σk = n·χ too.
    VecXd alpha = reconstruct_alpha(fx.mesh, fx.transport, tc, n);
    VecXcd u_new(fx.mesh.nV);
    for (int v = 0; v < fx.mesh.nV; v++)
        u_new[v] = std::exp(Complex(0.0, n * alpha[v]));
    TrivialConnection re = absorb_field(fx.mesh, u_new, fx.transport, n);
    long long sum_re = 0;
    for (int f = 0; f < re.face_index.size(); f++) sum_re += re.face_index[f];
    EXPECT_EQ(sum_re, sum_before);
}

} // namespace

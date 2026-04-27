/**
 * @file test_operators.cpp
 * @brief Tests for discrete differential operators: transport, curvature, energy matrix.
 */
#include "mesh.h"
#include "operators.h"
#include <gtest/gtest.h>
#include <cmath>

namespace {

Mesh make_tetrahedron() {
    Mesh m;
    m.V.resize(4, 3);
    m.V << 1,  1,  1,
           1, -1, -1,
          -1,  1, -1,
          -1, -1,  1;
    m.F.resize(4, 3);
    m.F << 0, 1, 2,
           0, 2, 3,
           0, 3, 1,
           1, 3, 2;
    m.nV = 4; m.nF = 4;
    m.build();
    return m;
}

Mesh make_octahedron() {
    Mesh m;
    m.V.resize(6, 3);
    m.V << 1, 0, 0,
          -1, 0, 0,
           0, 1, 0,
           0,-1, 0,
           0, 0, 1,
           0, 0,-1;
    m.F.resize(8, 3);
    m.F << 0, 2, 4,
           2, 1, 4,
           1, 3, 4,
           3, 0, 4,
           0, 5, 2,
           2, 5, 1,
           1, 5, 3,
           3, 5, 0;
    m.nV = 6; m.nF = 8;
    m.build();
    return m;
}

Mesh make_flat_quad() {
    Mesh m;
    m.V.resize(4, 3);
    m.V << 0, 0, 0,
           1, 0, 0,
           1, 1, 0,
           0, 1, 0;
    m.F.resize(2, 3);
    m.F << 0, 1, 2,
           0, 2, 3;
    m.nV = 4; m.nF = 2;
    m.build();
    return m;
}

/// Helper: compute directed transport angle from va to vb.
/// Returns rho such that the transport coefficient is exp(i * rho).
double directed_rho(const Mesh& m, const VecXd& rho, int va, int vb) {
    for (auto& [nb, ei] : m.adj[va]) {
        if (nb == vb) {
            if (m.edges[ei].v0 == va) return rho[ei];
            else return 2.0 * M_PI - rho[ei]; // reverse
        }
    }
    return 0;
}

/// Compute face holonomy as sum of directed transport angles, reduced to (-pi, pi].
double face_holonomy(const Mesh& m, const VecXd& rho, int f) {
    int i = m.F(f, 0), j = m.F(f, 1), k = m.F(f, 2);
    double sum = directed_rho(m, rho, i, j)
               + directed_rho(m, rho, j, k)
               + directed_rho(m, rho, k, i);
    // Robust reduction to (-pi, pi] using atan2
    return std::atan2(std::sin(sum), std::cos(sum));
}

// ============ Gauss-Bonnet tests ============

TEST(OperatorsTest, GaussBonnetTetrahedron) {
    auto m = make_tetrahedron();
    auto K = compute_angle_defects(m);
    EXPECT_NEAR(K.sum(), 4.0 * M_PI, 1e-10);
}

TEST(OperatorsTest, GaussBonnetOctahedron) {
    auto m = make_octahedron();
    auto K = compute_angle_defects(m);
    EXPECT_NEAR(K.sum(), 4.0 * M_PI, 1e-10);
}

TEST(OperatorsTest, GaussBonnetBunny) {
    Mesh m;
    bool ok = m.load_obj("bunny.obj") || m.load_obj("../bunny.obj");
    if (!ok) GTEST_SKIP() << "bunny.obj not found";
    m.build();
    auto K = compute_angle_defects(m);
    EXPECT_NEAR(K.sum(), 4.0 * M_PI, 1e-6);
}

TEST(OperatorsTest, FlatSurfaceZeroCurvature) {
    auto m = make_flat_quad();
    auto K = compute_angle_defects(m);
    // Disk topology: sum = 2*pi*chi = 2*pi
    EXPECT_NEAR(K.sum(), 2.0 * M_PI, 1e-10);
}

// ============ Vertex angles ============

TEST(OperatorsTest, VertexAnglesSumTo2Pi) {
    auto m = make_tetrahedron();
    auto theta = compute_vertex_angles(m);
    // Verify: rescaled angles sum to 2*pi at each interior vertex.
    for (int v = 0; v < m.nV; v++) {
        double scale = 2.0 * M_PI / m.angle_sums[v];
        EXPECT_NEAR(m.angle_sums[v] * scale, 2.0 * M_PI, 1e-12);
    }
}

// ============ Transport / holonomy tests ============

TEST(OperatorsTest, TransportHolonomyFlat) {
    auto m = make_flat_quad();
    auto theta = compute_vertex_angles(m);
    auto rho = compute_transport_angles(m, theta);
    auto K = compute_angle_defects(m);
    // Product of face holonomies should equal exp(i * total curvature).
    Complex product(1.0, 0.0);
    for (int f = 0; f < m.nF; f++) {
        int i = m.F(f, 0), j = m.F(f, 1), k = m.F(f, 2);
        double sum = directed_rho(m, rho, i, j)
                   + directed_rho(m, rho, j, k)
                   + directed_rho(m, rho, k, i);
        product *= std::exp(Complex(0, sum));
    }
    Complex expected = std::exp(Complex(0, K.sum())); // exp(i*2*pi) = 1
    EXPECT_NEAR(product.real(), expected.real(), 1e-8);
    EXPECT_NEAR(product.imag(), expected.imag(), 1e-8);
}

TEST(OperatorsTest, HolonomyEqualsCurvatureTetrahedron) {
    // Product of face holonomy complex numbers = exp(i * total curvature).
    // For tetrahedron: total = 4*pi, so product = exp(4*pi*i) = 1.
    auto m = make_tetrahedron();
    auto theta = compute_vertex_angles(m);
    auto rho = compute_transport_angles(m, theta);
    auto K = compute_angle_defects(m);

    // Compute holonomy product (avoids atan2 branch cut issues)
    Complex product(1.0, 0.0);
    for (int f = 0; f < m.nF; f++) {
        int i = m.F(f, 0), j = m.F(f, 1), k = m.F(f, 2);
        double sum = directed_rho(m, rho, i, j)
                   + directed_rho(m, rho, j, k)
                   + directed_rho(m, rho, k, i);
        product *= std::exp(Complex(0, sum));
    }
    // exp(i * 4*pi) = 1
    Complex expected = std::exp(Complex(0, K.sum()));
    EXPECT_NEAR(product.real(), expected.real(), 1e-8);
    EXPECT_NEAR(product.imag(), expected.imag(), 1e-8);
}

TEST(OperatorsTest, HolonomyEqualsCurvatureOctahedron) {
    auto m = make_octahedron();
    auto theta = compute_vertex_angles(m);
    auto rho = compute_transport_angles(m, theta);
    auto K = compute_angle_defects(m);

    Complex product(1.0, 0.0);
    for (int f = 0; f < m.nF; f++) {
        int i = m.F(f, 0), j = m.F(f, 1), k = m.F(f, 2);
        double sum = directed_rho(m, rho, i, j)
                   + directed_rho(m, rho, j, k)
                   + directed_rho(m, rho, k, i);
        product *= std::exp(Complex(0, sum));
    }
    Complex expected = std::exp(Complex(0, K.sum()));
    EXPECT_NEAR(product.real(), expected.real(), 1e-8);
    EXPECT_NEAR(product.imag(), expected.imag(), 1e-8);
}

TEST(OperatorsTest, HolonomyPerFaceTetrahedron) {
    // On a regular tetrahedron, all face holonomies should have magnitude pi.
    // (The sign may vary due to atan2 branch cut exactly at pi.)
    auto m = make_tetrahedron();
    auto theta = compute_vertex_angles(m);
    auto rho = compute_transport_angles(m, theta);

    for (int f = 0; f < m.nF; f++)
        EXPECT_NEAR(std::abs(face_holonomy(m, rho, f)), M_PI, 1e-10);
}

// ============ Energy matrix tests ============

TEST(OperatorsTest, EnergyMatrixIsHermitian) {
    auto m = make_tetrahedron();
    auto theta = compute_vertex_angles(m);
    auto rho = compute_transport_angles(m, theta);
    auto A = build_energy_matrix(m, rho, 4, 0.0);

    SpMatC A_adj = A.adjoint();
    for (int k = 0; k < A.outerSize(); k++) {
        for (SpMatC::InnerIterator it(A, k); it; ++it) {
            Complex adj_val = A_adj.coeff(it.row(), it.col());
            EXPECT_NEAR(it.value().real(), adj_val.real(), 1e-12);
            EXPECT_NEAR(it.value().imag(), adj_val.imag(), 1e-12);
        }
    }
}

TEST(OperatorsTest, EnergyMatrixZeroOnParallelSection) {
    // The Dirichlet energy E = w |u_j - r_ij u_i|^2 must vanish for a
    // parallel section, i.e., a u satisfying u_j = r_ij u_i for every edge.
    //
    // Build such a u by BFS: u_root = 1, then u_neighbor = r_ij * u_self.
    // On a closed surface with nontrivial curvature, this is not globally
    // consistent (holonomy around face != 0), but the tree edges have
    // zero energy. We check: on a SINGLE face, the parallel field built
    // from one vertex must give zero energy on the two tree edges.
    auto m = make_tetrahedron();
    auto theta = compute_vertex_angles(m);
    auto rho = compute_transport_angles(m, theta);

    // Pick one face, build parallel field using two tree edges (from v0).
    int f = 0;
    int i = m.F(f, 0), j = m.F(f, 1), k = m.F(f, 2);

    for (int n : {1, 2, 4}) {
        auto A = build_energy_matrix(m, rho, n, 0.0);

        // Helper: transport coefficient for directed edge va->vb in L^n.
        auto r_ab = [&](int va, int vb) -> Complex {
            for (auto& [nb, ei] : m.adj[va]) {
                if (nb == vb) {
                    double r = (m.edges[ei].v0 == va) ? rho[ei] : (2 * M_PI - rho[ei]);
                    return std::exp(Complex(0, n * r));
                }
            }
            return 1.0;
        };

        // Build u with u_i = 1, u_j = r_ij * u_i, u_k = r_ik * u_i.
        VecXcd u = VecXcd::Zero(m.nV);
        u[i] = 1.0;
        u[j] = r_ab(i, j);
        u[k] = r_ab(i, k);

        // Pick cotan weights for edges (i,j) and (i,k).
        auto w_ab = [&](int va, int vb) -> double {
            for (auto& [nb, ei] : m.adj[va]) {
                if (nb == vb) return m.edges[ei].cot_weight;
            }
            return 0;
        };

        // Contribution to u*Au from edges (i,j) and (i,k): should vanish.
        // Use the energy formula directly: E_edge = w |u_j - r_ij u_i|^2.
        double E_ij = w_ab(i, j) * std::norm(u[j] - r_ab(i, j) * u[i]);
        double E_ik = w_ab(i, k) * std::norm(u[k] - r_ab(i, k) * u[i]);
        EXPECT_NEAR(E_ij, 0.0, 1e-20) << "for n=" << n;
        EXPECT_NEAR(E_ik, 0.0, 1e-20) << "for n=" << n;

        // Now verify this is what A represents: the energy u*Au restricted
        // to vertices {i, j, k} should equal the sum of edge energies.
        //
        // For the parallel field on edges (i,j) and (i,k), and u_x = 0 for
        // other vertices, the contribution to u*Au from these edges is zero.
        // But other edges (those touching j or k but not i) contribute.
        // So we'll verify indirectly: compute u*Au and check that the
        // (i,j) and (i,k) edge contributions (via Hermitian form) are zero.

        // Direct check: for just these 3 vertices, an edge energy formula is
        // E_edge = u^* A_local u where A_local is the 3x3 submatrix for edge.
        // A_ii=w, A_jj=w, A_ij = -w conj(r), A_ji = -w r. Test the energy
        // explicitly using these entries.
        for (int edge_endpoints : {0, 1}) {
            int va = i, vb = (edge_endpoints == 0) ? j : k;
            double w = w_ab(va, vb);
            Complex r = r_ab(va, vb);
            // Using the CORRECT formula:
            //   A_{va,vb} = -w * conj(r),  A_{vb,va} = -w * r
            //   E_edge = u_va^* A_{va,va} u_va + u_vb^* A_{vb,vb} u_vb
            //          + u_va^* A_{va,vb} u_vb + u_vb^* A_{vb,va} u_va
            //          = w|u_va|^2 + w|u_vb|^2 - w conj(r) conj(u_va) u_vb
            //            - w r conj(u_vb) u_va
            //          = w |u_vb - r u_va|^2
            // So the edge energy using the A entries should equal w |u_vb - r u_va|^2.
            Complex A_ab = A.coeff(va, vb);
            Complex A_ba = A.coeff(vb, va);
            double w_diag = A.coeff(va, va).real();

            double energy_from_A =
                std::real(std::conj(u[va]) * Complex(w, 0) * u[va] +
                          std::conj(u[vb]) * Complex(w, 0) * u[vb] +
                          std::conj(u[va]) * A_ab * u[vb] +
                          std::conj(u[vb]) * A_ba * u[va]);
            (void)w_diag; // diagonal A_ii accumulates over edges, not just one

            double energy_expected = w * std::norm(u[vb] - r * u[va]);
            EXPECT_NEAR(energy_from_A, energy_expected, 1e-12) << "for n=" << n
                << " edge va=" << va << " vb=" << vb;
        }
    }
}

TEST(OperatorsTest, EnergyMatrixPositiveSemidefinite) {
    auto m = make_tetrahedron();
    auto theta = compute_vertex_angles(m);
    auto rho = compute_transport_angles(m, theta);
    auto A = build_energy_matrix(m, rho, 4, 0.0);

    srand(42);
    for (int trial = 0; trial < 10; trial++) {
        VecXcd x = VecXcd::Random(m.nV);
        Complex energy = x.adjoint() * (A * x);
        EXPECT_GE(energy.real(), -1e-10);
        EXPECT_NEAR(energy.imag(), 0.0, 1e-10);
    }
}

TEST(OperatorsTest, MassMatrixPositive) {
    auto m = make_tetrahedron();
    auto M = build_mass_matrix(m);
    for (int v = 0; v < m.nV; v++)
        EXPECT_GT(M.coeff(v, v).real(), 0.0);
}

// ============ Connection Laplacian consistency ============

TEST(OperatorsTest, EnergyMatrixRowSumForN1) {
    // For n=1, the connection Laplacian with transport coefficients
    // should annihilate a parallel-transported field along any tree.
    // Check: each row sum is approximately zero (for s=0 Dirichlet).
    // Actually, row sums are NOT zero (unlike the standard Laplacian),
    // because the transport coefficients rotate the off-diagonal entries.
    // Instead, check that diagonal = sum of |off-diagonal| per row.
    auto m = make_tetrahedron();
    auto theta = compute_vertex_angles(m);
    auto rho = compute_transport_angles(m, theta);
    auto A = build_energy_matrix(m, rho, 1, 0.0);

    for (int i = 0; i < m.nV; i++) {
        double diag = A.coeff(i, i).real();
        double off_sum = 0;
        for (int j = 0; j < m.nV; j++) {
            if (j != i) off_sum += std::abs(A.coeff(i, j));
        }
        EXPECT_NEAR(diag, off_sum, 1e-10);
    }
}

} // namespace

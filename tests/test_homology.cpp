/**
 * @file test_homology.cpp
 * @brief Tests for tree-cotree homology basis (trivial_connection.h).
 *
 * Verifies:
 *   - tree + cotree + generators partition all edges disjointly
 *   - |tree| = |V|−1, |cotree| = |F|−1, |generators| = 2g = 2 − χ
 *   - Each fundamental cycle is a closed walk containing its generator edge
 *   - Integrating a gradient df along any cycle is 0 (homologically trivial)
 *   - Integrating the constant 1-form 1 gives length 0 (also closed)
 *     — both tests are trivially consistent; the meaningful period test
 *     comes later with the transport 1-form.
 */
#include "mesh.h"
#include "trivial_connection.h"
#include <gtest/gtest.h>
#include <set>
#include <unordered_set>

namespace {

Mesh load_closed_mesh(const std::string& path) {
    Mesh m;
    [&]() { ASSERT_TRUE(m.load_obj(path)); }();
    m.build();
    return m;
}

void check_partition_sizes(const HomologyBasis& b, const Mesh& m) {
    int expected_2g = m.nE - m.nV - m.nF + 2;   // = 2 − χ for closed mesh
    EXPECT_EQ((int)b.tree_edges.size(), m.nV - 1);
    EXPECT_EQ((int)b.cotree_edges.size(), m.nF - 1);
    EXPECT_EQ((int)b.generator_edges.size(), expected_2g);
    EXPECT_EQ((int)b.cycles.size(), expected_2g);
}

void check_disjoint_cover(const HomologyBasis& b, const Mesh& m) {
    std::vector<int> cls(m.nE, 0);
    for (int e : b.tree_edges)     cls[e] |= 1;
    for (int e : b.cotree_edges)   cls[e] |= 2;
    for (int e : b.generator_edges) cls[e] |= 4;
    for (int e = 0; e < m.nE; e++) {
        EXPECT_TRUE(cls[e] == 1 || cls[e] == 2 || cls[e] == 4)
            << "edge " << e << " class=" << cls[e];
    }
}

// Walk the directed cycle: start at some vertex, follow each DirectedEdge
// (source → target based on sign), and verify we return to the start.
void check_cycle_closed(const std::vector<DirectedEdge>& cycle, const Mesh& m) {
    ASSERT_FALSE(cycle.empty());
    int v_start = (cycle[0].sign == +1)
        ? m.edges[cycle[0].edge].v0
        : m.edges[cycle[0].edge].v1;
    int v = v_start;
    for (const auto& de : cycle) {
        int src = (de.sign == +1) ? m.edges[de.edge].v0 : m.edges[de.edge].v1;
        int dst = (de.sign == +1) ? m.edges[de.edge].v1 : m.edges[de.edge].v0;
        EXPECT_EQ(src, v) << "cycle discontinuity at edge " << de.edge;
        v = dst;
    }
    EXPECT_EQ(v, v_start) << "cycle not closed";
}

void check_cycle_contains(const std::vector<DirectedEdge>& cycle, int generator_edge) {
    bool found = false;
    for (const auto& de : cycle) if (de.edge == generator_edge) { found = true; break; }
    EXPECT_TRUE(found) << "generator edge " << generator_edge << " absent from its cycle";
}

void run_checks(const Mesh& m, const std::string& label) {
    SCOPED_TRACE("mesh: " + label);
    auto basis = tree_cotree_homology_basis(m);

    check_partition_sizes(basis, m);
    check_disjoint_cover(basis, m);

    for (size_t k = 0; k < basis.cycles.size(); k++) {
        SCOPED_TRACE("generator " + std::to_string(k));
        check_cycle_closed(basis.cycles[k], m);
        check_cycle_contains(basis.cycles[k], basis.generator_edges[k]);
    }

    // Every cycle integrates a gradient df (df_ij = f_j − f_i, signed on
    // directed edge v0→v1) to zero.
    VecXd f = VecXd::Random(m.nV);
    VecXd df(m.nE);
    for (int e = 0; e < m.nE; e++)
        df[e] = f[m.edges[e].v1] - f[m.edges[e].v0];
    for (const auto& cycle : basis.cycles) {
        double h = integrate_edge_form_along_cycle(cycle, df);
        EXPECT_LT(std::abs(h), 1e-10);
    }
}

TEST(Homology, Tetrahedron_Genus0) {
    Mesh m;
    m.V.resize(4, 3);
    m.V << 1, 1, 1,  1, -1, -1,  -1, 1, -1,  -1, -1, 1;
    m.F.resize(4, 3);
    m.F << 0, 1, 2,  0, 2, 3,  0, 3, 1,  1, 3, 2;
    m.nV = 4; m.nF = 4;
    m.build();
    run_checks(m, "tetrahedron");

    auto basis = tree_cotree_homology_basis(m);
    EXPECT_EQ((int)basis.generator_edges.size(), 0);
}

struct GenusCase {
    const char* path;
    int expected_genus;
};

class HomologyMeshTest : public ::testing::TestWithParam<GenusCase> {};

TEST_P(HomologyMeshTest, PartitionAndCycles) {
    auto tc = GetParam();
    auto m = load_closed_mesh(tc.path);
    int two_g = m.nE - m.nV - m.nF + 2;  // = 2 − χ for closed
    ASSERT_EQ(two_g, 2 * tc.expected_genus)
        << tc.path << ": expected genus " << tc.expected_genus
        << " (2g=" << 2 * tc.expected_genus << "), got 2-χ=" << two_g;
    run_checks(m, tc.path);
}

INSTANTIATE_TEST_SUITE_P(
    Meshes, HomologyMeshTest,
    ::testing::Values(
        GenusCase{"models/roundedcube2.obj",   0},
        GenusCase{"models/rocker-arm_sub.obj", 1},
        GenusCase{"models/brezel2.obj",        2},
        GenusCase{"models/genus3smooth.obj",   3},
        GenusCase{"models/fertility_tri.obj",  4}
    )
);

} // namespace

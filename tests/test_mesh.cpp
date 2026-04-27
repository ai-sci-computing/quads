/**
 * @file test_mesh.cpp
 * @brief Tests for mesh data structure: loading, edge building, angles, areas.
 */
#include "mesh.h"
#include <gtest/gtest.h>
#include <cmath>
#include <fstream>

namespace {

/// Create a single equilateral triangle mesh in the xy-plane.
Mesh make_single_triangle() {
    Mesh m;
    m.V.resize(3, 3);
    m.V << 0, 0, 0,
           1, 0, 0,
           0.5, std::sqrt(3.0)/2.0, 0;
    m.F.resize(1, 3);
    m.F << 0, 1, 2;
    m.nV = 3;
    m.nF = 1;
    m.build();
    return m;
}

/// Create a regular tetrahedron mesh (closed surface, genus 0, chi=2).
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
    m.nV = 4;
    m.nF = 4;
    m.build();
    return m;
}

/// Create a flat plane: two triangles forming a unit square.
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
    m.nV = 4;
    m.nF = 2;
    m.build();
    return m;
}

/// Create a regular octahedron (closed, genus 0, chi=2).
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
    m.nV = 6;
    m.nF = 8;
    m.build();
    return m;
}

// ============ Mesh topology tests ============

TEST(MeshTest, SingleTriangleTopology) {
    auto m = make_single_triangle();
    EXPECT_EQ(m.nV, 3);
    EXPECT_EQ(m.nF, 1);
    EXPECT_EQ(m.nE, 3);
    // Single triangle: all vertices are boundary
    for (int v = 0; v < 3; v++)
        EXPECT_TRUE(m.is_boundary[v]);
}

TEST(MeshTest, TetrahedronTopology) {
    auto m = make_tetrahedron();
    EXPECT_EQ(m.nV, 4);
    EXPECT_EQ(m.nF, 4);
    EXPECT_EQ(m.nE, 6); // tetrahedron has 6 edges
    // Euler: V - E + F = 4 - 6 + 4 = 2
    EXPECT_EQ(m.nV - m.nE + m.nF, 2);
    // Closed surface: no boundary
    for (int v = 0; v < m.nV; v++)
        EXPECT_FALSE(m.is_boundary[v]);
}

TEST(MeshTest, OctahedronTopology) {
    auto m = make_octahedron();
    EXPECT_EQ(m.nV, 6);
    EXPECT_EQ(m.nF, 8);
    EXPECT_EQ(m.nE, 12);
    EXPECT_EQ(m.nV - m.nE + m.nF, 2);
    for (int v = 0; v < m.nV; v++)
        EXPECT_FALSE(m.is_boundary[v]);
}

TEST(MeshTest, FlatQuadTopology) {
    auto m = make_flat_quad();
    EXPECT_EQ(m.nV, 4);
    EXPECT_EQ(m.nF, 2);
    EXPECT_EQ(m.nE, 5); // 4 boundary + 1 diagonal
}

// ============ Angle tests ============

TEST(MeshTest, EquilateralTriangleAngles) {
    auto m = make_single_triangle();
    // All angles should be pi/3
    for (int c = 0; c < 3; c++)
        EXPECT_NEAR(m.face_angles(0, c), M_PI / 3.0, 1e-12);
}

TEST(MeshTest, AngleSumInTriangle) {
    auto m = make_tetrahedron();
    // Each face: angles should sum to pi
    for (int f = 0; f < m.nF; f++) {
        double sum = m.face_angles(f, 0) + m.face_angles(f, 1) + m.face_angles(f, 2);
        EXPECT_NEAR(sum, M_PI, 1e-12);
    }
}

TEST(MeshTest, RightAngleInSquare) {
    auto m = make_flat_quad();
    // The diagonal splits the square into two right triangles.
    // Each should have one 90-degree angle and two 45-degree angles.
    for (int f = 0; f < 2; f++) {
        double angles[3] = {m.face_angles(f, 0), m.face_angles(f, 1), m.face_angles(f, 2)};
        std::sort(angles, angles + 3);
        EXPECT_NEAR(angles[0], M_PI / 4.0, 1e-12);
        EXPECT_NEAR(angles[1], M_PI / 4.0, 1e-12);
        EXPECT_NEAR(angles[2], M_PI / 2.0, 1e-12);
    }
}

// ============ Area tests ============

TEST(MeshTest, EquilateralTriangleArea) {
    auto m = make_single_triangle();
    double expected = std::sqrt(3.0) / 4.0; // side length 1
    EXPECT_NEAR(m.face_areas[0], expected, 1e-12);
}

TEST(MeshTest, VertexAreasSumToTotalArea) {
    auto m = make_tetrahedron();
    double total_face = m.face_areas.sum();
    double total_vert = m.vertex_areas.sum();
    EXPECT_NEAR(total_face, total_vert, 1e-12);
}

TEST(MeshTest, FlatQuadArea) {
    auto m = make_flat_quad();
    // Two triangles forming a unit square: total area = 1
    EXPECT_NEAR(m.face_areas.sum(), 1.0, 1e-12);
}

// ============ Cotan weight tests ============

TEST(MeshTest, CotanWeightsPositiveForAcute) {
    auto m = make_single_triangle();
    // Equilateral triangle: all angles are pi/3 < pi/2, so cotan weights positive
    // But this is a boundary mesh with single face, so each edge has only one cotan
    for (auto& ed : m.edges) {
        EXPECT_GT(ed.cot_weight, 0.0);
    }
}

TEST(MeshTest, CotanWeightsSymmetry) {
    // For a regular tetrahedron, all edges should have the same cotan weight
    auto m = make_tetrahedron();
    double w0 = m.edges[0].cot_weight;
    for (auto& ed : m.edges)
        EXPECT_NEAR(ed.cot_weight, w0, 1e-10);
}

// ============ Edge adjacency tests ============

TEST(MeshTest, EveryEdgeHasTwoEndpoints) {
    auto m = make_tetrahedron();
    for (auto& ed : m.edges) {
        EXPECT_GE(ed.v0, 0);
        EXPECT_GE(ed.v1, 0);
        EXPECT_LT(ed.v0, ed.v1); // canonical ordering
    }
}

TEST(MeshTest, InteriorEdgeHasTwoFaces) {
    auto m = make_tetrahedron();
    for (auto& ed : m.edges) {
        EXPECT_GE(ed.f0, 0);
        EXPECT_GE(ed.f1, 0); // closed surface: all edges interior
    }
}

TEST(MeshTest, BoundaryEdgeHasOneFace) {
    auto m = make_single_triangle();
    for (auto& ed : m.edges)
        EXPECT_EQ(ed.f1, -1); // single triangle: all edges boundary
}

// ============ OBJ loading test ============

TEST(MeshTest, LoadBunny) {
    Mesh m;
    bool ok = m.load_obj("bunny.obj");
    if (!ok) {
        // Try from build directory
        ok = m.load_obj("../bunny.obj");
    }
    if (ok) {
        m.build();
        EXPECT_EQ(m.nV, 14290);
        EXPECT_EQ(m.nF, 28576);
        // Euler characteristic for genus-0 closed surface: V - E + F = 2
        EXPECT_EQ(m.nV - m.nE + m.nF, 2);
        // No boundary
        bool has_boundary = false;
        for (int v = 0; v < m.nV; v++)
            if (m.is_boundary[v]) has_boundary = true;
        EXPECT_FALSE(has_boundary);
    }
}

} // namespace

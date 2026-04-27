/**
 * @file mesh.h
 * @brief Triangle mesh data structure with adjacency and geometric quantities.
 *
 * Provides OBJ loading and computes all derived mesh data needed for
 * discrete differential geometry: edges, cotan weights, angles, areas,
 * vertex angle sums, and boundary detection.
 */
#pragma once

#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <complex>
#include <string>
#include <vector>

using Complex = std::complex<double>;
using Vec3 = Eigen::Vector3d;
using VecXd = Eigen::VectorXd;
using VecXcd = Eigen::VectorXcd;
using SpMat = Eigen::SparseMatrix<double>;
using SpMatC = Eigen::SparseMatrix<Complex>;
using Triplet = Eigen::Triplet<double>;
using TripletC = Eigen::Triplet<Complex>;

/**
 * @brief Triangle mesh with precomputed geometric and combinatorial data.
 *
 * After calling load_obj() and build(), all derived quantities (edges,
 * cotan weights, angles, areas, adjacency) are available.
 */
struct Mesh {
    /// @name Geometry
    /// @{
    Eigen::MatrixXd V;  ///< Vertex positions, |V| x 3.
    Eigen::MatrixXi F;  ///< Triangle face indices (0-based), |F| x 3.
    int nV = 0;         ///< Number of vertices.
    int nF = 0;         ///< Number of faces.
    int nE = 0;         ///< Number of edges.
    /// @}

    /// @name Edge data
    /// @{
    Eigen::MatrixXi E;  ///< Edge endpoints, |E| x 2, with E(e,0) < E(e,1).

    /**
     * @brief Per-edge geometric and topological data.
     */
    struct EdgeData {
        int v0, v1;        ///< Endpoints (v0 < v1).
        int f0, f1;        ///< Adjacent faces (-1 if boundary).
        double cot_weight; ///< Cotan weight: (cot(alpha) + cot(beta)) / 2.
        double beta0;      ///< Angle opposite to edge in face f0.
        double beta1;      ///< Angle opposite to edge in face f1 (-1 if boundary).
    };
    std::vector<EdgeData> edges; ///< Per-edge data, indexed by edge index.
    /// @}

    /// @name Per-vertex data
    /// @{
    VecXd vertex_areas;            ///< Lumped vertex area (1/3 of incident triangle areas).
    VecXd angle_sums;              ///< Sum of angles at each vertex.
    std::vector<bool> is_boundary; ///< True if vertex is on the boundary.
    /// @}

    /// @name Adjacency
    /// @{
    /// For each vertex: list of (neighbor_vertex, edge_index) pairs.
    std::vector<std::vector<std::pair<int,int>>> adj;
    /// @}

    /// @name Per-face data
    /// @{
    VecXd face_areas;            ///< Triangle areas.
    Eigen::MatrixXd face_angles; ///< Angle at each corner, |F| x 3.
    /// @}

    /**
     * @brief Load a triangle mesh from an OBJ file.
     * @param path Path to the OBJ file.
     * @return True on success.
     */
    bool load_obj(const std::string& path);

    /**
     * @brief Build all derived data structures.
     *
     * Must be called after load_obj(). Computes edges, adjacency,
     * angles, areas, cotan weights, and boundary flags.
     */
    void build();

private:
    void build_edges();
    void compute_angles_and_areas();
    void compute_vertex_data();
};

#include "cross_field.h"
#include "operators.h"
#include "solvers.h"
#include <cmath>
#include <iostream>

CrossFieldResult compute_cross_field(const Mesh& mesh) {
    const int n = 4;
    const double s = 0.0;

    std::cout << "Computing vertex angles...\n";
    auto theta = compute_vertex_angles(mesh);

    std::cout << "Computing transport angles...\n";
    auto transport = compute_transport_angles(mesh, theta);

    std::cout << "Computing Hopf differential...\n";
    auto q2 = compute_hopf_differential(mesh, theta, transport);

    // The Hopf differential Q is a 2-vector field. For cross field alignment
    // (n=4), we need Q^2 — the squared Hopf differential — which is a 4-vector.
    // This aligns cross axes with principal curvature directions.
    VecXcd q(mesh.nV);
    for (int v = 0; v < mesh.nV; v++)
        q[v] = q2[v] * q2[v];

    std::cout << "Building energy matrix (n=" << n << ", s=" << s << ")...\n";
    auto A = build_energy_matrix(mesh, transport, n, s);

    std::cout << "Building mass matrix...\n";
    auto M = build_mass_matrix(mesh);

    // Solve (A - λ_t M) u = M q  (Algorithm 3, Eq. 16).
    // With λ_t = 0 this becomes A u = M q.
    // Add small regularization for stability.
    double eps = 1e-8;
    SpMatC A_reg = A;
    for (int v = 0; v < mesh.nV; v++)
        A_reg.coeffRef(v, v) += Complex(eps * mesh.vertex_areas[v], 0);

    std::cout << "Solving linear system...\n";
    HermSpdSolver solver;
    solver.compute(A_reg);
    if (solver.info() != Eigen::Success) {
        std::cerr << "Factorization failed!\n";
        return {};
    }

    VecXcd rhs = M * q;
    VecXcd u = solver.solve(rhs);
    if (solver.info() != Eigen::Success) {
        std::cerr << "Solve failed!\n";
        return {};
    }

    // Normalize to unit norm per vertex
    for (int v = 0; v < mesh.nV; v++) {
        double norm = std::abs(u[v]);
        if (norm > 1e-15)
            u[v] /= norm;
    }

    std::cout << "Cross field computed.\n";

    // Extract direction angles
    VecXd angles(mesh.nV);
    for (int v = 0; v < mesh.nV; v++)
        angles[v] = std::arg(u[v]) / n;

    // Detect singularities (Eq. 19 of globally optimal paper)
    // For each face, compute the index:
    //   index = 1/(2*pi) * (omega_ij + omega_jk + omega_ki + Omega_ijk)
    // where omega_ij = arg(u_j) - arg(u_i) + n*rho_ij (mod 2*pi to [-pi,pi])
    // and Omega_ijk = n * K_ijk (Gaussian curvature of the face)

    auto angle_defects = compute_angle_defects(mesh);

    // Compute holonomy per face
    CrossFieldResult result;
    result.u = u;
    result.angles = angles;

    // Per-face singularity index via the canonical formula used everywhere
    // else in the project (operators.cpp::compute_field_index). Earlier this
    // function rolled its own version with a sign error on n·ρ, no per-edge
    // wrapping, and a missing tangent-bundle rotation term — which over-counted
    // singularities by orders of magnitude on bent meshes.
    VecXd face_index = compute_field_index(mesh, u, transport, n);

    for (int f = 0; f < mesh.nF; f++) {
        int idx = (int)std::round(face_index[f]);
        if (idx != 0) {
            // Find the vertex with smallest angle (heuristic for location)
            // Actually, singularities are typically assigned to faces or vertices.
            // For visualization, we'll mark all three vertices.
            // Better: assign to vertex with largest angle defect in the face.
            // For now, just record the face centroid via all three vertices.
            for (int c = 0; c < 3; c++) {
                result.singularities.push_back(mesh.F(f, c));
                result.singularity_index.push_back(idx);
            }
        }
    }

    int n_sing = 0;
    for (int f = 0; f < mesh.nF; f++)
        if (std::abs(std::round(face_index[f])) > 0) n_sing++;
    std::cout << "Found " << n_sing << " singular faces\n";

    return result;
}

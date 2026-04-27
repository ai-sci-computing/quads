/**
 * @file operators.cpp
 * @brief Implementation of discrete differential operators for n-direction fields.
 */
#include "operators.h"
#include <cmath>
#include <iostream>

Eigen::MatrixXd compute_vertex_angles(const Mesh& mesh) {
    // Returns theta: |F| x 3 matrix.
    // theta(f, c) = rescaled polar angle of the halfedge from vertex F(f,c)
    //               toward F(f, (c+1)%3), measured in the intrinsic coordinate
    //               system at F(f,c).
    //
    // Algorithm (follows Stripe Patterns paper, Alg. 2):
    //   For each vertex, order incident faces into a fan,
    //   accumulate rescaled angles, assign to each halfedge.

    Eigen::MatrixXd theta = Eigen::MatrixXd::Zero(mesh.nF, 3);

    // Collect per-vertex incident (face, corner) pairs
    std::vector<std::vector<std::pair<int,int>>> vert_corners(mesh.nV);
    for (int f = 0; f < mesh.nF; f++)
        for (int c = 0; c < 3; c++)
            vert_corners[mesh.F(f, c)].push_back({f, c});

    for (int v = 0; v < mesh.nV; v++) {
        auto& corners = vert_corners[v];
        if (corners.empty()) continue;
        int deg = (int)corners.size();

        double scale = 2.0 * M_PI / mesh.angle_sums[v];

        // Order faces into a fan around v.
        // Convention: in face (f,c), the two edges from v go to:
        //   "prev" neighbor = F(f, (c+2)%3)
        //   "next" neighbor = F(f, (c+1)%3)
        // Consecutive faces share an edge: face[k].next == face[k+1].prev.

        std::vector<int> order;
        std::vector<bool> used(deg, false);
        order.reserve(deg);
        order.push_back(0);
        used[0] = true;

        // Step CCW around v: the "prev" neighbor in the current face (the
        // shared edge with the CCW-next face in the fan) must be the "next"
        // neighbor of the candidate face — i.e., candidate's outgoing
        // halfedge from v points to our shared vertex.
        auto step_ccw = [&](int last) -> int {
            int lf = corners[last].first, lc = corners[last].second;
            int prev_nbr = mesh.F(lf, (lc + 2) % 3);
            for (int k = 0; k < deg; k++) {
                if (used[k]) continue;
                int kf = corners[k].first, kc = corners[k].second;
                if (mesh.F(kf, (kc + 1) % 3) == prev_nbr) return k;
            }
            return -1;
        };
        // Reverse step (CW): used only to prepend from corners[0] if the
        // starting face is not at the CCW-start of an open boundary fan.
        auto step_cw = [&](int first) -> int {
            int lf = corners[first].first, lc = corners[first].second;
            int next_nbr = mesh.F(lf, (lc + 1) % 3);
            for (int k = 0; k < deg; k++) {
                if (used[k]) continue;
                int kf = corners[k].first, kc = corners[k].second;
                if (mesh.F(kf, (kc + 2) % 3) == next_nbr) return k;
            }
            return -1;
        };

        while (true) {
            int k = step_ccw(order.back());
            if (k < 0) break;
            order.push_back(k);
            used[k] = true;
        }
        // Prepend CW-earlier faces (boundary case).
        while (true) {
            int k = step_cw(order.front());
            if (k < 0) break;
            order.insert(order.begin(), k);
            used[k] = true;
        }

        // Assign cumulative rescaled angles. With a CCW fan, entering each
        // face at its "next" halfedge (v → F[c+1]) at angle `cum`, and
        // exiting at its "prev" halfedge (v → F[c+2]) at angle
        // `cum + scaled_angle`. theta(f, c) stores the "next" halfedge
        // angle, i.e., the entry angle.
        double cum = 0.0;
        for (int idx = 0; idx < (int)order.size(); idx++) {
            int k = order[idx];
            int f = corners[k].first, c = corners[k].second;
            double scaled_angle = mesh.face_angles(f, c) * scale;
            theta(f, c) = cum;
            cum += scaled_angle;
        }
    }

    return theta;
}

/**
 * @brief Helper: find the polar angle of a directed halfedge at its source vertex.
 *
 * Given face f and the source vertex v = F(f, c_src), returns the polar angle
 * of the halfedge from v toward the target vertex in v's rescaled coordinates.
 *
 * @param mesh The mesh.
 * @param theta The vertex angle matrix from compute_vertex_angles().
 * @param f Face index.
 * @param c_src Corner index of the source vertex in face f.
 * @param c_tgt Corner index of the target vertex in face f.
 * @return Polar angle of the halfedge at the source vertex.
 */
static double halfedge_angle(const Mesh& mesh, const Eigen::MatrixXd& theta,
                              int f, int c_src, int c_tgt) {
    // theta(f, c_src) = angle of edge from F(f,c_src) to F(f,(c_src+1)%3) ["next"]
    // The "prev" edge goes to F(f,(c_src+2)%3), at angle theta - scaled_face_angle.
    int v = mesh.F(f, c_src);
    double scale = 2.0 * M_PI / mesh.angle_sums[v];

    if (c_tgt == (c_src + 1) % 3) {
        // Target is the "next" neighbor — entry halfedge of this face in
        // the CCW fan; stored directly.
        return theta(f, c_src);
    } else {
        // Target is the "prev" neighbor: c_tgt == (c_src + 2) % 3.
        // Exit halfedge; CCW-advanced by the face's rescaled interior angle.
        return theta(f, c_src) + mesh.face_angles(f, c_src) * scale;
    }
}

VecXd compute_transport_angles(const Mesh& mesh, const Eigen::MatrixXd& theta) {
    // For each edge (i, j), compute the parallel transport angle rho_ij.
    //
    // rho_ij = angle_of(j→i at vertex j) - angle_of(i→j at vertex i) + pi
    //
    // This is the rotation that maps the reference frame at i to the frame at j
    // when transporting along the shared edge (Stripe Patterns paper, Eq. 5).

    VecXd rho(mesh.nE);

    for (int ei = 0; ei < mesh.nE; ei++) {
        auto& ed = mesh.edges[ei];
        int i = ed.v0, j = ed.v1;
        int f = ed.f0;

        // Find corner indices of i and j in face f
        int ci = -1, cj = -1;
        for (int c = 0; c < 3; c++) {
            if (mesh.F(f, c) == i) ci = c;
            if (mesh.F(f, c) == j) cj = c;
        }

        double angle_ij = halfedge_angle(mesh, theta, f, ci, cj); // edge i→j at vertex i
        double angle_ji = halfedge_angle(mesh, theta, f, cj, ci); // edge j→i at vertex j

        rho[ei] = angle_ji - angle_ij + M_PI;
    }

    return rho;
}

VecXd compute_barycentric_hodge_edge(const Mesh& mesh) {
    VecXd w(mesh.nE);
    for (int e = 0; e < mesh.nE; e++) {
        const auto& ed = mesh.edges[e];
        Vec3 p0 = mesh.V.row(ed.v0).transpose();
        Vec3 p1 = mesh.V.row(ed.v1).transpose();
        Vec3 M  = 0.5 * (p0 + p1);
        double len_primal = (p1 - p0).norm();

        auto opposite_vertex = [&](int f) {
            for (int c = 0; c < 3; c++) {
                int v = mesh.F(f, c);
                if (v != ed.v0 && v != ed.v1) return v;
            }
            return -1;
        };

        double len_dual = 0.0;
        if (ed.f0 >= 0) {
            Vec3 pL = mesh.V.row(opposite_vertex(ed.f0)).transpose();
            len_dual += (pL - M).norm() / 3.0;
        }
        if (ed.f1 >= 0) {
            Vec3 pR = mesh.V.row(opposite_vertex(ed.f1)).transpose();
            len_dual += (pR - M).norm() / 3.0;
        }
        w[e] = len_dual / len_primal;
    }
    return w;
}

VecXd compute_face_curvatures(const Mesh& mesh) {
    VecXd Omega(mesh.nF);
    for (int f = 0; f < mesh.nF; f++) {
        double Gamma = 0.0;
        for (int c = 0; c < 3; c++) {
            int v = mesh.F(f, c);
            Gamma += mesh.face_angles(f, c) * 2.0 * M_PI / mesh.angle_sums[v];
        }
        Omega[f] = Gamma - M_PI;
    }
    return Omega;
}

VecXd compute_angle_defects(const Mesh& mesh) {
    VecXd K(mesh.nV);
    for (int v = 0; v < mesh.nV; v++) {
        if (mesh.is_boundary[v])
            K[v] = M_PI - mesh.angle_sums[v];
        else
            K[v] = 2.0 * M_PI - mesh.angle_sums[v];
    }
    return K;
}

VecXcd compute_hopf_differential(const Mesh& mesh, const Eigen::MatrixXd& theta,
                                  const VecXd& transport) {
    // Discrete Hopf differential (Globally Optimal paper, App. D.5).
    //
    // The Hopf differential Q is naturally a 2-vector field encoding
    // principal curvature directions. Discrete formula:
    //
    //   q_i = -1/4 * sum_{edges e incident to i} r_{e,i} * beta_e * |e|
    //
    // where r_{e,i} = exp(i * 2 * angle_of_edge_at_i) encodes the edge
    // direction in the 2-vector representation, beta_e is the dihedral
    // angle, and |e| is the edge length.
    //
    // For alignment with an n-direction field, the caller must raise q
    // to the (n/2)-th power. For cross fields (n=4): phi = q^2.

    VecXcd q = VecXcd::Zero(mesh.nV);
    const int n_hopf = 2; // Hopf differential is always a 2-vector

    auto face_normal = [&](int f) -> Vec3 {
        Vec3 a = mesh.V.row(mesh.F(f, 1)).transpose() - mesh.V.row(mesh.F(f, 0)).transpose();
        Vec3 b = mesh.V.row(mesh.F(f, 2)).transpose() - mesh.V.row(mesh.F(f, 0)).transpose();
        return a.cross(b).normalized();
    };

    for (int ei = 0; ei < mesh.nE; ei++) {
        auto& ed = mesh.edges[ei];
        int vi = ed.v0, vj = ed.v1;
        if (ed.f1 < 0) continue; // skip boundary edges

        double edge_len = (mesh.V.row(vj) - mesh.V.row(vi)).norm();
        Vec3 edge_dir = (mesh.V.row(vj).transpose() - mesh.V.row(vi).transpose()).normalized();

        // Determine left/right face relative to the directed edge vi→vj.
        // The "left" face is the one where vi→vj appears in CCW order
        // (i.e., vi is followed by vj in the face winding).
        int left_face = ed.f0, right_face = ed.f1;
        {
            int ki = -1;
            for (int c = 0; c < 3; c++)
                if (mesh.F(ed.f0, c) == vi) { ki = c; break; }
            int next = mesh.F(ed.f0, (ki + 1) % 3);
            if (next != vj)
                std::swap(left_face, right_face);
        }

        Vec3 n_left = face_normal(left_face);
        Vec3 n_right = face_normal(right_face);

        // Signed dihedral angle: positive for convex edges.
        double cos_beta = std::clamp(n_left.dot(n_right), -1.0, 1.0);
        double sin_beta = n_left.cross(n_right).dot(edge_dir);
        double beta = std::atan2(sin_beta, cos_beta);

        // Edge direction angle at each endpoint.
        int f = ed.f0;
        int ci = -1, cj = -1;
        for (int c = 0; c < 3; c++) {
            if (mesh.F(f, c) == vi) ci = c;
            if (mesh.F(f, c) == vj) cj = c;
        }
        double angle_at_i = halfedge_angle(mesh, theta, f, ci, cj);
        double angle_at_j = halfedge_angle(mesh, theta, f, cj, ci);

        Complex r_i = std::exp(Complex(0, n_hopf * angle_at_i));
        Complex r_j = std::exp(Complex(0, n_hopf * angle_at_j));

        q[vi] += -0.25 * r_i * beta * edge_len;
        q[vj] += -0.25 * r_j * beta * edge_len;
    }

    return q;
}

SpMatC build_energy_matrix(const Mesh& mesh, const VecXd& transport,
                            int n, double s) {
    // Connection Laplacian for n-direction fields (Globally Optimal paper, Eqs. 15, 17-18).
    //
    // A_ij = -w_ij * exp(i * n * rho_ij)
    // A_ii = sum_j w_ij
    //
    // For s != 0, an additional curvature term is added (Eq. 18).

    std::vector<TripletC> triplets;
    triplets.reserve(mesh.nV + 2 * mesh.nE);

    VecXd diag = VecXd::Zero(mesh.nV);

    for (int ei = 0; ei < mesh.nE; ei++) {
        auto& ed = mesh.edges[ei];
        int i = ed.v0, j = ed.v1;
        double w = ed.cot_weight;

        // Dirichlet energy per edge: E = w |u_j - r_ij u_i|^2
        // where r_ij = exp(i n rho_ij) is transport from i to j on L^n.
        // Expanding gives:
        //   A_ij = -w * conj(r_ij)
        //   A_ji = -w * r_ij
        Complex r = std::exp(Complex(0, n * transport[ei]));

        triplets.push_back({i, j, -w * std::conj(r)});
        triplets.push_back({j, i, -w * r});

        diag[i] += w;
        diag[j] += w;
    }

    for (int v = 0; v < mesh.nV; v++)
        triplets.push_back({v, v, Complex(diag[v], 0)});

    SpMatC A(mesh.nV, mesh.nV);
    A.setFromTriplets(triplets.begin(), triplets.end());
    return A;
}

SpMatC build_mass_matrix(const Mesh& mesh) {
    std::vector<TripletC> triplets;
    triplets.reserve(mesh.nV);
    for (int v = 0; v < mesh.nV; v++)
        triplets.push_back({v, v, Complex(mesh.vertex_areas[v], 0)});
    SpMatC M(mesh.nV, mesh.nV);
    M.setFromTriplets(triplets.begin(), triplets.end());
    return M;
}

VecXd compute_field_index(const Mesh& mesh, const VecXcd& u,
                           const VecXd& transport, int n) {
    auto wrap_pi = [](double x) {
        while (x > M_PI)    x -= 2.0 * M_PI;
        while (x <= -M_PI)  x += 2.0 * M_PI;
        return x;
    };

    VecXd Omega = compute_face_curvatures(mesh);
    VecXd idx = VecXd::Zero(mesh.nF);

    for (int f = 0; f < mesh.nF; f++) {
        double omega_sum = 0.0;
        bool ok = true;

        for (int c = 0; c < 3; c++) {
            int va = mesh.F(f, c);
            int vb = mesh.F(f, (c + 1) % 3);

            int ei = -1;
            for (auto& [nb, eidx] : mesh.adj[va]) {
                if (nb == vb) { ei = eidx; break; }
            }
            if (ei < 0) { ok = false; break; }
            double rho_ab = (mesh.edges[ei].v0 == va) ? transport[ei]
                                                      : -transport[ei];

            double omega = wrap_pi(std::arg(u[vb]) - std::arg(u[va]) - n * rho_ab);
            omega_sum += omega;
        }

        if (!ok) { idx[f] = 0.0; continue; }

        idx[f] = (omega_sum + n * Omega[f]) / (2.0 * M_PI);
    }

    return idx;
}

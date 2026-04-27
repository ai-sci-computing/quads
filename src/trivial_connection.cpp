/**
 * @file trivial_connection.cpp
 * @brief Trivial-connection field representation + face-Poisson modification.
 */
#include "trivial_connection.h"
#include "operators.h"
#include <Eigen/SparseCholesky>
#include <cassert>
#include <cmath>
#include <queue>
#include <stdexcept>
#include <unordered_set>

namespace {

int find_edge(const Mesh& mesh, int v_src, int v_dst) {
    for (auto& [nb, ei] : mesh.adj[v_src])
        if (nb == v_dst) return ei;
    return -1;
}

double wrap_pi(double x) {
    while (x >  M_PI)   x -= 2.0 * M_PI;
    while (x <= -M_PI)  x += 2.0 * M_PI;
    return x;
}

} // namespace

// =============================================================================
// Absorption: field u → TrivialConnection
// =============================================================================

TrivialConnection absorb_field(const Mesh& mesh, const VecXcd& u,
                                const VecXd& transport, int n)
{
    TrivialConnection tc;
    tc.eta.resize(mesh.nE);
    for (int e = 0; e < mesh.nE; e++) {
        int v0 = mesh.edges[e].v0;
        int v1 = mesh.edges[e].v1;
        tc.eta[e] = wrap_pi(std::arg(u[v1]) - std::arg(u[v0])
                             - n * transport[e]);
    }

    VecXd idx_real = compute_field_index(mesh, u, transport, n);
    tc.face_index.resize(mesh.nF);
    for (int f = 0; f < mesh.nF; f++)
        tc.face_index[f] = (int)std::llround(idx_real[f]);

    tc.alpha_ref = (u.size() > 0) ? std::arg(u[0]) / (double)n : 0.0;
    return tc;
}

// =============================================================================
// Reconstruction: TrivialConnection → α per vertex (tree walk)
// =============================================================================

VecXd reconstruct_alpha(const Mesh& mesh, const VecXd& transport,
                         const TrivialConnection& tc, int n)
{
    VecXd alpha = VecXd::Zero(mesh.nV);
    std::vector<bool> visited(mesh.nV, false);
    std::queue<int> q;
    alpha[0] = tc.alpha_ref;
    visited[0] = true;
    q.push(0);
    while (!q.empty()) {
        int v = q.front(); q.pop();
        for (auto& [nb, ei] : mesh.adj[v]) {
            if (visited[nb]) continue;
            int sign = (mesh.edges[ei].v0 == v) ? +1 : -1;
            alpha[nb] = alpha[v] + sign * (transport[ei]
                                           + tc.eta[ei] / (double)n);
            visited[nb] = true;
            q.push(nb);
        }
    }
    return alpha;
}

// =============================================================================
// Curvature patch: solve face Poisson, read off η_diff
// =============================================================================

FacePoissonSolver::FacePoissonSolver(const Mesh& mesh)
{
    FacePoissonSolver& fs = *this;
    fs.w = compute_barycentric_hodge_edge(mesh);

    std::vector<Triplet> triplets;
    triplets.reserve(6 * mesh.nE + mesh.nF);
    for (int e = 0; e < mesh.nE; e++) {
        int f0 = mesh.edges[e].f0;
        int f1 = mesh.edges[e].f1;
        if (f0 < 0 || f1 < 0) continue;
        double inv = 1.0 / fs.w[e];
        triplets.emplace_back(f0, f0,  inv);
        triplets.emplace_back(f1, f1,  inv);
        triplets.emplace_back(f0, f1, -inv);
        triplets.emplace_back(f1, f0, -inv);
    }
    // Tiny diagonal regularization to pin the kernel (constants on faces).
    const double eps = 1e-10;
    for (int f = 0; f < mesh.nF; f++)
        triplets.emplace_back(f, f, eps);

    fs.L.resize(mesh.nF, mesh.nF);
    fs.L.setFromTriplets(triplets.begin(), triplets.end());

    fs.solver.compute(fs.L);
    if (fs.solver.info() != Eigen::Success)
        throw std::runtime_error("FacePoissonSolver: factorization failed");

    // Per-edge (fL, fR): fL is the face whose CCW boundary traverses the
    // canonical direction v0 → v1.
    fs.fL_per_edge.assign(mesh.nE, -1);
    fs.fR_per_edge.assign(mesh.nE, -1);
    for (int e = 0; e < mesh.nE; e++) {
        int f0 = mesh.edges[e].f0;
        int f1 = mesh.edges[e].f1;
        if (f0 < 0 || f1 < 0) continue;
        int v0 = mesh.edges[e].v0;
        int v1 = mesh.edges[e].v1;
        bool f0_canon = false;
        for (int c = 0; c < 3; c++) {
            if (mesh.F(f0, c) == v0 && mesh.F(f0, (c + 1) % 3) == v1) {
                f0_canon = true; break;
            }
        }
        if (f0_canon) { fs.fL_per_edge[e] = f0; fs.fR_per_edge[e] = f1; }
        else          { fs.fL_per_edge[e] = f1; fs.fR_per_edge[e] = f0; }
    }
}

VecXd solve_curvature_patch(const Mesh& mesh,
                             const FacePoissonSolver& fs,
                             const Eigen::VectorXi& k_diff)
{
    bool any = false;
    for (int f = 0; f < k_diff.size(); f++)
        if (k_diff[f] != 0) { any = true; break; }
    if (!any) return VecXd::Zero(mesh.nE);

    VecXd rhs(mesh.nF);
    for (int f = 0; f < mesh.nF; f++)
        rhs[f] = 2.0 * M_PI * (double)k_diff[f];

    VecXd gamma = fs.solver.solve(rhs);
    if (fs.solver.info() != Eigen::Success)
        throw std::runtime_error("solve_curvature_patch: face-Laplacian solve failed");

    VecXd eta_diff = VecXd::Zero(mesh.nE);
    for (int e = 0; e < mesh.nE; e++) {
        int fL = fs.fL_per_edge[e];
        int fR = fs.fR_per_edge[e];
        if (fL < 0) continue;
        eta_diff[e] = (gamma[fL] - gamma[fR]) / fs.w[e];
    }
    return eta_diff;
}

VecXd compute_curvature_patch(const Mesh& mesh, const Eigen::VectorXi& k_diff)
{
    bool any = false;
    for (int f = 0; f < mesh.nF; f++) if (k_diff[f] != 0) { any = true; break; }
    if (!any) return VecXd::Zero(mesh.nE);

    FacePoissonSolver fs(mesh);
    return solve_curvature_patch(mesh, fs, k_diff);
}

void apply_face_index_change(const Mesh& mesh, const VecXd& transport,
                              TrivialConnection& tc,
                              const Eigen::VectorXi& k_new, int n)
{
    Eigen::VectorXi k_diff = k_new - tc.face_index;
    tc.eta += compute_curvature_patch(mesh, k_diff);
    tc.face_index = k_new;

    // Re-absorb: reconstruct the field implied by (tc.eta, tc.alpha_ref) and
    // read off the canonical wrapped η and realized k. Without this step, a
    // subsequent modification would start from a non-wrapped η and keep
    // accumulating drift.
    VecXd alpha = reconstruct_alpha(mesh, transport, tc, n);
    VecXcd u(mesh.nV);
    for (int v = 0; v < mesh.nV; v++)
        u[v] = std::exp(Complex(0.0, n * alpha[v]));
    TrivialConnection canon = absorb_field(mesh, u, transport, n);
    tc.eta = canon.eta;
    tc.face_index = canon.face_index;
    tc.alpha_ref = canon.alpha_ref;  // = alpha[0] by construction of u
}

// =============================================================================
// Homology tools (retained for future explicit period editing)
// =============================================================================

HomologyBasis tree_cotree_homology_basis(const Mesh& mesh)
{
    HomologyBasis basis;
    const int nV = mesh.nV;
    const int nE = mesh.nE;
    const int nF = mesh.nF;

    std::vector<bool> edge_in_tree(nE, false);
    std::vector<bool> edge_in_cotree(nE, false);

    std::vector<int> parent(nV, -1);
    std::vector<int> parent_edge(nV, -1);
    std::vector<bool> vert_visited(nV, false);
    {
        std::queue<int> q;
        q.push(0); vert_visited[0] = true;
        while (!q.empty()) {
            int v = q.front(); q.pop();
            for (auto& [nb, ei] : mesh.adj[v]) {
                if (vert_visited[nb]) continue;
                vert_visited[nb] = true;
                parent[nb] = v;
                parent_edge[nb] = ei;
                edge_in_tree[ei] = true;
                basis.tree_edges.push_back(ei);
                q.push(nb);
            }
        }
    }
    for (int v = 0; v < nV; v++)
        if (!vert_visited[v])
            throw std::runtime_error(
                "tree_cotree_homology_basis: mesh not vertex-connected");

    std::vector<bool> face_visited(nF, false);
    {
        std::queue<int> q;
        q.push(0); face_visited[0] = true;
        while (!q.empty()) {
            int f = q.front(); q.pop();
            for (int c = 0; c < 3; c++) {
                int vi = mesh.F(f, c);
                int vj = mesh.F(f, (c + 1) % 3);
                int ei = find_edge(mesh, vi, vj);
                if (ei < 0) continue;
                if (edge_in_tree[ei]) continue;
                int f0 = mesh.edges[ei].f0;
                int f1 = mesh.edges[ei].f1;
                if (f0 < 0 || f1 < 0) continue;
                int f_other = (f0 == f) ? f1 : f0;
                if (face_visited[f_other]) continue;
                face_visited[f_other] = true;
                edge_in_cotree[ei] = true;
                basis.cotree_edges.push_back(ei);
                q.push(f_other);
            }
        }
    }
    for (int f = 0; f < nF; f++)
        if (!face_visited[f])
            throw std::runtime_error(
                "tree_cotree_homology_basis: dual graph not connected");

    for (int ei = 0; ei < nE; ei++) {
        if (edge_in_tree[ei]) continue;
        if (edge_in_cotree[ei]) continue;
        if (mesh.edges[ei].f1 < 0) continue;
        basis.generator_edges.push_back(ei);
    }

    basis.cycles.reserve(basis.generator_edges.size());
    for (int ge : basis.generator_edges) {
        int a = mesh.edges[ge].v0;
        int b = mesh.edges[ge].v1;
        std::unordered_set<int> a_ancestors;
        for (int v = a; v != -1; v = parent[v]) a_ancestors.insert(v);
        int lca = b;
        while (a_ancestors.find(lca) == a_ancestors.end()) lca = parent[lca];

        std::vector<DirectedEdge> path_up, path_down;
        for (int v = a; v != lca; v = parent[v]) {
            int ei = parent_edge[v];
            int sign = (mesh.edges[ei].v0 == v) ? +1 : -1;
            path_up.push_back({ei, sign});
        }
        for (int v = b; v != lca; v = parent[v]) {
            int ei = parent_edge[v];
            int sign = (mesh.edges[ei].v0 == v) ? +1 : -1;
            path_down.push_back({ei, -sign});
        }
        std::reverse(path_down.begin(), path_down.end());

        std::vector<DirectedEdge> cycle;
        cycle.reserve(path_up.size() + path_down.size() + 1);
        cycle.insert(cycle.end(), path_up.begin(), path_up.end());
        cycle.insert(cycle.end(), path_down.begin(), path_down.end());
        int ge_sign = (mesh.edges[ge].v0 == b) ? +1 : -1;
        cycle.push_back({ge, ge_sign});
        basis.cycles.push_back(std::move(cycle));
    }
    return basis;
}

double integrate_edge_form_along_cycle(
    const std::vector<DirectedEdge>& cycle, const VecXd& edge_form)
{
    double total = 0.0;
    for (const auto& de : cycle)
        total += de.sign * edge_form[de.edge];
    return total;
}

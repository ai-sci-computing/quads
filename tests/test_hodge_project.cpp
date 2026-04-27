/**
 * Direct check: hodge_project_closed produces ω_new with d ω_new = 0 on
 * every non-branch cover face (to machine precision).
 */
#include "mesh.h"
#include "operators.h"
#include "cross_field.h"
#include "stripe_pattern.h"

#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>

static double d_omega_at(const Mesh& mesh,
                          const Eigen::VectorXi& k_shift,
                          const OmegaOnCover& omega,
                          int f, int s0) {
    double sum = 0;
    int s = s0;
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
    return sum;
}

int main(int argc, char* argv[]) {
    if (argc < 2) { std::cerr << "usage: " << argv[0] << " mesh.obj [nu=10]\n"; return 1; }
    double nu_val = (argc > 2) ? std::stod(argv[2]) : 10.0;

    Mesh mesh;
    if (!mesh.load_obj(argv[1])) return 1;
    mesh.build();

    auto cf = compute_cross_field(mesh);
    auto alpha = cross_field_angles(cf);
    auto theta = compute_vertex_angles(mesh);
    auto transport = compute_transport_angles(mesh, theta);
    auto k_shift = compute_sheet_shifts(mesh, transport, alpha);
    auto is_branch = detect_branch_faces(mesh, k_shift);
    VecXd nu = VecXd::Constant(mesh.nV, nu_val);

    auto omega = compute_omega_on_cover(mesh, theta, transport, alpha, nu, k_shift);

    // Baseline curl.
    double curl0 = 0, curl0_max = 0;
    for (int f = 0; f < mesh.nF; f++) {
        if (is_branch[f]) continue;
        for (int s0 = 0; s0 < 2; s0++) {
            double c = d_omega_at(mesh, k_shift, omega, f, s0);
            curl0 += c * c;
            curl0_max = std::max(curl0_max, std::abs(c));
        }
    }
    curl0 = std::sqrt(curl0);

    auto omega_new = hodge_project_closed(mesh, k_shift, omega);

    double curl1 = 0, curl1_max = 0;
    for (int f = 0; f < mesh.nF; f++) {
        if (is_branch[f]) continue;
        for (int s0 = 0; s0 < 2; s0++) {
            double c = d_omega_at(mesh, k_shift, omega_new, f, s0);
            curl1 += c * c;
            curl1_max = std::max(curl1_max, std::abs(c));
        }
    }
    curl1 = std::sqrt(curl1);

    // ‖ω_new − ω‖ in Frobenius over halfedge × sheet.
    double delta_norm = (omega_new.values - omega.values).norm();
    double omega_norm = omega.values.norm();

    std::cout << std::scientific << std::setprecision(4);
    std::cout << "|F| = " << mesh.nF
              << "   branch faces = "
              << std::count(is_branch.begin(), is_branch.end(), true) << "\n";
    std::cout << "baseline ‖d ω‖_F   = " << curl0
              << "   max |d ω|   = " << curl0_max << "\n";
    std::cout << "projected ‖d ω‖_F  = " << curl1
              << "   max |d ω|   = " << curl1_max << "\n";
    std::cout << "ratio ‖d ω_new‖ / ‖d ω‖  = " << curl1 / std::max(curl0, 1e-30) << "\n";
    std::cout << "‖ω_new − ω‖ / ‖ω‖  = "
              << delta_norm / std::max(omega_norm, 1e-30) << "\n";
    return 0;
}

/**
 * Standalone check for compute_spinning_form_sums.
 *
 * Solves the cross field + stripe pattern on a given mesh, then
 * computes per-face sums of the ψ- and φ-family spinning forms.
 * For non-branch faces these must lie in 2π·ℤ by construction
 * (see Stripe Patterns on Surfaces, App. B / Alg. 7); the residual
 * from a nearest integer is a self-consistency check on the k_ij
 * table couplings and on the solved (ψ, φ).
 *
 * Reports:
 *   - max residual |sum/(2π) − round(sum/(2π))| per family
 *   - histogram of rounded values (stripe-family face indices)
 *   - total Σ over non-branch faces
 */
#include "mesh.h"
#include "operators.h"
#include "cross_field.h"
#include "stripe_pattern.h"

#include <cmath>
#include <iostream>
#include <map>
#include <string>

static void report(const std::string& name, const VecXd& sums,
                   const std::vector<bool>& is_branch) {
    double max_resid = 0.0;
    double total = 0.0;
    std::map<int, int> histo;
    int n_checked = 0;
    for (int f = 0; f < (int)sums.size(); f++) {
        if (is_branch[f]) continue;
        double q = sums[f] / (2.0 * M_PI);
        double r = std::round(q);
        max_resid = std::max(max_resid, std::abs(q - r));
        total += r;
        histo[(int)r]++;
        n_checked++;
    }
    std::cout << name << ":\n";
    std::cout << "  non-branch faces checked: " << n_checked << "\n";
    std::cout << "  max |residual| from integer: " << max_resid << "\n";
    std::cout << "  Σ rounded index on non-branch faces: " << total << "\n";
    std::cout << "  histogram:\n";
    for (auto& [k, c] : histo)
        std::cout << "    " << k << " -> " << c << "\n";
}

int main(int argc, char* argv[]) {
    std::string path = (argc > 1) ? argv[1] : "models/roundedcube2.obj";
    double frequency = (argc > 2) ? std::stod(argv[2]) : 80.0;

    Mesh mesh;
    if (!mesh.load_obj(path)) {
        std::cerr << "failed to load " << path << "\n";
        return 1;
    }
    mesh.build();

    auto theta     = compute_vertex_angles(mesh);
    auto transport = compute_transport_angles(mesh, theta);

    auto cf = compute_cross_field(mesh);

    auto alpha   = cross_field_angles(cf);
    auto k_shift = compute_sheet_shifts(mesh, transport, alpha);
    auto is_br   = detect_branch_faces(mesh, k_shift);

    auto sp = compute_stripe_pattern(mesh, alpha, frequency);

    auto sf = compute_spinning_form_sums(mesh, sp.k_shift, sp.omega,
                                         sp.psi, sp.phi);

    int n_branch = 0;
    for (int f = 0; f < mesh.nF; f++) if (is_br[f]) n_branch++;

    std::cout << "\n=== Spinning form check ===\n";
    std::cout << "mesh: " << path
              << " (|V|=" << mesh.nV << ", |F|=" << mesh.nF << ")\n";
    std::cout << "frequency ν = " << frequency << "\n";
    std::cout << "branch faces: " << n_branch << "\n\n";

    report("ψ-family (s0=0)", sf.sum_psi, is_br);
    std::cout << "\n";
    report("φ-family (s0=1)", sf.sum_phi, is_br);

    return 0;
}

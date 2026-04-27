/**
 * Standalone sanity checker for compute_field_index.
 *
 * Runs on a user-supplied mesh (argv[1]); loads, computes a cross field,
 * evaluates the per-face index from Eq. 19 of Globally Optimal Direction
 * Fields, and reports:
 *
 *   - residual max |index - round(index)|     (should be << 1)
 *   - sum of rounded indices                  (should equal 2·n·χ)
 *   - histogram of rounded index values
 *   - agreement with sheet-shift branch detection
 */
#include "mesh.h"
#include "operators.h"
#include "cross_field.h"
#include "stripe_pattern.h"

#include <cmath>
#include <iostream>
#include <map>
#include <string>

int main(int argc, char* argv[]) {
    std::string path = (argc > 1) ? argv[1] : "models/roundedcube2.obj";

    Mesh mesh;
    if (!mesh.load_obj(path)) {
        std::cerr << "failed to load " << path << "\n";
        return 1;
    }
    mesh.build();

    auto theta     = compute_vertex_angles(mesh);
    auto transport = compute_transport_angles(mesh, theta);

    auto cf = compute_cross_field(mesh);
    const int n = 4;

    auto idx = compute_field_index(mesh, cf.u, transport, n);

    // Stats
    double max_resid = 0.0;
    double sum_idx = 0.0;
    std::map<int, int> histo;
    for (int f = 0; f < mesh.nF; f++) {
        int r = (int)std::round(idx[f]);
        histo[r]++;
        sum_idx += r;
        max_resid = std::max(max_resid, std::abs(idx[f] - r));
    }

    int chi = mesh.nV - mesh.nE + mesh.nF;
    // Σω cancels pairwise over all edges; Σ Ω_face = 2πn·χ by Gauss-Bonnet
    // on L^n. Therefore Σ index = n·χ (the "2nχ" in GO App. B appears to be
    // a typo — the derivation on that same page gives n·χ, as confirmed
    // empirically on the rounded cube: 8 singularities × integer index 1).
    int expected = n * chi;

    std::cout << "\n=== Field index check ===\n";
    std::cout << "mesh: " << path << "\n";
    std::cout << "|V|=" << mesh.nV << "  |E|=" << mesh.nE
              << "  |F|=" << mesh.nF << "  χ=" << chi << "\n";
    std::cout << "max |residual|: " << max_resid << "\n";
    std::cout << "Σ rounded index: " << sum_idx
              << "  (expect n·χ = " << expected << ")\n";
    std::cout << "histogram of index values:\n";
    for (auto& [k, c] : histo)
        std::cout << "  " << k << " -> " << c << "\n";

    // Cross-check against sheet-shift branch detection
    auto alpha   = cross_field_angles(cf);
    auto k_shift = compute_sheet_shifts(mesh, transport, alpha);
    auto is_br   = detect_branch_faces(mesh, k_shift);

    int mismatches = 0, both_nonzero = 0, both_zero = 0;
    for (int f = 0; f < mesh.nF; f++) {
        bool idx_nz = ((int)std::round(idx[f])) != 0;
        if (idx_nz == is_br[f]) {
            (idx_nz ? both_nonzero : both_zero)++;
        } else {
            mismatches++;
        }
    }
    std::cout << "vs sheet-shift branch detection: "
              << both_nonzero << " both-singular, "
              << both_zero    << " both-regular, "
              << mismatches   << " mismatches\n";

    bool ok = (sum_idx == expected) && (mismatches == 0) && (max_resid < 1e-6);
    std::cout << (ok ? "PASS" : "FAIL") << "\n";
    return ok ? 0 : 1;
}

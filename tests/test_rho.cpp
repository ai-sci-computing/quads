#include "mesh.h"
#include "operators.h"
#include <iostream>
#include <cmath>

Mesh make_cylinder() {
    Mesh m;
    int n_around = 16, n_along = 8;
    int nv = n_around * n_along;
    m.V.resize(nv, 3);
    for (int j = 0; j < n_along; j++)
        for (int i = 0; i < n_around; i++) {
            double a = 2*M_PI*i/n_around;
            m.V.row(j*n_around+i) << cos(a), sin(a), 4.0*j/(n_along-1);
        }
    std::vector<Eigen::Vector3i> faces;
    for (int j = 0; j < n_along-1; j++)
        for (int i = 0; i < n_around; i++) {
            int i1 = (i+1)%n_around;
            int v00 = j*n_around+i, v10 = j*n_around+i1;
            int v01 = (j+1)*n_around+i, v11 = (j+1)*n_around+i1;
            faces.push_back({v00, v10, v11});
            faces.push_back({v00, v11, v01});
        }
    m.nV = nv; m.nF = faces.size();
    m.F.resize(m.nF, 3);
    for (int i = 0; i < m.nF; i++) m.F.row(i) = faces[i].transpose();
    m.build();
    return m;
}

int main() {
    auto m = make_cylinder();
    auto theta = compute_vertex_angles(m);
    auto transport = compute_transport_angles(m, theta);

    std::cout << "Cylinder: " << m.nV << " V, " << m.nF << " F, " << m.nE << " E\n\n";

    // Print rho distribution: how many are near each pi/2 multiple?
    int count[8] = {0};
    for (int ei = 0; ei < m.nE; ei++) {
        double r = transport[ei];
        // Reduce to (-pi, pi]
        while (r > M_PI) r -= 2*M_PI;
        while (r <= -M_PI) r += 2*M_PI;
        int bin = (int)std::floor((r + M_PI) * 4 / (2*M_PI)); // 0..3 covers (-pi,-pi/2], etc.
        count[bin]++;
    }
    std::cout << "rho distribution (bins of pi/2):\n";
    std::cout << "  (-pi, -pi/2]: " << count[0] << "\n";
    std::cout << "  (-pi/2, 0]:   " << count[1] << "\n";
    std::cout << "  (0, pi/2]:    " << count[2] << "\n";
    std::cout << "  (pi/2, pi]:   " << count[3] << "\n";

    // Check faces that have nonzero sum with alpha=0
    int bad = 0;
    int worst = 0;
    int bad_example = -1;
    for (int f = 0; f < m.nF; f++) {
        int i = m.F(f, 0), j = m.F(f, 1), k = m.F(f, 2);
        double rho_sum = 0;
        int k_sum = 0;
        auto contrib = [&](int va, int vb) -> std::pair<double, int> {
            for (auto& [nb, ei] : m.adj[va]) {
                if (nb == vb) {
                    double r = (m.edges[ei].v0 == va) ? transport[ei] : (2*M_PI - transport[ei]);
                    int kk = (int)std::round(r * 2 / M_PI);
                    kk = ((kk % 4) + 4) % 4;
                    // For directed sum consistency, use signed shift:
                    int signed_k = (int)std::round(r * 2 / M_PI);
                    return {r, signed_k};
                }
            }
            return {0, 0};
        };
        auto [rij, kij] = contrib(i, j);
        auto [rjk, kjk] = contrib(j, k);
        auto [rki, kki] = contrib(k, i);
        rho_sum = rij + rjk + rki;
        k_sum = kij + kjk + kki;
        if (k_sum != 0) {
            bad++;
            if (bad_example < 0) {
                std::cout << "\nIrregular face " << f << " (" << i << "," << j << "," << k << "):\n"
                          << "  rho_ij=" << rij << " (k=" << kij << ")\n"
                          << "  rho_jk=" << rjk << " (k=" << kjk << ")\n"
                          << "  rho_ki=" << rki << " (k=" << kki << ")\n"
                          << "  rho_sum=" << rho_sum << " k_sum=" << k_sum << "\n";
                bad_example = f;
            }
        }
    }
    std::cout << "\nBad faces: " << bad << "/" << m.nF << "\n";
    return 0;
}

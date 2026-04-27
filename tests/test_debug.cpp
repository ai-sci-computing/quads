#include "mesh.h"
#include "operators.h"
#include <iostream>
#include <cmath>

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

int main() {
    auto m = make_tetrahedron();
    auto theta = compute_vertex_angles(m);
    auto rho = compute_transport_angles(m, theta);
    auto K = compute_angle_defects(m);

    std::cout << "=== Angle defects ===\n";
    for (int v = 0; v < m.nV; v++)
        std::cout << "K[" << v << "] = " << K[v] << " (pi=" << K[v]/M_PI << "pi)\n";
    std::cout << "Total K = " << K.sum() << " (4pi=" << 4*M_PI << ")\n\n";

    std::cout << "=== theta (angle of 'next' halfedge at each face corner) ===\n";
    for (int f = 0; f < m.nF; f++) {
        std::cout << "Face " << f << " (" << m.F(f,0) << "," << m.F(f,1) << "," << m.F(f,2) << "):\n";
        for (int c = 0; c < 3; c++) {
            int v = m.F(f, c);
            int next = m.F(f, (c+1)%3);
            int prev = m.F(f, (c+2)%3);
            double scale = 2.0 * M_PI / m.angle_sums[v];
            double next_angle = theta(f, c);
            double prev_angle = theta(f, c) - m.face_angles(f, c) * scale;
            std::cout << "  v" << v << ": edge->" << next << " at " << next_angle/M_PI << "pi"
                      << ", edge->" << prev << " at " << prev_angle/M_PI << "pi"
                      << " (face_angle=" << m.face_angles(f,c)/M_PI << "pi)\n";
        }
    }

    std::cout << "\n=== Edge transport angles ===\n";
    for (int ei = 0; ei < m.nE; ei++) {
        auto& ed = m.edges[ei];
        std::cout << "Edge " << ei << " (" << ed.v0 << "->" << ed.v1 << "): rho = "
                  << rho[ei]/M_PI << "pi\n";
    }

    std::cout << "\n=== Face holonomies ===\n";
    double total = 0;
    for (int f = 0; f < m.nF; f++) {
        int i = m.F(f, 0), j = m.F(f, 1), k = m.F(f, 2);

        auto transport_coeff = [&](int va, int vb) -> Complex {
            for (auto& [nb, ei] : m.adj[va]) {
                if (nb == vb) {
                    Complex r = std::exp(Complex(0, rho[ei]));
                    return (m.edges[ei].v0 == va) ? r : std::conj(r);
                }
            }
            return 1.0;
        };

        Complex rij = transport_coeff(i, j);
        Complex rjk = transport_coeff(j, k);
        Complex rki = transport_coeff(k, i);
        Complex hol = rij * rjk * rki;
        double omega = std::arg(hol);

        std::cout << "Face " << f << " (" << i << "," << j << "," << k << "): "
                  << "rho_ij=" << std::arg(rij)/M_PI << "pi "
                  << "rho_jk=" << std::arg(rjk)/M_PI << "pi "
                  << "rho_ki=" << std::arg(rki)/M_PI << "pi "
                  << "holonomy=" << omega/M_PI << "pi\n";
        total += omega;
    }
    std::cout << "Total holonomy = " << total/M_PI << "pi (expected " << K.sum()/M_PI << "pi)\n";

    return 0;
}

/**
 * @file test_hopf.cpp
 * @brief Diagnostic: check Hopf differential on a cylinder.
 */
#include "mesh.h"
#include "operators.h"
#include <iostream>
#include <cmath>

Mesh make_cylinder() {
    Mesh m;
    int n_around = 16, n_along = 8;
    double radius = 1.0, height = 4.0;
    int nv = n_around * n_along;
    m.V.resize(nv, 3);
    for (int j = 0; j < n_along; j++)
        for (int i = 0; i < n_around; i++) {
            double a = 2.0 * M_PI * i / n_around;
            m.V.row(j * n_around + i) << radius*cos(a), radius*sin(a), height*j/(n_along-1);
        }
    std::vector<Eigen::Vector3i> faces;
    for (int j = 0; j < n_along - 1; j++)
        for (int i = 0; i < n_around; i++) {
            int i1 = (i+1) % n_around;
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
    auto q = compute_hopf_differential(m, theta, transport);

    int n_around = 16, n_along = 8;
    std::cout << "Cylinder: " << m.nV << "V, " << m.nF << "F, " << m.nE << "E\n\n";

    // Check transport consistency of Hopf field along circumference (j=3 row).
    // Adjacent vertices i and i+1 in the same row share an edge.
    // If q is smooth, then q[v_next] ≈ exp(2i*rho) * q[v_curr].
    std::cout << "=== Hopf transport consistency along circumference (j=3) ===\n";
    int j = 3;
    for (int i = 0; i < n_around; i++) {
        int v0 = j * n_around + i;
        int v1 = j * n_around + (i+1) % n_around;

        // Find edge and transport
        double rho_01 = 0;
        for (auto& [nb, ei] : m.adj[v0]) {
            if (nb == v1) {
                rho_01 = (m.edges[ei].v0 == v0) ? transport[ei] : (2*M_PI - transport[ei]);
                break;
            }
        }

        // Transport q[v0] to v1's frame: q_transported = exp(2i*rho) * q[v0]
        Complex r = std::exp(Complex(0, 2.0 * rho_01));
        Complex q_transported = r * q[v0];
        Complex q_actual = q[v1];

        double angle_transported = std::arg(q_transported) / 2.0;
        double angle_actual = std::arg(q_actual) / 2.0;

        // For line fields, angles are mod pi, so compute the angular difference mod pi
        double diff = angle_actual - angle_transported;
        diff = std::fmod(diff, M_PI);
        if (diff > M_PI/2) diff -= M_PI;
        if (diff < -M_PI/2) diff += M_PI;

        std::cout << "edge " << v0 << "->" << v1
                  << " |q0|=" << std::abs(q[v0])
                  << " |q1|=" << std::abs(q[v1])
                  << " angle_diff=" << diff * 180.0 / M_PI << " deg"
                  << " |transported-actual|=" << std::abs(q_transported - q_actual)
                  << "\n";
    }

    // Also check: does arg(q)/2 represent the circumferential direction
    // in the INTRINSIC coordinate system?
    std::cout << "\n=== Intrinsic Hopf angles vs circumferential edge angles ===\n";
    for (int i = 0; i < n_around; i += 4) {
        int v = j * n_around + i;
        int v_circ = j * n_around + (i+1) % n_around; // circumferential neighbor

        // Angle of circumferential edge at v (in intrinsic coordinates)
        double circ_edge_angle = 0;
        for (auto& [nb, ei] : m.adj[v]) {
            if (nb == v_circ) {
                // Find the halfedge angle
                int f = m.edges[ei].f0;
                int ci = -1, cj = -1;
                for (int c = 0; c < 3; c++) {
                    if (m.F(f, c) == v) ci = c;
                    if (m.F(f, c) == v_circ) cj = c;
                }
                double scale = 2.0 * M_PI / m.angle_sums[v];
                if (cj == (ci + 1) % 3)
                    circ_edge_angle = theta(f, ci);
                else
                    circ_edge_angle = theta(f, ci) - m.face_angles(f, ci) * scale;
                break;
            }
        }

        double hopf_angle = std::arg(q[v]) / 2.0;

        // The Hopf line should be perpendicular to the axis.
        // On the cylinder, "perpendicular to axis" = "circumferential direction".
        // So hopf_angle should be close to circ_edge_angle (mod pi).
        double diff = hopf_angle - circ_edge_angle;
        diff = std::fmod(diff, M_PI);
        if (diff > M_PI/2) diff -= M_PI;
        if (diff < -M_PI/2) diff += M_PI;

        std::cout << "v=" << v << " hopf_angle=" << hopf_angle * 180 / M_PI
                  << " circ_edge=" << circ_edge_angle * 180 / M_PI
                  << " diff=" << diff * 180 / M_PI << " deg\n";
    }

    return 0;
}

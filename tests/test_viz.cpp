#include "mesh.h"
#include "operators.h"
#include <iostream>
#include <cmath>

int main() {
    Mesh m;
    m.load_obj("models/cylinder.obj");
    m.build();
    auto theta = compute_vertex_angles(m);

    // Compute vertex normals (same as in main.cpp)
    Eigen::MatrixXd N = Eigen::MatrixXd::Zero(m.nV, 3);
    for (int f = 0; f < m.nF; f++) {
        Vec3 p0 = m.V.row(m.F(f, 0)).transpose();
        Vec3 p1 = m.V.row(m.F(f, 1)).transpose();
        Vec3 p2 = m.V.row(m.F(f, 2)).transpose();
        Vec3 fn = (p1 - p0).cross(p2 - p0);
        for (int c = 0; c < 3; c++)
            N.row(m.F(f, c)) += fn.transpose();
    }
    for (int v = 0; v < m.nV; v++)
        N.row(v).normalize();

    // Check a few interior vertices on the cylinder
    int n_around = 16;
    for (int v : {2*n_around + 0, 2*n_around + 4, 2*n_around + 8}) {
        Vec3 pv = m.V.row(v).transpose();
        Vec3 nv = N.row(v).transpose();

        // Expected normal: radial = (x, y, 0) / r
        Vec3 expected_n(pv.x(), pv.y(), 0);
        expected_n.normalize();

        // Find first face
        int f = -1, corner = -1;
        for (int fi = 0; fi < m.nF; fi++)
            for (int c = 0; c < 3; c++)
                if (m.F(fi, c) == v) { f = fi; corner = c; goto found; }
        found:

        Vec3 p_next = m.V.row(m.F(f, (corner+1)%3)).transpose();
        Vec3 edge = p_next - pv;
        Vec3 ref = edge - edge.dot(nv) * nv;
        double ref_len = ref.norm();
        ref.normalize();
        Vec3 perp = nv.cross(ref);

        std::cout << "v=" << v << " pos=(" << pv.transpose() << ")\n"
                  << "  normal=(" << nv.transpose() << ") expected=(" << expected_n.transpose()
                  << ") dot=" << nv.dot(expected_n) << "\n"
                  << "  edge=(" << edge.transpose() << ")\n"
                  << "  ref=(" << ref.transpose() << ") |before_norm|=" << ref_len << "\n"
                  << "  perp=(" << perp.transpose() << ")\n"
                  << "  theta(f,c)=" << theta(f, corner) << " (" << theta(f,corner)/M_PI*180 << " deg)\n"
                  << "  face=" << f << " corner=" << corner
                  << " verts=(" << m.F(f,0) << "," << m.F(f,1) << "," << m.F(f,2) << ")\n\n";
    }
}

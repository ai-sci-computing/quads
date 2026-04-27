/**
 * Standalone quad-extraction diagnostic.
 *
 * Runs the full pipeline (cross field → stripe pattern → per-face
 * texture coords → planar placement → integer-grid clip + lift) and
 * dumps the extracted quad mesh as an OBJ.
 */
#include "mesh.h"
#include "cross_field.h"
#include "stripe_pattern.h"
#include "layout.h"
#include "quad_extract.h"

#include <chrono>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
inline double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(
        Clock::now() - t0).count();
}
}

int main(int argc, char* argv[]) {
    std::string path = (argc > 1) ? argv[1] : "models/cylinder.obj";
    double freq = (argc > 2) ? std::stod(argv[2]) : 1.0;
    std::string out_path = (argc > 3) ? argv[3] : "/tmp/quads_out.obj";

    std::vector<std::pair<std::string, double>> stages;

    auto t_load = Clock::now();
    Mesh mesh;
    if (!mesh.load_obj(path)) {
        std::cerr << "failed to load " << path << "\n";
        return 1;
    }
    mesh.build();
    stages.push_back({"load+build mesh", ms_since(t_load)});
    std::cerr << "mesh: " << mesh.nV << " V, " << mesh.nF << " F\n";

    auto t_cf = Clock::now();
    CrossFieldResult cf = compute_cross_field(mesh);
    VecXd alpha = cross_field_angles(cf);
    stages.push_back({"cross field", ms_since(t_cf)});

    auto t_sp = Clock::now();
    StripeTiming sp_tim;
    auto sp = compute_stripe_pattern(mesh, alpha, freq, /*hodge_project=*/true,
                                      nullptr, 30, nullptr, &sp_tim);
    stages.push_back({"stripe pattern", ms_since(t_sp)});

    auto t_tc = Clock::now();
    auto ftc = compute_per_face_texture_coords(
        mesh, sp.k_shift, sp.omega, sp.psi, sp.phi);
    stages.push_back({"per-face texture coords", ms_since(t_tc)});

    auto t_pt = Clock::now();
    auto tris = build_placement_triangles(
        mesh, sp, ftc, sp.psi, sp.phi, sp.omega);
    stages.push_back({"placement triangles", ms_since(t_pt)});
    std::cerr << "placement triangles: " << tris.size() << "\n";

    double umin = 1e18, umax = -1e18, vmin = 1e18, vmax = -1e18;
    double max_span_u = 0, max_span_v = 0;
    for (const auto& T : tris) {
        double tu_lo = std::min({T.uv[0].x(), T.uv[1].x(), T.uv[2].x()});
        double tu_hi = std::max({T.uv[0].x(), T.uv[1].x(), T.uv[2].x()});
        double tv_lo = std::min({T.uv[0].y(), T.uv[1].y(), T.uv[2].y()});
        double tv_hi = std::max({T.uv[0].y(), T.uv[1].y(), T.uv[2].y()});
        umin = std::min(umin, tu_lo); umax = std::max(umax, tu_hi);
        vmin = std::min(vmin, tv_lo); vmax = std::max(vmax, tv_hi);
        max_span_u = std::max(max_span_u, tu_hi - tu_lo);
        max_span_v = std::max(max_span_v, tv_hi - tv_lo);
    }
    std::cerr << "(u,v) range: [" << umin << "," << umax << "] × ["
              << vmin << "," << vmax << "]\n";
    std::cerr << "max per-tri span: " << max_span_u << " × " << max_span_v << "\n";

    int hist[5] = {0,0,0,0,0};  // 0, 1, 2, 3, ≥4 int points per triangle
    long long total_ints = 0;
    for (const auto& T : tris) {
        double tu_lo = std::min({T.uv[0].x(), T.uv[1].x(), T.uv[2].x()});
        double tu_hi = std::max({T.uv[0].x(), T.uv[1].x(), T.uv[2].x()});
        double tv_lo = std::min({T.uv[0].y(), T.uv[1].y(), T.uv[2].y()});
        double tv_hi = std::max({T.uv[0].y(), T.uv[1].y(), T.uv[2].y()});
        int npts = 0;
        double A = (T.uv[1].x()-T.uv[0].x())*(T.uv[2].y()-T.uv[0].y())
                 - (T.uv[1].y()-T.uv[0].y())*(T.uv[2].x()-T.uv[0].x());
        if (std::abs(A) < 1e-18) { hist[0]++; continue; }
        for (int nu = (int)std::ceil(tu_lo-1e-9); nu <= (int)std::floor(tu_hi+1e-9); nu++)
        for (int nv = (int)std::ceil(tv_lo-1e-9); nv <= (int)std::floor(tv_hi+1e-9); nv++) {
            double l0 = ((T.uv[1].x()-nu)*(T.uv[2].y()-nv) - (T.uv[1].y()-nv)*(T.uv[2].x()-nu))/A;
            double l1 = ((nu-T.uv[0].x())*(T.uv[2].y()-T.uv[0].y()) - (nv-T.uv[0].y())*(T.uv[2].x()-T.uv[0].x()))/A;
            double l2 = 1.0 - l0 - l1;
            if (l0 >= -1e-9 && l1 >= -1e-9 && l2 >= -1e-9) npts++;
        }
        total_ints += npts;
        hist[std::min(npts, 4)]++;
    }
    std::cerr << "integer points per tri: 0=" << hist[0] << " 1=" << hist[1]
              << " 2=" << hist[2] << " 3=" << hist[3] << " ≥4=" << hist[4]
              << "   total=" << total_ints << "\n";

    std::cerr << "first 5 placements (uv):\n";
    for (size_t i = 0; i < std::min((size_t)5, tris.size()); i++) {
        std::cerr << "  tri " << i << ":";
        for (int c = 0; c < 3; c++)
            std::cerr << " (" << tris[i].uv[c].x() << "," << tris[i].uv[c].y() << ")";
        std::cerr << "\n";
    }

    auto t_eq = Clock::now();
    auto quads = extract_quads(tris);
    stages.push_back({"extract_quads", ms_since(t_eq)});
    std::cerr << "quad vertices: " << quads.V.rows()
              << "   grid edges: " << quads.E.size()
              << "   quad faces: " << quads.F.size() << "\n";

    auto t_pu = Clock::now();
    purify_quads(quads, tris);
    stages.push_back({"purify_quads", ms_since(t_pu)});

    auto t_fh = Clock::now();
    fill_holes_steiner(quads, /*max_edge_factor=*/1.4, &mesh);
    stages.push_back({"fill_holes_steiner", ms_since(t_fh)});

    std::map<int, int> size_histo;
    for (auto& ff : quads.F) size_histo[(int)ff.size()]++;
    std::cerr << "face-size histogram:";
    for (auto& [sz, cnt] : size_histo) std::cerr << " " << sz << "-gon=" << cnt;
    std::cerr << "\n";

    std::vector<int> deg(quads.V.rows(), 0);
    for (auto& e : quads.E) { deg[e[0]]++; deg[e[1]]++; }
    std::map<int, int> deg_histo;
    for (int d : deg) deg_histo[d]++;
    std::cerr << "vertex-degree histogram:";
    for (auto& [d, cnt] : deg_histo) std::cerr << " deg" << d << "=" << cnt;
    std::cerr << "\n";

    // Edges that aren't in any face (candidates for spikes / stray lines).
    std::set<std::pair<int,int>> face_edges;
    for (auto& ff : quads.F)
        for (size_t i = 0; i < ff.size(); i++) {
            int a = ff[i], b = ff[(i+1) % ff.size()];
            if (a > b) std::swap(a, b);
            face_edges.insert({a, b});
        }
    int stray = 0;
    for (auto& e : quads.E) {
        int a = e[0], b = e[1];
        if (a > b) std::swap(a, b);
        if (!face_edges.count({a, b})) stray++;
    }
    std::cerr << "stray edges (not in any face): " << stray << "\n";

    // Watertight + manifold check: every undirected edge of a face
    // must have both directed half-edges occurring exactly once. A
    // closed orientable surface has zero open and zero non-manifold
    // edges.
    std::map<std::pair<int,int>, int> he_count;
    for (auto& ff : quads.F)
        for (size_t i = 0; i < ff.size(); i++)
            he_count[{ff[i], ff[(i + 1) % ff.size()]}]++;
    int n_open = 0, n_nonmanifold = 0;
    std::set<std::pair<int,int>> seen;
    for (auto& [he, c] : he_count) {
        auto rev = std::make_pair(he.second, he.first);
        if (seen.count(rev) || seen.count(he)) continue;
        seen.insert(he);
        int rc = he_count.count(rev) ? he_count[rev] : 0;
        if (c + rc != 2) {
            if (rc == 0) n_open++;
            else n_nonmanifold++;
        }
    }
    std::cerr << "watertight: " << (n_open == 0 && n_nonmanifold == 0
        ? "YES" : "NO")
        << "  (open edges: " << n_open
        << ", non-manifold: " << n_nonmanifold << ")\n";

    // Dump as OBJ. Quad faces are written as-is; OBJ supports polygon faces.
    std::ofstream f(out_path);
    if (!f) { std::cerr << "can't write " << out_path << "\n"; return 2; }
    for (int i = 0; i < quads.V.rows(); i++)
        f << "v " << quads.V(i, 0) << ' ' << quads.V(i, 1)
          << ' ' << quads.V(i, 2) << '\n';
    for (const auto& e : quads.E)
        f << "l " << (e[0] + 1) << ' ' << (e[1] + 1) << '\n';
    for (const auto& q : quads.F) {
        f << 'f';
        for (int v : q) f << ' ' << (v + 1);
        f << '\n';
    }
    std::cerr << "wrote " << out_path << "\n";

    double total = 0;
    for (auto& [_, ms] : stages) total += ms;
    std::cerr << "\n=== timings (ms) ===\n";
    for (auto& [name, ms] : stages)
        std::fprintf(stderr, "  %-26s %8.1f  (%4.1f%%)\n",
            name.c_str(), ms, 100.0 * ms / total);
    std::fprintf(stderr, "  %-26s %8.1f\n", "TOTAL", total);
    std::fprintf(stderr,
        "    stripe internal: omega=%.1f hodge=%.1f matrix=%.1f "
        "factorize=%.1f iterate=%.1f (%d iters)\n",
        sp_tim.omega_ms, sp_tim.hodge_ms, sp_tim.matrix_ms,
        sp_tim.factorize_ms, sp_tim.iterate_ms, sp_tim.iters_run);
    return 0;
}

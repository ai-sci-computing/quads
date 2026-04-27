/**
 * @file streamlines.cpp
 * @brief Per-face streamline tracing implementation.
 */
#include "streamlines.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <random>

std::vector<FaceFrame> build_face_frames(const Mesh& mesh) {
    std::vector<FaceFrame> frames(mesh.nF);
    for (int f = 0; f < mesh.nF; f++) {
        Vec3 p0 = mesh.V.row(mesh.F(f, 0)).transpose();
        Vec3 p1 = mesh.V.row(mesh.F(f, 1)).transpose();
        Vec3 p2 = mesh.V.row(mesh.F(f, 2)).transpose();
        Vec3 n_raw = (p1 - p0).cross(p2 - p0);
        double nn = n_raw.norm();
        Vec3 N = (nn > 1e-30) ? (n_raw / nn) : Vec3(0, 0, 1);
        Vec3 e1_raw = p1 - p0;
        double e1n = e1_raw.norm();
        Vec3 e1 = (e1n > 1e-30) ? (e1_raw / e1n) : Vec3(1, 0, 0);
        Vec3 e2 = N.cross(e1);

        FaceFrame& ff = frames[f];
        ff.origin = p0;
        ff.N = N;
        ff.e1 = e1;
        ff.e2 = e2;

        auto proj = [&](const Vec3& p) -> Eigen::RowVector2d {
            Vec3 d = p - p0;
            return Eigen::RowVector2d(d.dot(e1), d.dot(e2));
        };
        ff.V2.row(0) = proj(p0);
        ff.V2.row(1) = proj(p1);
        ff.V2.row(2) = proj(p2);

        for (int c = 0; c < 3; c++) {
            int va = mesh.F(f, c);
            int vb = mesh.F(f, (c + 1) % 3);
            int nbr = -1;
            for (auto& [w, ei] : mesh.adj[va]) {
                if (w == vb) {
                    int f0 = mesh.edges[ei].f0;
                    int f1 = mesh.edges[ei].f1;
                    nbr = (f0 == f) ? f1 : f0;
                    break;
                }
            }
            ff.neighbor[c] = nbr;
        }
    }
    return frames;
}

std::vector<Vec3> compute_face_arm0(const Mesh& mesh,
                                     const Eigen::MatrixXd& theta,
                                     const std::vector<FaceFrame>& frames,
                                     const VecXd& alpha) {
    std::vector<Vec3> out(mesh.nF);
    for (int f = 0; f < mesh.nF; f++) {
        int v0 = mesh.F(f, 0);
        double rel = alpha[v0] - theta(f, 0);
        // Canonical representative among the 4 arms: pick the one most
        // aligned with `e1` (the face's first halfedge direction). This
        // choice is invariant under ±π/2 lift shifts of α: a shift just
        // permutes the 4 arms, and we always pick the same 3D direction.
        // Without this, small face-Poisson patches that shift α by ~π/2
        // at some vertex cause the seeded arm to flip and streamlines
        // "jump" between frames.
        double q = std::fmod(rel, M_PI_2);
        if (q < -M_PI_4) q += M_PI_2;
        else if (q >  M_PI_4) q -= M_PI_2;
        out[f] = std::cos(q) * frames[f].e1 + std::sin(q) * frames[f].e2;
    }
    return out;
}

std::vector<int> choose_streamline_seeds(int nF, int target_count) {
    std::vector<int> seeds;
    if (nF <= 0) return seeds;
    if (target_count >= nF) {
        seeds.resize(nF);
        for (int i = 0; i < nF; i++) seeds[i] = i;
        return seeds;
    }
    int stride = nF / target_count;
    if (stride < 1) stride = 1;
    seeds.reserve(nF / stride + 1);
    for (int f = 0; f < nF; f += stride) seeds.push_back(f);
    return seeds;
}

std::vector<int> choose_streamline_seeds_random(
    int nF, int target_count,
    const std::vector<int>& candidate_faces,
    unsigned rng_seed) {
    std::vector<int> pool;
    if (!candidate_faces.empty()) {
        pool = candidate_faces;
    } else {
        pool.resize(nF);
        for (int i = 0; i < nF; i++) pool[i] = i;
    }
    if ((int)pool.size() <= target_count) return pool;

    std::mt19937 rng(rng_seed);
    std::shuffle(pool.begin(), pool.end(), rng);
    pool.resize(target_count);
    std::sort(pool.begin(), pool.end());
    return pool;
}

namespace {

Eigen::Vector2d to_2d(const FaceFrame& ff, const Vec3& p) {
    Vec3 d = p - ff.origin;
    return Eigen::Vector2d(d.dot(ff.e1), d.dot(ff.e2));
}

Vec3 to_3d(const FaceFrame& ff, const Eigen::Vector2d& q) {
    return ff.origin + q.x() * ff.e1 + q.y() * ff.e2;
}

// Find the earliest edge the ray p2 + t·d2 (t > 0) exits through.
// Returns the exit parameter and the corner c (edge goes c → c+1).
bool find_exit(const FaceFrame& ff,
               const Eigen::Vector2d& p2, const Eigen::Vector2d& d2,
               double& exit_t, int& exit_c) {
    double best_t = std::numeric_limits<double>::infinity();
    int best_c = -1;
    for (int c = 0; c < 3; c++) {
        Eigen::Vector2d A = ff.V2.row(c).transpose();
        Eigen::Vector2d B = ff.V2.row((c + 1) % 3).transpose();
        Eigen::Vector2d C = ff.V2.row((c + 2) % 3).transpose();
        Eigen::Vector2d edge = B - A;
        Eigen::Vector2d nrm(-edge.y(), edge.x());  // 90° CCW of edge
        if (nrm.dot(C - A) > 0) nrm = -nrm;        // make outward
        double nd = nrm.dot(d2);
        if (nd <= 1e-14) continue;                 // not heading outward through this edge
        double t = nrm.dot(A - p2) / nd;
        if (t > 1e-12 && t < best_t) {
            best_t = t;
            best_c = c;
        }
    }
    exit_t = best_t;
    exit_c = best_c;
    return best_c >= 0;
}

void trace_one_direction(const std::vector<FaceFrame>& frames,
                          const std::vector<Vec3>& face_arm0,
                          int start_face, Vec3 start_pos, Vec3 start_dir,
                          double step_size, int max_in_face_steps,
                          std::vector<Vec3>& out_points) {
    double dn = start_dir.norm();
    if (dn < 1e-14) return;
    int f = start_face;
    Vec3 p = start_pos;
    Vec3 d = start_dir / dn;
    out_points.push_back(p);

    const int hard_iter_cap = max_in_face_steps * 4 + 16;
    int in_face_steps = 0;

    for (int iter = 0; iter < hard_iter_cap && in_face_steps < max_in_face_steps; iter++) {
        const FaceFrame& ff = frames[f];
        Eigen::Vector2d p2 = to_2d(ff, p);
        Eigen::Vector2d d2(d.dot(ff.e1), d.dot(ff.e2));
        double d2n = d2.norm();
        if (d2n < 1e-12) return;
        d2 /= d2n;

        double exit_t;
        int exit_c;
        if (!find_exit(ff, p2, d2, exit_t, exit_c)) return;

        if (exit_t >= step_size) {
            Eigen::Vector2d q2 = p2 + step_size * d2;
            p = to_3d(ff, q2);
            out_points.push_back(p);
            in_face_steps++;
        } else {
            Eigen::Vector2d q2 = p2 + exit_t * d2;
            p = to_3d(ff, q2);
            out_points.push_back(p);
            int nbr = ff.neighbor[exit_c];
            if (nbr < 0) return;
            const FaceFrame& gf = frames[nbr];
            Vec3 d_proj = d - d.dot(gf.N) * gf.N;
            double dpn = d_proj.norm();
            if (dpn < 1e-14) return;
            d_proj /= dpn;
            Vec3 arm0 = face_arm0[nbr];
            Vec3 arm1 = gf.N.cross(arm0);
            Vec3 arms[4] = {arm0, arm1, -arm0, -arm1};
            double best_dot = -1e9;
            int best_k = 0;
            for (int k = 0; k < 4; k++) {
                double dp = arms[k].dot(d_proj);
                if (dp > best_dot) { best_dot = dp; best_k = k; }
            }
            d = arms[best_k];
            f = nbr;
        }
    }
}

}  // namespace

StreamlineSet trace_streamlines(const Mesh& mesh,
                                 const std::vector<FaceFrame>& frames,
                                 const std::vector<Vec3>& face_arm0,
                                 const std::vector<int>& seed_faces,
                                 double step_size,
                                 int max_steps_per_direction) {
    StreamlineSet set;
    std::vector<Vec3> all_nodes;
    all_nodes.reserve(seed_faces.size() * (2 * max_steps_per_direction + 1));
    set.edges.reserve(seed_faces.size() * 2 * max_steps_per_direction);

    auto emit_polyline = [&](int sf, Vec3 center, Vec3 seed_dir) {
        if (seed_dir.norm() < 1e-14) return;
        std::vector<Vec3> fwd, bwd;
        trace_one_direction(frames, face_arm0, sf, center, seed_dir,
                             step_size, max_steps_per_direction, fwd);
        trace_one_direction(frames, face_arm0, sf, center, -seed_dir,
                             step_size, max_steps_per_direction, bwd);
        int base = (int)all_nodes.size();
        for (auto it = bwd.rbegin(); it != bwd.rend(); ++it)
            all_nodes.push_back(*it);
        for (size_t i = 1; i < fwd.size(); i++)
            all_nodes.push_back(fwd[i]);
        int end = (int)all_nodes.size();
        for (int i = base; i < end - 1; i++)
            set.edges.push_back({i, i + 1});
    };

    for (int sf : seed_faces) {
        if (sf < 0 || sf >= mesh.nF) continue;
        Vec3 p0 = mesh.V.row(mesh.F(sf, 0)).transpose();
        Vec3 p1 = mesh.V.row(mesh.F(sf, 1)).transpose();
        Vec3 p2 = mesh.V.row(mesh.F(sf, 2)).transpose();
        Vec3 center = (p0 + p1 + p2) / 3.0;
        Vec3 arm0 = face_arm0[sf];
        Vec3 arm1 = frames[sf].N.cross(arm0);
        emit_polyline(sf, center, arm0);
        emit_polyline(sf, center, arm1);
    }

    set.nodes.resize((int)all_nodes.size(), 3);
    for (size_t i = 0; i < all_nodes.size(); i++)
        set.nodes.row((int)i) = all_nodes[i].transpose();
    return set;
}

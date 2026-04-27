#include "quad_extract.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <memory>
#include <set>
#include <unordered_map>
#include <vector>

namespace {

inline double signed_area2(const Eigen::Vector2d& a,
                           const Eigen::Vector2d& b,
                           const Eigen::Vector2d& c) {
    return (b.x() - a.x()) * (c.y() - a.y())
         - (b.y() - a.y()) * (c.x() - a.x());
}

// 3D position hash bucket for dedup.
using GridKey = std::array<int64_t, 3>;
struct GridKeyHash {
    size_t operator()(const GridKey& k) const noexcept {
        size_t h = (uint64_t)k[0] * 0x9E3779B97F4A7C15ULL;
        h ^= (uint64_t)k[1] + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
        h ^= (uint64_t)k[2] + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
        return h;
    }
};

struct Int2 { int a, b; };
struct Int2Hash {
    size_t operator()(const std::pair<int,int>& p) const noexcept {
        return (uint64_t)p.first * 0x9E3779B97F4A7C15ULL
             ^ ((uint64_t)p.second + 0x9E3779B97F4A7C15ULL);
    }
};

struct Quad4Hash {
    size_t operator()(const std::array<int,4>& a) const noexcept {
        size_t h = 0;
        for (int i = 0; i < 4; i++)
            h ^= (uint64_t)a[i] + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
        return h;
    }
};

}  // namespace

QuadMesh extract_quads(const std::vector<PlacementTri>& tris,
                        bool use_branch_centroid_attractor) {
    // Per-triangle: collect points on each u-isoline and v-isoline
    // (boundary crossings + interior integer intersections), lift to 3D,
    // dedup 3D positions globally, and emit edges between consecutive
    // points along each isoline segment. Monodromy is a non-issue:
    // dedup happens in 3D, not in (u, v).

    // 3D bbox → bin tolerance.
    Eigen::Vector3d bmin = Eigen::Vector3d::Constant( 1e18);
    Eigen::Vector3d bmax = Eigen::Vector3d::Constant(-1e18);
    for (const auto& T : tris)
        for (int c = 0; c < 3; c++) {
            bmin = bmin.cwiseMin(T.xyz[c]);
            bmax = bmax.cwiseMax(T.xyz[c]);
        }
    double diag = (bmax - bmin).norm();
    double bin_size = std::max(diag * 1e-8, 1e-12);

    std::unordered_map<GridKey, int, GridKeyHash> pos_to_idx;
    std::vector<Eigen::Vector3d> positions;
    std::vector<Eigen::Vector3d> normal_sum;  // accumulated triangle normals

    auto bin_of = [&](const Eigen::Vector3d& X) -> GridKey {
        return {(int64_t)std::floor(X.x() / bin_size),
                (int64_t)std::floor(X.y() / bin_size),
                (int64_t)std::floor(X.z() / bin_size)};
    };
    auto dedup_pos = [&](const Eigen::Vector3d& X) -> int {
        GridKey kc = bin_of(X);
        double tol2 = (2.0 * bin_size) * (2.0 * bin_size);
        for (int dx = -1; dx <= 1; dx++)
        for (int dy = -1; dy <= 1; dy++)
        for (int dz = -1; dz <= 1; dz++) {
            GridKey k{kc[0] + dx, kc[1] + dy, kc[2] + dz};
            auto it = pos_to_idx.find(k);
            if (it == pos_to_idx.end()) continue;
            if ((positions[it->second] - X).squaredNorm() < tol2)
                return it->second;
        }
        int idx = (int)positions.size();
        positions.push_back(X);
        normal_sum.push_back(Eigen::Vector3d::Zero());
        pos_to_idx[kc] = idx;
        return idx;
    };

    // Edge dedup uses the (smaller_idx, larger_idx) pair.
    std::unordered_map<std::pair<int,int>, bool, Int2Hash> edge_set;
    auto add_edge = [&](int a, int b) {
        if (a == b) return;
        if (a > b) std::swap(a, b);
        edge_set.insert({{a, b}, true});
    };

    constexpr double kEps = 1e-9;

    for (const auto& T : tris) {
        double A = signed_area2(T.uv[0], T.uv[1], T.uv[2]);
        if (std::abs(A) < 1e-18) continue;
        Eigen::Vector3d tri_normal = (T.xyz[1] - T.xyz[0]).cross(T.xyz[2] - T.xyz[0]);
        if (tri_normal.norm() < 1e-18) tri_normal = Eigen::Vector3d::UnitZ();

        double u_min = std::min({T.uv[0].x(), T.uv[1].x(), T.uv[2].x()});
        double u_max = std::max({T.uv[0].x(), T.uv[1].x(), T.uv[2].x()});
        double v_min = std::min({T.uv[0].y(), T.uv[1].y(), T.uv[2].y()});
        double v_max = std::max({T.uv[0].y(), T.uv[1].y(), T.uv[2].y()});

        // u-isoline (n_u, v) points per isoline; v-isoline (u, n_v) per isoline.
        std::unordered_map<int, std::vector<std::pair<double, int>>> u_iso;
        std::unordered_map<int, std::vector<std::pair<double, int>>> v_iso;

        // Interior (n_u, n_v) intersections.
        int n_u_lo = (int)std::ceil (u_min - kEps);
        int n_u_hi = (int)std::floor(u_max + kEps);
        int n_v_lo = (int)std::ceil (v_min - kEps);
        int n_v_hi = (int)std::floor(v_max + kEps);
        for (int n_u = n_u_lo; n_u <= n_u_hi; n_u++)
        for (int n_v = n_v_lo; n_v <= n_v_hi; n_v++) {
            Eigen::Vector2d P((double)n_u, (double)n_v);
            double l0 = signed_area2(P,       T.uv[1], T.uv[2]) / A;
            double l1 = signed_area2(T.uv[0], P,       T.uv[2]) / A;
            double l2 = 1.0 - l0 - l1;
            if (l0 < -kEps || l1 < -kEps || l2 < -kEps) continue;
            Eigen::Vector3d X = l0 * T.xyz[0] + l1 * T.xyz[1] + l2 * T.xyz[2];
            int gi = dedup_pos(X);
            normal_sum[gi] += tri_normal;
            u_iso[n_u].push_back({(double)n_v, gi});
            v_iso[n_v].push_back({(double)n_u, gi});
        }

        // Boundary crossings on each of the 3 triangle edges.
        for (int e = 0; e < 3; e++) {
            int a = e, b = (e + 1) % 3;
            const auto& Pa = T.uv[a];
            const auto& Pb = T.uv[b];
            const auto& Xa = T.xyz[a];
            const auto& Xb = T.xyz[b];
            double ua = Pa.x(), ub = Pb.x();
            double va = Pa.y(), vb = Pb.y();

            double du = ub - ua;
            if (std::abs(du) > 1e-15) {
                int lo = (int)std::ceil (std::min(ua, ub) - kEps);
                int hi = (int)std::floor(std::max(ua, ub) + kEps);
                for (int n_u = lo; n_u <= hi; n_u++) {
                    double t = ((double)n_u - ua) / du;
                    if (t < -kEps || t > 1.0 + kEps) continue;
                    t = std::clamp(t, 0.0, 1.0);
                    double v_at = va + t * (vb - va);
                    Eigen::Vector3d X = (1.0 - t) * Xa + t * Xb;
                    int gi = dedup_pos(X);
                    normal_sum[gi] += tri_normal;
                    u_iso[n_u].push_back({v_at, gi});
                }
            }
            double dv = vb - va;
            if (std::abs(dv) > 1e-15) {
                int lo = (int)std::ceil (std::min(va, vb) - kEps);
                int hi = (int)std::floor(std::max(va, vb) + kEps);
                for (int n_v = lo; n_v <= hi; n_v++) {
                    double t = ((double)n_v - va) / dv;
                    if (t < -kEps || t > 1.0 + kEps) continue;
                    t = std::clamp(t, 0.0, 1.0);
                    double u_at = ua + t * (ub - ua);
                    Eigen::Vector3d X = (1.0 - t) * Xa + t * Xb;
                    int gi = dedup_pos(X);
                    normal_sum[gi] += tri_normal;
                    v_iso[n_v].push_back({u_at, gi});
                }
            }
        }

        // Emit edges between consecutive points along each isoline segment.
        for (auto& [n_u, pts] : u_iso) {
            std::sort(pts.begin(), pts.end(),
                      [](auto& l, auto& r) { return l.first < r.first; });
            for (size_t i = 0; i + 1 < pts.size(); i++)
                add_edge(pts[i].second, pts[i + 1].second);
        }
        for (auto& [n_v, pts] : v_iso) {
            std::sort(pts.begin(), pts.end(),
                      [](auto& l, auto& r) { return l.first < r.first; });
            for (size_t i = 0; i + 1 < pts.size(); i++)
                add_edge(pts[i].second, pts[i + 1].second);
        }
    }

    // The raw graph has two kinds of nodes: true quad corners (integer
    // isoline intersections inside some triangle) and "through" crossings
    // where an isoline cuts a mesh edge. Only the first kind are quad
    // vertices; the second kind are degree-2 waypoints on a single
    // isoline segment. Collapse chains of waypoints so the output has
    // only corners + shortcut edges between them.

    int N = (int)positions.size();
    std::vector<std::vector<int>> adj(N);
    for (auto& [ab, _] : edge_set) {
        adj[ab.first].push_back(ab.second);
        adj[ab.second].push_back(ab.first);
    }
    std::vector<bool> is_corner(N, false);
    for (int i = 0; i < N; i++)
        is_corner[i] = ((int)adj[i].size() != 2);

    // Walk from each corner along each outgoing edge until the next corner.
    std::unordered_map<std::pair<int,int>, bool, Int2Hash> short_edges;
    auto add_short = [&](int a, int b) {
        if (a == b) return;
        if (a > b) std::swap(a, b);
        short_edges.insert({{a, b}, true});
    };
    for (int a = 0; a < N; a++) {
        if (!is_corner[a]) continue;
        for (int n0 : adj[a]) {
            int prev = a, cur = n0;
            int steps = 0;
            while (!is_corner[cur] && steps < N) {
                int nxt = -1;
                for (int q : adj[cur]) if (q != prev) { nxt = q; break; }
                if (nxt < 0) break;
                prev = cur;
                cur = nxt;
                steps++;
            }
            if (cur != a) add_short(a, cur);
        }
    }

    // --- Spike resolution pass.
    //
    // A "spike" is a corner with degree 1 in the corner graph — a
    // dangling isoline that didn't continue into a neighboring triangle
    // (usually a numerically fragile fan sub-triangle at a branch face).
    //
    // Two-stage resolution:
    //
    // (1) Branch-centroid attractor: each branch face is a singularity.
    //     Its centroid is the valence-(3 or 5) vertex the spikes should
    //     resolve into. Collect all spikes within 2·mean_edge_len of the
    //     centroid and union them into a single corner at the centroid
    //     3D position. This is the principled fix — the centroid is the
    //     actual singularity location on the surface.
    //
    // (2) Generic proximity snap: for any remaining spike, union with
    //     the nearest other corner within 0.6·mean_edge_len. Catches
    //     stray spikes not associated with a branch face.
    //
    // After unions, re-collapse degree-2 chains that may have formed
    // (e.g., two spikes that merged into a single point now linking two
    // regular corners).
    {
        std::vector<int> degree(N, 0);
        for (auto& [ab, _] : short_edges) {
            degree[ab.first]++;
            degree[ab.second]++;
        }

        double sum_len = 0;
        int n_len = 0;
        for (auto& [ab, _] : short_edges) {
            sum_len += (positions[ab.first] - positions[ab.second]).norm();
            n_len++;
        }
        double mean_len = (n_len > 0) ? sum_len / n_len : 1.0;

        std::vector<int> parent(N);
        for (int i = 0; i < N; i++) parent[i] = i;
        std::function<int(int)> find = [&](int x) {
            while (parent[x] != x) { parent[x] = parent[parent[x]]; x = parent[x]; }
            return x;
        };
        auto unite = [&](int a, int b) {
            a = find(a); b = find(b);
            if (a == b) return;
            parent[a] = b;
        };

        // (1) Branch-centroid attractor (optional).
        //
        // Each spike attaches to its NEAREST branch centroid (within a
        // conservative radius). On the rounded cube at ν=15 this
        // collapses the 3 spikes per broken singularity into a valence-3
        // cone point at the actual singularity; on fine meshes with
        // clustered singularities it can over-merge, so it's off by
        // default.
        std::unordered_map<int, Eigen::Vector3d> pos_override;
        if (use_branch_centroid_attractor) {
            std::vector<Eigen::Vector3d> centroids;
            for (const auto& T : tris)
                if (T.branch_face >= 0) {
                    bool seen = false;
                    for (const auto& C : centroids)
                        if ((C - T.xyz[2]).squaredNorm() < 1e-24) { seen = true; break; }
                    if (!seen) centroids.push_back(T.xyz[2]);
                }

            double attract_r = 0.8 * mean_len;
            double attract_r2 = attract_r * attract_r;
            std::vector<int> centroid_anchor(centroids.size(), -1);
            for (int v = 0; v < N; v++) {
                if (!is_corner[v] || degree[v] != 1) continue;
                int best_c = -1;
                double best_d2 = attract_r2;
                for (size_t ci = 0; ci < centroids.size(); ci++) {
                    double d2 = (positions[v] - centroids[ci]).squaredNorm();
                    if (d2 < best_d2) { best_d2 = d2; best_c = (int)ci; }
                }
                if (best_c < 0) continue;
                if (centroid_anchor[best_c] < 0) centroid_anchor[best_c] = v;
                else                             unite(v, centroid_anchor[best_c]);
            }
            for (size_t ci = 0; ci < centroids.size(); ci++)
                if (centroid_anchor[ci] >= 0)
                    pos_override[find(centroid_anchor[ci])] = centroids[ci];
        }

        // (2) Generic spike-proximity snap.
        double snap_tol = 0.5 * mean_len;
        double snap_tol2 = snap_tol * snap_tol;
        for (int v = 0; v < N; v++) {
            if (!is_corner[v] || degree[v] != 1) continue;
            if (find(v) != v) continue;  // already merged by attractor
            double best = snap_tol2;
            int best_w = -1;
            for (int w = 0; w < N; w++) {
                if (w == v || !is_corner[w]) continue;
                double d2 = (positions[v] - positions[w]).squaredNorm();
                if (d2 < best) { best = d2; best_w = w; }
            }
            if (best_w >= 0) unite(v, best_w);
        }

        // Apply unions to short_edges.
        std::unordered_map<std::pair<int,int>, bool, Int2Hash> merged;
        for (auto& [ab, _] : short_edges) {
            int a = find(ab.first), b = find(ab.second);
            if (a == b) continue;
            if (a > b) std::swap(a, b);
            merged.insert({{a, b}, true});
        }
        short_edges = merged;
        for (int v = 0; v < N; v++)
            if (is_corner[v] && find(v) != v) is_corner[v] = false;

        // Override positions for branch-centroid roots.
        for (auto& [r, C] : pos_override) {
            int canon = find(r);
            positions[canon] = C;
        }

        // Re-collapse any degree-2 chains newly formed by merges.
        std::vector<int> deg2(N, 0);
        for (auto& [ab, _] : short_edges) { deg2[ab.first]++; deg2[ab.second]++; }
        std::vector<std::vector<int>> nbr2(N);
        for (auto& [ab, _] : short_edges) {
            nbr2[ab.first].push_back(ab.second);
            nbr2[ab.second].push_back(ab.first);
        }
        for (int v = 0; v < N; v++)
            if (is_corner[v] && deg2[v] == 2) is_corner[v] = false;

        std::unordered_map<std::pair<int,int>, bool, Int2Hash> re;
        auto re_add = [&](int a, int b) {
            if (a == b) return;
            if (a > b) std::swap(a, b);
            re.insert({{a, b}, true});
        };
        for (int a = 0; a < N; a++) {
            if (!is_corner[a]) continue;
            for (int n0 : nbr2[a]) {
                int prev = a, cur = n0;
                int steps = 0;
                while (!is_corner[cur] && steps < N) {
                    int nxt = -1;
                    for (int q : nbr2[cur]) if (q != prev) { nxt = q; break; }
                    if (nxt < 0) break;
                    prev = cur;
                    cur = nxt;
                    steps++;
                }
                if (cur != a) re_add(a, cur);
            }
        }
        short_edges = re;
    }

    // Reindex corners.
    std::vector<int> old_to_new(N, -1);
    int M = 0;
    for (int i = 0; i < N; i++) if (is_corner[i]) old_to_new[i] = M++;

    QuadMesh out;
    out.V.resize(M, 3);
    std::vector<Eigen::Vector3d> corner_normal(M, Eigen::Vector3d::Zero());
    for (int i = 0; i < N; i++)
        if (is_corner[i]) {
            out.V.row(old_to_new[i]) = positions[i].transpose();
            corner_normal[old_to_new[i]] = normal_sum[i];
        }
    for (int i = 0; i < M; i++) {
        double n = corner_normal[i].norm();
        if (n > 1e-18) corner_normal[i] /= n;
    }
    out.E.reserve(short_edges.size());
    for (auto& [ab, _] : short_edges)
        out.E.push_back({old_to_new[ab.first], old_to_new[ab.second]});

    // --- Walk 4-cycles.
    //
    // Cyclic-order shortcut neighbors at each corner by tangent-plane
    // atan2 using the corner's accumulated normal. At an incoming edge
    // p → c, the NEXT edge around the quad is the entry in c's cyclic
    // order immediately CLOCKWISE from p (i.e., position (p_idx − 1)
    // in the CCW list). This traces the quad that sits on the "left"
    // of the directed edge p → c.
    //
    // Valence-4 corners contribute 4 quads (one per outgoing edge).
    // Valence-3 / 5 corners around singularities contribute 3 or 5
    // incomplete walks; the ones that close cleanly at length 4 are
    // still good quads. Each quad is emitted once per corner, so the
    // 4 per-corner emits are deduped by sorting the 4 vertices.
    std::vector<std::vector<int>> short_adj(M);
    for (const auto& e : out.E) {
        short_adj[e[0]].push_back(e[1]);
        short_adj[e[1]].push_back(e[0]);
    }
    // Spike neighbors (degree 1 in the corner graph) are excluded from
    // the cyclic ring: otherwise a walker rotating around a corner U
    // whose ring happens to include a spike V picks V as nxt, bounces,
    // and fails to close the true face containing U. Spikes themselves
    // remain in the graph (and are visible in out.E), just invisible to
    // the walker.
    std::vector<std::vector<int>> cyc(M);
    for (int v = 0; v < M; v++) {
        const auto& nbrs = short_adj[v];
        if (nbrs.size() < 2) continue;
        Eigen::Vector3d n = corner_normal[v];
        if (n.squaredNorm() < 1e-18) n = Eigen::Vector3d::UnitZ();
        Eigen::Vector3d ex = (std::abs(n.x()) < 0.9) ? Eigen::Vector3d::UnitX()
                                                     : Eigen::Vector3d::UnitY();
        ex = (ex - n * ex.dot(n)).normalized();
        Eigen::Vector3d ey = n.cross(ex);
        std::vector<std::pair<double, int>> by_ang;
        by_ang.reserve(nbrs.size());
        Eigen::Vector3d V = out.V.row(v).transpose();
        for (int u : nbrs) {
            if (short_adj[u].size() == 1) continue;  // skip spikes
            Eigen::Vector3d d = out.V.row(u).transpose() - V;
            by_ang.push_back({std::atan2(d.dot(ey), d.dot(ex)), u});
        }
        std::sort(by_ang.begin(), by_ang.end());
        cyc[v].reserve(by_ang.size());
        for (auto& [a, u] : by_ang) cyc[v].push_back(u);
    }

    auto idx_of = [](const std::vector<int>& ring, int target) -> int {
        for (int i = 0; i < (int)ring.size(); i++)
            if (ring[i] == target) return i;
        return -1;
    };

    // Face cycles are dedup'd by the sorted multiset of their vertex
    // indices. Each physical face gets walked once per side (one per
    // incident corner, each starting direction), so we'd otherwise see
    // it k times for a k-gon.
    struct FaceKeyHash {
        size_t operator()(const std::vector<int>& a) const noexcept {
            size_t h = a.size();
            for (int x : a) h ^= (uint64_t)x + 0x9E3779B97F4A7C15ULL
                                 + (h << 6) + (h >> 2);
            return h;
        }
    };
    std::unordered_map<std::vector<int>, bool, FaceKeyHash> face_seen;

    constexpr int kMaxSides = 8;

    for (int v0 = 0; v0 < M; v0++) {
        for (int v1 : short_adj[v0]) {
            int prev = v0, cur = v1;
            std::vector<int> face{v0};
            bool closed = false;
            for (int step = 0; step < kMaxSides; step++) {
                const auto& ring = cyc[cur];
                if (ring.empty()) break;
                int p = idx_of(ring, prev);
                if (p < 0) break;
                int nxt = ring[(p + (int)ring.size() - 1) % (int)ring.size()];
                face.push_back(cur);
                if (nxt == v0) { closed = true; break; }
                if (nxt == prev) break;  // bounced off a spike — no closure
                prev = cur;
                cur = nxt;
            }
            if (!closed || face.size() < 3) continue;
            std::vector<int> key = face;
            std::sort(key.begin(), key.end());
            if (face_seen.count(key)) continue;
            face_seen[key] = true;
            out.F.push_back(face);
        }
    }

    // --- Collapse small edges.
    //
    // Any grid edge whose 3D length is a small fraction of the median
    // edge length is parasitic (usually two corners that should have
    // been one, leftover from numerical near-coincidence). Merge the
    // two endpoints; faces that contained both lose one vertex, so a
    // 5-gon with one short side becomes a quad, a 6-gon with one short
    // side becomes a pentagon, etc.
    if (!out.E.empty()) {
        std::vector<double> lens;
        lens.reserve(out.E.size());
        for (auto& e : out.E)
            lens.push_back((out.V.row(e[0]) - out.V.row(e[1])).norm());
        std::vector<double> sorted_lens = lens;
        std::sort(sorted_lens.begin(), sorted_lens.end());
        double median = sorted_lens[sorted_lens.size() / 2];
        double collapse_tol = 0.3 * median;

        int M2 = (int)out.V.rows();
        std::vector<int> par(M2);
        for (int i = 0; i < M2; i++) par[i] = i;
        std::function<int(int)> f2 = [&](int x) {
            while (par[x] != x) { par[x] = par[par[x]]; x = par[x]; }
            return x;
        };
        auto u2 = [&](int a, int b) {
            a = f2(a); b = f2(b);
            if (a != b) par[a] = b;
        };
        bool any = false;
        for (size_t i = 0; i < out.E.size(); i++) {
            if (lens[i] < collapse_tol) { u2(out.E[i][0], out.E[i][1]); any = true; }
        }
        if (any) {
            std::vector<int> rix(M2, -1);
            int K = 0;
            Eigen::MatrixXd V2(M2, 3);
            for (int v = 0; v < M2; v++) {
                int r = f2(v);
                if (rix[r] < 0) { rix[r] = K; V2.row(K) = out.V.row(r); K++; }
                rix[v] = rix[r];
            }
            V2.conservativeResize(K, 3);
            out.V = V2;

            std::unordered_map<std::pair<int,int>, bool, Int2Hash> ne;
            for (auto& e : out.E) {
                int a = rix[e[0]], b = rix[e[1]];
                if (a == b) continue;
                if (a > b) std::swap(a, b);
                ne.insert({{a, b}, true});
            }
            out.E.clear();
            for (auto& [ab, _] : ne) out.E.push_back({ab.first, ab.second});

            std::vector<std::vector<int>> nF;
            nF.reserve(out.F.size());
            for (auto& f : out.F) {
                std::vector<int> nf;
                for (int v : f) {
                    int nv = rix[v];
                    if (nf.empty() || nf.back() != nv) nf.push_back(nv);
                }
                if (nf.size() > 1 && nf.front() == nf.back()) nf.pop_back();
                if (nf.size() >= 3) nF.push_back(std::move(nf));
            }
            out.F = std::move(nF);
        }
    }

    // --- Delete spikes.
    //
    // The walker already skips degree-1 neighbors when building faces,
    // so any remaining degree-1 vertex is a pure stub that isn't a
    // corner of any face. Delete it and its single edge; repeat until
    // no spike is left (collapsing a spike can expose its neighbor as
    // a new spike).
    while (true) {
        int Mc = (int)out.V.rows();
        std::vector<int> deg(Mc, 0);
        for (auto& e : out.E) { deg[e[0]]++; deg[e[1]]++; }
        bool any = false;
        std::vector<int> rix(Mc, -1);
        int K = 0;
        Eigen::MatrixXd V2(Mc, 3);
        for (int v = 0; v < Mc; v++) {
            if (deg[v] == 1) { any = true; continue; }
            V2.row(K) = out.V.row(v);
            rix[v] = K++;
        }
        if (!any) break;
        V2.conservativeResize(K, 3);
        out.V = V2;
        std::vector<std::array<int,2>> E2;
        E2.reserve(out.E.size());
        for (auto& e : out.E) {
            if (rix[e[0]] < 0 || rix[e[1]] < 0) continue;
            E2.push_back({rix[e[0]], rix[e[1]]});
        }
        out.E = std::move(E2);
        std::vector<std::vector<int>> F2;
        F2.reserve(out.F.size());
        for (auto& f : out.F) {
            std::vector<int> nf;
            bool bad = false;
            for (int u : f) {
                if (rix[u] < 0) { bad = true; break; }
                nf.push_back(rix[u]);
            }
            if (!bad) F2.push_back(std::move(nf));
        }
        out.F = std::move(F2);
    }

    // --- Split hexagons by their shortest opposite-corner diagonal.
    //
    // A 6-gon has three candidate long diagonals (corners i and i+3);
    // each splits it into two quads. Picking the shortest keeps the
    // resulting quads closest to square.
    {
        std::vector<std::vector<int>> new_F;
        new_F.reserve(out.F.size());
        for (auto& f : out.F) {
            if (f.size() != 6) { new_F.push_back(f); continue; }
            int best = 0;
            double best_len = std::numeric_limits<double>::infinity();
            for (int i = 0; i < 3; i++) {
                double l = (out.V.row(f[i]) - out.V.row(f[i + 3])).norm();
                if (l < best_len) { best_len = l; best = i; }
            }
            std::vector<int> A(4), B(4);
            for (int k = 0; k < 4; k++) A[k] = f[(best + k) % 6];
            for (int k = 0; k < 4; k++) B[k] = f[(best + 3 + k) % 6];
            new_F.push_back(std::move(A));
            new_F.push_back(std::move(B));
            int a = f[best], b = f[(best + 3) % 6];
            if (a > b) std::swap(a, b);
            out.E.push_back({a, b});
        }
        out.F = std::move(new_F);
    }

    // --- Final compaction: drop any orphan (degree-0) vertex left over
    // from collapses.
    {
        int M3 = (int)out.V.rows();
        std::vector<int> deg(M3, 0);
        for (auto& e : out.E) { deg[e[0]]++; deg[e[1]]++; }
        std::vector<int> rix(M3, -1);
        int K = 0;
        Eigen::MatrixXd V2(M3, 3);
        for (int v = 0; v < M3; v++) {
            if (deg[v] == 0) continue;
            V2.row(K) = out.V.row(v);
            rix[v] = K++;
        }
        if (K < M3) {
            V2.conservativeResize(K, 3);
            out.V = V2;
            for (auto& e : out.E) { e[0] = rix[e[0]]; e[1] = rix[e[1]]; }
            for (auto& f : out.F)
                for (int& u : f) u = rix[u];
        }
    }

    return out;
}

namespace {

// Iteratively drop quads that produce noisy boundary geometry:
//   * Ear/floater: ≥ 3 of 4 edges on the open boundary. The quad is
//     a single-quad finger jutting into the hole.
//   * Reflex corner: any vertex of the quad has only this quad as
//     its incident kept quad (k=1). Such a vertex always has both of
//     its in-quad edges on the boundary (any interior edge would
//     imply a second incident quad), so it sits in the cycle as a
//     deep inward bite. Dropping the quad replaces it with a
//     smoother section.
//
// Both rules cascade — a drop can demote a neighbor across the
// previously-interior edge or the shared vertex — so we keep going
// until no more matches. The previous version rebuilt the full
// edge/vertex maps every pass, costing O(F × passes); for big
// meshes with many cascades that was 30 s. This version builds the
// maps once and then drives a work-list: each drop decrements
// edge_mult and vc, then re-enqueues only the neighbors that
// share a vertex with the dropped quad (since both rules depend
// on the dropped quad's edges and vertices). v_to_q is left
// intact and traversal skips already-dropped quads.
void cleanup_hole_boundaries(QuadMesh& q) {
    const int F = (int)q.F.size();
    if (F == 0) return;
    auto edge_key = [](int a, int b) -> uint64_t {
        if (a > b) std::swap(a, b);
        return ((uint64_t)(uint32_t)a << 32) | (uint32_t)b;
    };

    std::unordered_map<uint64_t, int> mult;
    std::unordered_map<int, int> vc;
    std::unordered_map<int, std::vector<int>> v_to_q;
    mult.reserve(F * 4);
    vc.reserve(F * 4);
    v_to_q.reserve(F * 4);
    for (int qi = 0; qi < F; qi++) {
        const auto& f = q.F[qi];
        if (f.size() != 4) continue;
        for (int c = 0; c < 4; c++) {
            mult[edge_key(f[c], f[(c + 1) % 4])]++;
            vc[f[c]]++;
            v_to_q[f[c]].push_back(qi);
        }
    }

    std::vector<bool> dropped(F, false);
    auto eligible = [&](int qi) -> int {
        // 1 = ear/floater, 2 = reflex, 0 = keep.
        if (dropped[qi]) return 0;
        const auto& f = q.F[qi];
        if (f.size() != 4) return 0;
        int n_bdy = 0;
        for (int c = 0; c < 4; c++)
            if (mult[edge_key(f[c], f[(c + 1) % 4])] == 1) n_bdy++;
        if (n_bdy >= 3) return 1;
        for (int v : f) if (vc[v] == 1) return 2;
        return 0;
    };

    std::vector<int> work;
    work.reserve(F);
    for (int qi = 0; qi < F; qi++)
        if (eligible(qi)) work.push_back(qi);

    int total_ear = 0, total_reflex = 0;
    while (!work.empty()) {
        int qi = work.back();
        work.pop_back();
        int e = eligible(qi);  // re-check; state may have changed
        if (e == 0) continue;
        dropped[qi] = true;
        if (e == 1) total_ear++; else total_reflex++;
        const auto& f = q.F[qi];
        for (int c = 0; c < 4; c++) {
            mult[edge_key(f[c], f[(c + 1) % 4])]--;
            vc[f[c]]--;
        }
        for (int v : f)
            for (int qj : v_to_q[v])
                if (qj != qi && !dropped[qj] && eligible(qj))
                    work.push_back(qj);
    }

    std::vector<std::vector<int>> kept;
    kept.reserve(F);
    for (int qi = 0; qi < F; qi++)
        if (!dropped[qi]) kept.push_back(std::move(q.F[qi]));
    q.F = std::move(kept);

    std::fprintf(stderr,
        "[bdy-cleanup] %d ear/floater + %d reflex-corner quad(s) dropped\n",
        total_ear, total_reflex);
}

// Walk the open boundary of `q` and return one ordered vertex list
// per cycle. Mirrors the half-edge walk used by fill_holes_steiner so
// these are exactly the cycles the filler will see. Cycles of length
// < 3 are dropped. A pinched cycle (revisits a vertex) shows up as
// one or more sub-cycles depending on how the walk resolves the
// ambiguity at the pinch vertex — same behavior as the filler.
std::vector<std::vector<int>>
compute_open_boundary_cycles(const QuadMesh& q) {
    struct HEHash {
        size_t operator()(const std::pair<int,int>& k) const noexcept {
            return ((uint64_t)(uint32_t)k.first << 32) ^ (uint32_t)k.second;
        }
    };
    std::unordered_map<std::pair<int,int>, int, HEHash> he_to_quad;
    for (size_t qi = 0; qi < q.F.size(); qi++) {
        if (q.F[qi].size() != 4) continue;
        const auto& f = q.F[qi];
        for (int c = 0; c < 4; c++)
            he_to_quad[{f[c], f[(c + 1) % 4]}] = (int)qi;
    }
    std::unordered_map<int, std::vector<std::pair<int,int>>> out_bdy;
    for (const auto& [he, qi] : he_to_quad)
        if (!he_to_quad.count({he.second, he.first}))
            out_bdy[he.first].push_back(he);
    std::set<std::pair<int,int>> visited;
    std::vector<std::vector<int>> cycles;
    for (const auto& [vid, hes] : out_bdy) {
        for (const auto& start : hes) {
            if (visited.count(start)) continue;
            std::vector<int> verts;
            auto cur = start;
            while (!visited.count(cur)) {
                visited.insert(cur);
                verts.push_back(cur.first);
                auto it = out_bdy.find(cur.second);
                if (it == out_bdy.end()) break;
                std::pair<int,int> nxt = {-1, -1};
                for (const auto& cand : it->second)
                    if (cand == start) { nxt = cand; break; }
                if (nxt.first < 0)
                    for (const auto& cand : it->second)
                        if (!visited.count(cand)) { nxt = cand; break; }
                if (nxt.first < 0) break;
                if (nxt == start) break;
                cur = nxt;
            }
            if (verts.size() >= 3) cycles.push_back(std::move(verts));
        }
    }
    return cycles;
}

// Decompose one walker output into simple sub-cycles by splitting at
// every revisited vertex (pinch). When the boundary walker arrives at
// a pinch vertex (one shared by two distinct hole cycles) it has to
// pick one of the outgoing boundary half-edges and may pick the
// "wrong" one, crossing into the other cycle. The result is a single
// non-simple walk that traverses both cycles concatenated at the
// pinch vertex. Standard stack-based cycle decomposition recovers
// the two simple sub-cycles: walk the sequence with a stack and a
// position map; on a repeat, the stack slice from the first
// occurrence to the top is exactly one closed sub-walk — emit it
// and pop. Sub-cycles of length < 3 are degenerate (back-and-forth
// across one edge, only possible on non-orientable input) and
// dropped.
std::vector<std::vector<int>>
decompose_at_pinches(const std::vector<int>& walk) {
    std::vector<std::vector<int>> result;
    std::vector<int> stack;
    std::unordered_map<int, int> pos;
    for (int v : walk) {
        auto it = pos.find(v);
        if (it != pos.end()) {
            int i = it->second;
            std::vector<int> sub(stack.begin() + i, stack.end());
            if (sub.size() >= 3) result.push_back(std::move(sub));
            for (int k = (int)stack.size() - 1; k > i; k--)
                pos.erase(stack[k]);
            stack.resize(i + 1);
        } else {
            stack.push_back(v);
            pos[v] = (int)stack.size() - 1;
        }
    }
    if (stack.size() >= 3) result.push_back(std::move(stack));
    return result;
}

void report_boundary_cycles(const QuadMesh& q, const char* tag) {
    auto cycles = compute_open_boundary_cycles(q);
    if (cycles.empty()) {
        std::fprintf(stderr, "[bdy-stats:%s] no open boundary cycles\n", tag);
        return;
    }
    int n_simple = 0, n_pinched = 0, sum_len = 0;
    int min_len = INT32_MAX, max_len = 0;
    for (const auto& c : cycles) {
        int L = (int)c.size();
        sum_len += L;
        if (L < min_len) min_len = L;
        if (L > max_len) max_len = L;
        std::set<int> uniq(c.begin(), c.end());
        if ((int)uniq.size() == L) n_simple++; else n_pinched++;
    }
    std::fprintf(stderr,
        "[bdy-stats:%s] %d cycle(s); %d simple, %d pinched; "
        "len min/avg/max = %d/%.1f/%d\n",
        tag, (int)cycles.size(), n_simple, n_pinched,
        min_len, (double)sum_len / cycles.size(), max_len);
}

}  // namespace

void purify_quads(QuadMesh& q, const std::vector<PlacementTri>& plane_tris) {
    // Mark every quad-mesh vertex that lies on/inside any branch
    // placement triangle (3D coplanar + barycentric-inside test).
    int nV = (int)q.V.rows();
    std::vector<bool> v_on_branch(nV, false);
    if (nV > 1) {
        Eigen::Vector3d mn = q.V.colwise().minCoeff().transpose();
        Eigen::Vector3d mx = q.V.colwise().maxCoeff().transpose();
        double diag = (mx - mn).norm();
        double plane_tol = std::max(1e-8, diag * 1e-6);
        const double bary_tol = 1e-6;
        for (const auto& T : plane_tris) {
            if (T.branch_face < 0) continue;
            Eigen::Vector3d e1 = T.xyz[1] - T.xyz[0];
            Eigen::Vector3d e2 = T.xyz[2] - T.xyz[0];
            Eigen::Vector3d nrm = e1.cross(e2);
            double nn = nrm.norm();
            if (nn < 1e-18) continue;
            Eigen::Vector3d n_unit = nrm / nn;
            double E11 = e1.dot(e1);
            double E12 = e1.dot(e2);
            double E22 = e2.dot(e2);
            double det = E11 * E22 - E12 * E12;
            if (std::abs(det) < 1e-24) continue;
            for (int i = 0; i < nV; i++) {
                if (v_on_branch[i]) continue;
                Eigen::Vector3d P = q.V.row(i).transpose();
                Eigen::Vector3d d = P - T.xyz[0];
                if (std::abs(d.dot(n_unit)) > plane_tol) continue;
                double B1 = d.dot(e1), B2 = d.dot(e2);
                double beta  = (E22 * B1 - E12 * B2) / det;
                double gamma = (E11 * B2 - E12 * B1) / det;
                double alpha = 1.0 - beta - gamma;
                if (alpha > -bary_tol && beta > -bary_tol
                    && gamma > -bary_tol)
                    v_on_branch[i] = true;
            }
        }
    }

    // Drop a quad if ANY of its 4 vertices lands in a branch plane_tri:
    // coordinates inside branch triangles aren't trustworthy (the
    // parametrization degenerates near singularities), so even one
    // tainted corner produces a misshapen quad. Holes get a bit wider
    // but the kept quads are clean.
    int n_drop_nonquad = 0, n_drop_branch = 0;
    std::vector<std::vector<int>> kept;
    kept.reserve(q.F.size());
    for (auto& f : q.F) {
        if (f.size() != 4) { n_drop_nonquad++; continue; }
        bool touches = false;
        for (int v : f)
            if (v >= 0 && v < nV && v_on_branch[v]) { touches = true; break; }
        if (touches) { n_drop_branch++; continue; }
        kept.push_back(std::move(f));
    }
    q.F = std::move(kept);
    std::fprintf(stderr,
        "[purify] dropped %d non-quad(s) + %d branch-incident quad(s); "
        "kept %zu quad(s)\n",
        n_drop_nonquad, n_drop_branch, q.F.size());
    report_boundary_cycles(q, "pre-cleanup");
    cleanup_hole_boundaries(q);
    report_boundary_cycles(q, "post-cleanup");
}

namespace {
// Eberly closest-point-on-triangle.
inline Eigen::Vector3d closest_on_tri(const Eigen::Vector3d& P,
                                       const Eigen::Vector3d& A,
                                       const Eigen::Vector3d& B,
                                       const Eigen::Vector3d& C) {
    Eigen::Vector3d ab = B - A, ac = C - A, ap = P - A;
    double d1 = ab.dot(ap), d2 = ac.dot(ap);
    if (d1 <= 0 && d2 <= 0) return A;
    Eigen::Vector3d bp = P - B;
    double d3 = ab.dot(bp), d4 = ac.dot(bp);
    if (d3 >= 0 && d4 <= d3) return B;
    double vc = d1 * d4 - d3 * d2;
    if (vc <= 0 && d1 >= 0 && d3 <= 0)
        return Eigen::Vector3d(A + (d1 / (d1 - d3)) * ab);
    Eigen::Vector3d cp = P - C;
    double d5 = ab.dot(cp), d6 = ac.dot(cp);
    if (d6 >= 0 && d5 <= d6) return C;
    double vb = d5 * d2 - d1 * d6;
    if (vb <= 0 && d2 >= 0 && d6 <= 0)
        return Eigen::Vector3d(A + (d2 / (d2 - d6)) * ac);
    double va = d3 * d6 - d5 * d4;
    if (va <= 0 && (d4 - d3) >= 0 && (d5 - d6) >= 0) {
        double w_ = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return Eigen::Vector3d(B + w_ * (C - B));
    }
    double denom = 1.0 / (va + vb + vc);
    double v = vb * denom;
    double w = vc * denom;
    return Eigen::Vector3d(A + ab * v + ac * w);
}
// Quadrangulate a closed polygon (vertex-index list) without adding
// any Steiner vertex — replaces the centroid-fan in the inner-ring
// step of fill_holes_steiner. Even N is split by the shortest valid
// even-parity diagonal (dj = j − i in {3, 5, …, N−3} so both
// sub-polygons have even size ≥ 4); odd N has its parity-locked
// triangle shaved at the most acute corner first, then recurses on
// the now-even remainder. Produces (N−2)/2 quads for even N or
// (N−3)/2 quads + 1 triangle for odd N.
//
// Caveat: shortest-diagonal greedy doesn't check that the diagonal
// stays inside non-convex polygons. For the inner ring of a smoothed
// hole this is rare in practice; if it bites us we'll add an
// in-polygon test.
template <typename PosFn>
void quadrangulate_polygon(PosFn pos,
                            const std::vector<int>& poly,
                            std::vector<std::vector<int>>& out_F,
                            int& n_quads, int& n_tris) {
    int N = (int)poly.size();
    if (N < 3) return;
    if (N == 3) {
        out_F.push_back({poly[0], poly[1], poly[2]});
        n_tris++;
        return;
    }
    if (N == 4) {
        out_F.push_back(poly);
        n_quads++;
        return;
    }
    if (N % 2 == 1) {
        int best = 0;
        double best_cos = -2;
        for (int i = 0; i < N; i++) {
            int p = (i + N - 1) % N;
            int n = (i + 1) % N;
            Eigen::Vector3d a = pos(poly[p]) - pos(poly[i]);
            Eigen::Vector3d b = pos(poly[n]) - pos(poly[i]);
            double na = a.norm(), nb = b.norm();
            if (na < 1e-18 || nb < 1e-18) continue;
            double c = a.dot(b) / (na * nb);
            if (c > best_cos) { best_cos = c; best = i; }
        }
        int p = (best + N - 1) % N;
        int n = (best + 1) % N;
        out_F.push_back({poly[p], poly[best], poly[n]});
        n_tris++;
        std::vector<int> rem(poly);
        rem.erase(rem.begin() + best);
        quadrangulate_polygon(pos, rem, out_F, n_quads, n_tris);
        return;
    }
    int best_i = 0, best_j = 3;
    double best_L = std::numeric_limits<double>::infinity();
    for (int i = 0; i < N; i++) {
        for (int dj = 3; dj <= N - 3; dj += 2) {
            int j = i + dj;
            if (j >= N) continue;
            double L = (pos(poly[j]) - pos(poly[i])).norm();
            if (L < best_L) { best_L = L; best_i = i; best_j = j; }
        }
    }
    std::vector<int> sub1(poly.begin() + best_i, poly.begin() + best_j + 1);
    std::vector<int> sub2;
    sub2.reserve(N - (best_j - best_i) + 1);
    for (int k = best_j; k < N; k++) sub2.push_back(poly[k]);
    for (int k = 0; k <= best_i; k++) sub2.push_back(poly[k]);
    quadrangulate_polygon(pos, sub1, out_F, n_quads, n_tris);
    quadrangulate_polygon(pos, sub2, out_F, n_quads, n_tris);
}

// Triangle BVH for closest-point-on-mesh queries. Top-down build
// with median split along the longest axis of each node's bbox;
// query descends both children (closer first) and prunes by
// bbox-to-point distance vs. the current best. Replaces a brute-
// force O(F) scan with O(log F) per query, which on
// revolution_watertight @ ν=20 takes fill_holes_steiner from ~5 s
// to a fraction of a second.
struct AABB {
    Eigen::Vector3d mn = Eigen::Vector3d::Constant(
        std::numeric_limits<double>::infinity());
    Eigen::Vector3d mx = Eigen::Vector3d::Constant(
        -std::numeric_limits<double>::infinity());
    void expand(const Eigen::Vector3d& p) {
        for (int i = 0; i < 3; i++) {
            if (p[i] < mn[i]) mn[i] = p[i];
            if (p[i] > mx[i]) mx[i] = p[i];
        }
    }
    double squared_distance(const Eigen::Vector3d& p) const {
        double d2 = 0;
        for (int i = 0; i < 3; i++) {
            double v = (p[i] < mn[i]) ? mn[i] - p[i]
                     : (p[i] > mx[i]) ? p[i] - mx[i] : 0.0;
            d2 += v * v;
        }
        return d2;
    }
};
struct BVHNode {
    AABB bbox;
    int first = 0, count = 0;   // leaf range into tri_idx
    int left = -1, right = -1;  // -1 for leaf
};
class MeshBVH {
public:
    explicit MeshBVH(const Mesh& mesh) : mesh_(&mesh) {
        const int F = mesh.nF;
        tri_idx_.resize(F);
        for (int i = 0; i < F; i++) tri_idx_[i] = i;
        nodes_.reserve(2 * F);
        nodes_.emplace_back();
        if (F > 0) build(0, 0, F);
    }
    Eigen::Vector3d closest_point(const Eigen::Vector3d& P) const {
        Eigen::Vector3d best = P;
        double best_d2 = std::numeric_limits<double>::infinity();
        if (!nodes_.empty()) query(0, P, best, best_d2);
        return best;
    }

private:
    static constexpr int LEAF_THRESHOLD = 8;
    const Mesh* mesh_;
    std::vector<int> tri_idx_;
    std::vector<BVHNode> nodes_;

    AABB tri_bbox(int t) const {
        AABB b;
        for (int v = 0; v < 3; v++)
            b.expand(mesh_->V.row(mesh_->F(t, v)).transpose());
        return b;
    }
    Eigen::Vector3d tri_center(int t) const {
        Eigen::Vector3d c = Eigen::Vector3d::Zero();
        for (int v = 0; v < 3; v++)
            c += mesh_->V.row(mesh_->F(t, v)).transpose();
        return c / 3.0;
    }
    void build(int node, int first, int count) {
        BVHNode& n = nodes_[node];
        n.first = first;
        n.count = count;
        n.bbox = AABB();
        for (int i = 0; i < count; i++)
            for (int v = 0; v < 3; v++)
                n.bbox.expand(
                    mesh_->V.row(mesh_->F(tri_idx_[first + i], v)).transpose());
        if (count <= LEAF_THRESHOLD) return;
        Eigen::Vector3d ext = n.bbox.mx - n.bbox.mn;
        int axis = (ext[0] >= ext[1] && ext[0] >= ext[2]) ? 0
                 : (ext[1] >= ext[2]) ? 1 : 2;
        auto begin = tri_idx_.begin() + first;
        auto end = tri_idx_.begin() + first + count;
        std::nth_element(begin, begin + count / 2, end,
            [&](int a, int b) { return tri_center(a)[axis]
                                    < tri_center(b)[axis]; });
        int mid = count / 2;
        int li = (int)nodes_.size(); nodes_.emplace_back();
        int ri = (int)nodes_.size(); nodes_.emplace_back();
        nodes_[node].left = li;
        nodes_[node].right = ri;
        build(li, first, mid);
        build(ri, first + mid, count - mid);
    }
    void query(int node, const Eigen::Vector3d& P,
               Eigen::Vector3d& best, double& best_d2) const {
        const BVHNode& n = nodes_[node];
        if (n.bbox.squared_distance(P) >= best_d2) return;
        if (n.left < 0) {
            for (int i = 0; i < n.count; i++) {
                int t = tri_idx_[n.first + i];
                Eigen::Vector3d A = mesh_->V.row(mesh_->F(t, 0)).transpose();
                Eigen::Vector3d B = mesh_->V.row(mesh_->F(t, 1)).transpose();
                Eigen::Vector3d C = mesh_->V.row(mesh_->F(t, 2)).transpose();
                Eigen::Vector3d Q = closest_on_tri(P, A, B, C);
                double d2 = (Q - P).squaredNorm();
                if (d2 < best_d2) { best_d2 = d2; best = Q; }
            }
            return;
        }
        double ld = nodes_[n.left].bbox.squared_distance(P);
        double rd = nodes_[n.right].bbox.squared_distance(P);
        if (ld < rd) {
            query(n.left, P, best, best_d2);
            query(n.right, P, best, best_d2);
        } else {
            query(n.right, P, best, best_d2);
            query(n.left, P, best, best_d2);
        }
    }
};
}  // namespace

void fill_holes_steiner(QuadMesh& q, double max_edge_factor,
                         const Mesh* mesh) {
    if (q.F.empty()) return;
    std::unique_ptr<MeshBVH> bvh;
    if (mesh) bvh = std::make_unique<MeshBVH>(*mesh);
    // Batch Steiner vertices into a std::vector and append to q.V in
    // one resize at the end. Per-vertex conservativeResize is O(N) per
    // call (column-major shuffle) so doing it K times is O(N·K) — on
    // rev@20 with N=600k and K=12k that's ~22 GB of memory shuffle.
    const int initial_v = (int)q.V.rows();
    std::vector<Eigen::Vector3d> steiner_pts;
    auto add_steiner = [&](const Eigen::Vector3d& p) -> int {
        Eigen::Vector3d xp = bvh ? bvh->closest_point(p) : p;
        int idx = initial_v + (int)steiner_pts.size();
        steiner_pts.push_back(xp);
        return idx;
    };

    // Average edge length over current (pre-fill) quads.
    double sum_len = 0.0;
    int n_edges = 0;
    for (const auto& f : q.F) {
        if (f.size() != 4) continue;
        for (int c = 0; c < 4; c++) {
            int a = f[c], b = f[(c + 1) % 4];
            sum_len += (q.V.row(b) - q.V.row(a)).norm();
            n_edges++;
        }
    }
    if (n_edges == 0) return;
    double avg = sum_len / (double)n_edges;
    double max_edge = max_edge_factor * avg;

    // Walker output may include non-simple cycles when two real hole
    // cycles meet at a pinch vertex; decompose each into simple
    // sub-cycles so the filler tiles each independently.
    auto raw_cycles = compute_open_boundary_cycles(q);
    std::vector<std::vector<int>> cycle_verts;
    cycle_verts.reserve(raw_cycles.size());
    for (auto& walk : raw_cycles) {
        auto subs = decompose_at_pinches(walk);
        for (auto& s : subs) cycle_verts.push_back(std::move(s));
    }
    if (cycle_verts.size() > raw_cycles.size())
        std::fprintf(stderr,
            "[steiner] split %zu walker cycle(s) into %zu simple cycle(s)\n",
            raw_cycles.size(), cycle_verts.size());

    int n_holes = 0, n_steiner = 0, n_new_quads = 0, n_new_tris = 0;
    for (const auto& cycle : cycle_verts) {
        int N = (int)cycle.size();
        if (N < 3) continue;

        // 3D centroid of cycle.
        Eigen::Vector3d centroid = Eigen::Vector3d::Zero();
        for (int v : cycle) centroid += q.V.row(v).transpose();
        centroid /= (double)N;

        // Number of concentric rings = ceil(max_radial / max_edge).
        double max_radial = 0.0;
        for (int v : cycle) {
            double d = (q.V.row(v).transpose() - centroid).norm();
            if (d > max_radial) max_radial = d;
        }
        int n_rings = std::max(1, (int)std::ceil(max_radial / max_edge));

        // n_rings == 2 special case: a single centroid-fan beats one
        // full ring + inner split. Same boundary geometry, but only
        // 1 Steiner vertex instead of N+1 and no diagonal-edge quads
        // running across the polygon. The high valence at the
        // centroid is acceptable for medium holes; for larger holes
        // (n_rings ≥ 3) the rings are still cheaper per-unit-area
        // than a single high-valence fan would be. Vertex order
        // {c, cycle[i+2], cycle[i+1], cycle[i]} reverses the
        // boundary half-edge for manifold consistency, same reason
        // as the ring-tiling flip.
        if (n_rings == 2) {
            int c_idx = add_steiner(centroid);
            n_steiner++;
            if (N % 2 == 0) {
                for (int i = 0; i < N; i += 2) {
                    q.F.push_back({c_idx, cycle[(i + 2) % N],
                                          cycle[i + 1], cycle[i]});
                    n_new_quads++;
                }
            } else {
                for (int i = 0; i + 2 < N; i += 2) {
                    q.F.push_back({c_idx, cycle[i + 2],
                                          cycle[i + 1], cycle[i]});
                    n_new_quads++;
                }
                q.F.push_back({c_idx, cycle[0], cycle[N - 1]});
                n_new_tris++;
            }
            n_holes++;
            continue;
        }

        // Build rings: rings[0] = boundary cycle (fixed),
        // rings[1..n_rings-1] = Steiner points interpolated toward centroid.
        std::vector<std::vector<int>> rings(n_rings);
        rings[0] = cycle;
        for (int r = 1; r < n_rings; r++) {
            double frac = (double)(n_rings - r) / (double)n_rings;
            rings[r].resize(N);
            for (int i = 0; i < N; i++) {
                Eigen::Vector3d p = frac * q.V.row(cycle[i]).transpose()
                                  + (1.0 - frac) * centroid;
                rings[r][i] = add_steiner(p);
                n_steiner++;
            }
        }

        // Tile each pair of consecutive rings with N quads. Vertex
        // order {a, d, c, b} (not {a, b, c, d}) reverses the boundary
        // half-edge so the fill quad is manifold-consistent with the
        // kept quad on the other side: the kept quad already has
        // (a → b) as a directed edge, so the fill needs (b → a).
        for (int r = 0; r + 1 < n_rings; r++) {
            for (int i = 0; i < N; i++) {
                int a = rings[r][i];
                int b = rings[r][(i + 1) % N];
                int c = rings[r + 1][(i + 1) % N];
                int d = rings[r + 1][i];
                q.F.push_back({a, d, c, b});
                n_new_quads++;
            }
        }

        // Quadrangulate the innermost ring polygon by recursive
        // shortest-diagonal split — no centroid Steiner vertex, no
        // high-valence interior point. Odd N still costs one triangle
        // (parity is topologically locked) but it lives at the most
        // acute corner of the polygon, not the center. Reverse the
        // polygon for the same manifold-consistency reason as above.
        std::vector<int> inner_rev(rings.back().rbegin(),
                                    rings.back().rend());
        auto vert_pos = [&](int i) -> Eigen::Vector3d {
            if (i < initial_v) return q.V.row(i).transpose();
            return steiner_pts[i - initial_v];
        };
        quadrangulate_polygon(vert_pos, inner_rev, q.F,
                              n_new_quads, n_new_tris);
        n_holes++;
    }

    if (!steiner_pts.empty()) {
        q.V.conservativeResize(initial_v + (int)steiner_pts.size(), 3);
        for (size_t i = 0; i < steiner_pts.size(); i++)
            q.V.row(initial_v + (int)i) = steiner_pts[i].transpose();
    }

    // Tangential smoothing of patches and their 1-neighborhood.
    // Barycentric Laplacian: each iteration moves a vertex to the
    // mean of the *barycenters* of its incident faces (= mean of
    // face centroids), then projects back to the surface via the
    // BVH. For quads this gives rounder cells than the vertex-1-ring
    // mean: the face centroids sit between v and its diagonal-
    // partner across each quad, which pulls v into a more balanced
    // position w.r.t. both neighbors and diagonals. Cotan weights
    // are the textbook geometric choice but go negative on obtuse
    // triangles and are unstable on the slim ring quads we just
    // emitted; barycentric is robust and cheap.
    //
    // The smoothing set is every Steiner vertex plus every kept-mesh
    // vertex incident to one — the cycle boundary of each patch
    // relaxes too so the patch transitions smoothly into the kept
    // mesh instead of being hard-clamped.
    const int total_v = (int)q.V.rows();
    if (bvh && total_v > initial_v) {
        std::vector<std::vector<int>> vf(total_v);
        for (int fi = 0; fi < (int)q.F.size(); fi++)
            for (int v : q.F[fi]) vf[v].push_back(fi);
        std::vector<bool> in_smooth(total_v, false);
        for (int v = initial_v; v < total_v; v++) {
            in_smooth[v] = true;
            for (int fi : vf[v])
                for (int w : q.F[fi]) in_smooth[w] = true;
        }
        const int K = 10;
        for (int iter = 0; iter < K; iter++) {
            Eigen::MatrixXd V_new = q.V;
            for (int v = 0; v < total_v; v++) {
                if (!in_smooth[v] || vf[v].empty()) continue;
                Eigen::Vector3d c = Eigen::Vector3d::Zero();
                for (int fi : vf[v]) {
                    const auto& f = q.F[fi];
                    Eigen::Vector3d b = Eigen::Vector3d::Zero();
                    for (int w : f) b += q.V.row(w).transpose();
                    b /= (double)f.size();
                    c += b;
                }
                c /= (double)vf[v].size();
                V_new.row(v) = bvh->closest_point(c).transpose();
            }
            q.V = std::move(V_new);
        }
    }

    std::fprintf(stderr,
        "[steiner] %d hole(s); %d Steiner vert(s); added %d quad(s) "
        "+ %d tri(s); avg_edge=%.4f max_edge=%.4f\n",
        n_holes, n_steiner, n_new_quads, n_new_tris, avg, max_edge);
}

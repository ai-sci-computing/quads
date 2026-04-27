/**
 * @file main.cpp
 * @brief Main application: compute and visualize cross fields on triangle meshes.
 */
#include "mesh.h"
#include "cross_field.h"
#include "operators.h"
#include "stripe_pattern.h"
#include "streamlines.h"
#include "trivial_connection.h"
#include "layout.h"
#include "quad_extract.h"
#include "polyscope/polyscope.h"
#include "polyscope/surface_mesh.h"
#include "polyscope/curve_network.h"
#include "polyscope/point_cloud.h"
#include "polyscope/pick.h"
#include "polyscope/view.h"
#include "imgui.h"
#include <iostream>
#include <queue>

static Eigen::MatrixXd compute_vertex_normals(const Mesh& mesh) {
    Eigen::MatrixXd N = Eigen::MatrixXd::Zero(mesh.nV, 3);
    for (int f = 0; f < mesh.nF; f++) {
        Vec3 p0 = mesh.V.row(mesh.F(f, 0)).transpose();
        Vec3 p1 = mesh.V.row(mesh.F(f, 1)).transpose();
        Vec3 p2 = mesh.V.row(mesh.F(f, 2)).transpose();
        Vec3 fn = (p1 - p0).cross(p2 - p0);
        for (int c = 0; c < 3; c++)
            N.row(mesh.F(f, c)) += fn.transpose();
    }
    for (int v = 0; v < mesh.nV; v++)
        N.row(v).normalize();
    return N;
}

static Vec3 intrinsic_to_3d(const Mesh& mesh, const Eigen::MatrixXd& theta,
                             const Eigen::MatrixXd& normals,
                             int v, double angle) {
    int f = -1, corner = -1;
    for (int fi = 0; fi < mesh.nF; fi++) {
        for (int c = 0; c < 3; c++) {
            if (mesh.F(fi, c) == v) {
                f = fi; corner = c;
                goto found;
            }
        }
    }
    found:
    if (f < 0) return Vec3::Zero();

    Vec3 N = normals.row(v).transpose();
    Vec3 pv = mesh.V.row(v).transpose();
    Vec3 p_next = mesh.V.row(mesh.F(f, (corner + 1) % 3)).transpose();

    Vec3 ref_dir = (p_next - pv);
    ref_dir = (ref_dir - ref_dir.dot(N) * N).normalized();
    Vec3 perp = N.cross(ref_dir);

    double rel = angle - theta(f, corner);
    return std::cos(rel) * ref_dir + std::sin(rel) * perp;
}

static void register_nfield(const std::string& name, const Mesh& mesh,
                             const Eigen::MatrixXd& theta,
                             const Eigen::MatrixXd& normals,
                             const VecXd& angles,
                             int n, double len,
                             std::array<float,3> color,
                             const VecXd& modulus = VecXd()) {
    double max_mod = 1.0;
    bool has_mod = modulus.size() == mesh.nV;
    if (has_mod) {
        max_mod = modulus.maxCoeff();
        if (max_mod < 1e-15) max_mod = 1.0;
    }

    int nodes_per_v = 1 + n;
    Eigen::MatrixXd nodes(mesh.nV * nodes_per_v, 3);
    std::vector<std::array<int, 2>> edges;
    edges.reserve(mesh.nV * n);

    for (int v = 0; v < mesh.nV; v++) {
        Vec3 pv = mesh.V.row(v).transpose();
        int base = v * nodes_per_v;
        nodes.row(base) = pv.transpose();

        double vlen = has_mod ? len * modulus[v] / max_mod : len;

        for (int d = 0; d < n; d++) {
            double angle = angles[v] + d * M_PI / (double)n * 2.0;
            Vec3 dir = intrinsic_to_3d(mesh, theta, normals, v, angle);
            nodes.row(base + 1 + d) = (pv + dir * vlen).transpose();
            edges.push_back({base, base + 1 + d});
        }
    }

    auto* cn = polyscope::registerCurveNetwork(name, nodes, edges);
    cn->setRadius(0.0012);
    cn->setColor({color[0], color[1], color[2]});
    cn->setEnabled(false);
}

int main(int argc, char* argv[]) {
    std::string mesh_path = "models/roundedcube2.obj";
    if (argc > 1) mesh_path = argv[1];
    double frequency_cli = -1.0;
    if (argc > 2) frequency_cli = std::stod(argv[2]);

    Mesh mesh;
    if (!mesh.load_obj(mesh_path)) return 1;
    mesh.build();

    const int n = 4;
    auto theta = compute_vertex_angles(mesh);
    auto transport = compute_transport_angles(mesh, theta);

    // --- Absorb GO into a TrivialConnection; GO is then used only for ---
    // --- the phase seed (tc.alpha_ref) during reconstruction.          ---
    auto cf = compute_cross_field(mesh);
    TrivialConnection tc = absorb_field(mesh, cf.u, transport, n);

    int n_sing = 0;
    long long sum_k = 0;
    for (int f = 0; f < mesh.nF; f++) {
        if (tc.face_index[f] != 0) n_sing++;
        sum_k += tc.face_index[f];
    }
    const TrivialConnection tc_initial = tc;  // for Reset button

    std::cout << "Singularities: " << n_sing
              << "  (Σk = " << sum_k << ", expect n·χ = "
              << n * (mesh.nV - mesh.nE + mesh.nF) << ")\n";

    double avg_edge = 0.0;
    for (int ei = 0; ei < mesh.nE; ei++)
        avg_edge += (mesh.V.row(mesh.edges[ei].v0) - mesh.V.row(mesh.edges[ei].v1)).norm();
    avg_edge /= mesh.nE;
    double len = avg_edge * 0.5;

    auto normals = compute_vertex_normals(mesh);

    // --- Streamline preview setup (fast α-only retracing during drag) ---
    auto face_frames = build_face_frames(mesh);
    FacePoissonSolver poisson_solver(mesh);
    const double streamline_step = avg_edge * 0.6;
    const int streamline_max_steps = 15;
    const double streamline_radius = avg_edge * 0.012;
    const int streamline_target_count = 400;
    // Seeds are picked at drag start (random, camera-facing); reused
    // across hover updates so the streamline set is stable during one drag.
    std::vector<int> seed_faces;
    unsigned drag_counter = 0;  // re-seed on each fresh drag

    polyscope::init();
    auto* ps_mesh = polyscope::registerSurfaceMesh("mesh", mesh.V, mesh.F);
    ps_mesh->setEnabled(false);   // charted mesh carries the grid viz

    // --- Stripe pattern with interactive ν slider ---
    float nu_slider = (frequency_cli > 0) ? (float)frequency_cli : 10.0f;
    float nu_current = -1.0f;
    bool hodge_project = true;
    bool hodge_project_current = !hodge_project;
    bool kill_defects = true;
    bool kill_defects_current = !kill_defects;
    bool branch_attractor = false;
    bool branch_attractor_current = !branch_attractor;

    // Caches: TC's alpha is invariant to freq, so recompute only when sing
    // changes. The eigenvector warm-start carries the stripe solution from
    // one freq tick to the next, cutting inverse-iteration count.
    VecXd current_alpha;
    bool alpha_dirty = true;
    VecXd warm_x;

    // Captured pointer to the current grid parameterization quantity,
    // so the drag tool can hide it while showing streamline previews.
    polyscope::SurfaceCornerParameterizationQuantity* grid_q = nullptr;

    // Map each point in the "sing+" / "sing-" clouds back to its mesh
    // face, so the drag tool can start a drag when the user clicks
    // directly on a sphere.
    std::vector<int> sing_pos_faces, sing_neg_faces;
    const double sing_radius = avg_edge * 0.35;

    auto render_singularities = [&](const Eigen::VectorXi& idx) {
        sing_pos_faces.clear();
        sing_neg_faces.clear();
        std::vector<Vec3> pp, pn;
        for (int f = 0; f < mesh.nF; f++) {
            if (idx[f] == 0) continue;
            Vec3 p0 = mesh.V.row(mesh.F(f, 0)).transpose();
            Vec3 p1 = mesh.V.row(mesh.F(f, 1)).transpose();
            Vec3 p2 = mesh.V.row(mesh.F(f, 2)).transpose();
            Vec3 c = (p0 + p1 + p2) / 3.0;
            if (idx[f] > 0) { sing_pos_faces.push_back(f); pp.push_back(c); }
            else             { sing_neg_faces.push_back(f); pn.push_back(c); }
        }
        auto upload = [](const std::string& name,
                         const std::vector<Vec3>& pts,
                         double r, glm::vec3 color) {
            // Preserve user's visibility choice across re-uploads. First
            // registration: hidden by default. Later: keep whatever the
            // user has set in the Polyscope panel.
            bool show = false;
            if (polyscope::hasPointCloud(name))
                show = polyscope::getPointCloud(name)->isEnabled();
            polyscope::removePointCloud(name, false);
            if (pts.empty()) return;
            Eigen::MatrixXd P((int)pts.size(), 3);
            for (size_t i = 0; i < pts.size(); i++)
                P.row((int)i) = pts[i].transpose();
            auto* pc = polyscope::registerPointCloud(name, P);
            pc->setPointRadius(r, /*isRelative=*/false);
            pc->setPointColor(color);
            pc->setEnabled(show);
        };
        upload("sing+", pp, sing_radius, {0.95f, 0.25f, 0.25f});
        upload("sing-", pn, sing_radius, {0.25f, 0.45f, 0.95f});
    };

    auto update_field = [&]() {
        current_alpha = reconstruct_alpha(mesh, transport, tc, n);

        register_nfield("cross field", mesh, theta, normals, current_alpha,
                         n, len, {0.1f, 0.1f, 0.8f});
        render_singularities(tc.face_index);

        warm_x = VecXd();  // field changed → discard warm start
        alpha_dirty = false;
    };

    auto update_pattern = [&]() {
        if (alpha_dirty) update_field();
        nu_current = nu_slider;
        hodge_project_current = hodge_project;
        double freq = (double)nu_current;

        int n_iter = (warm_x.size() == 4 * mesh.nV) ? 8 : 30;
        auto sp = compute_stripe_pattern(mesh, current_alpha, freq,
                                          hodge_project_current,
                                          warm_x.size() ? &warm_x : nullptr,
                                          n_iter);

        warm_x.resize(4 * mesh.nV);
        for (int v = 0; v < mesh.nV; v++) {
            warm_x[4*v + 0] = sp.psi[v].real();
            warm_x[4*v + 1] = sp.psi[v].imag();
            warm_x[4*v + 2] = sp.phi[v].real();
            warm_x[4*v + 3] = sp.phi[v].imag();
        }

        kill_defects_current = kill_defects;
        OmegaOnCover omega_used = sp.omega;
        VecXcd psi_used = sp.psi;
        VecXcd phi_used = sp.phi;
        if (kill_defects_current) {
            // Compute η (harmonic-relaxed, τ²-antisymmetric integer-
            // period 1-cochain), apply it as a phase twist to (ψ, φ)
            // via γ = ∫η BFS-integrated:
            //   ψ ← ψ·e^{iγ(·,0)},   φ ← φ·e^{iγ(·,1)}.
            auto eta_patch = compute_stripe_defect_patch(
                mesh, sp.k_shift, sp.omega, sp.psi, sp.phi);
            auto gamma = integrate_defect_gamma(mesh, sp.k_shift, eta_patch);
            for (int v = 0; v < mesh.nV; v++) {
                psi_used[v] *= std::exp(Complex(0, gamma(v, 0)));
                phi_used[v] *= std::exp(Complex(0, gamma(v, 1)));
            }
        }
        auto ftc = compute_per_face_texture_coords(
            mesh, sp.k_shift, omega_used, psi_used, phi_used);

        std::vector<glm::vec2> uv(3 * mesh.nF);
        const double inv_pi = 1.0 / M_PI;
        for (int f = 0; f < mesh.nF; f++)
            for (int c = 0; c < 3; c++) {
                double ap = ftc.alpha_psi(f, c);
                double af = ftc.alpha_phi(f, c);
                uv[3*f+c] = glm::vec2(
                    std::isfinite(ap) ? ap * inv_pi : 0.0f,
                    std::isfinite(af) ? af * inv_pi : 0.0f);
            }
        grid_q = ps_mesh->addParameterizationQuantity("grid", uv);
        grid_q->setStyle(polyscope::ParamVizStyle::GRID);
        grid_q->setCheckerSize(1.0);
        // Low-saturation blue: dark lines, mid-tone muted background.
        // setGridColors takes (line_color, background_color).
        grid_q->setGridColors({glm::vec3(0.09f, 0.14f, 0.23f),
                               glm::vec3(0.50f, 0.58f, 0.68f)});
        grid_q->setEnabled(true);

        // --- Texture layout & quad extraction ---
        // build_placement_triangles hands back one flat (u, v) triangle per
        // non-branch face and three per branch face (fan-subdivided at the
        // 12-gon centroid walked on the 4-fold cover). Integer (u, v)
        // corners between adjacent placements match exactly — that's the
        // quad mesh.
        {
            auto plane_tris = build_placement_triangles(
                mesh, sp, ftc, psi_used, phi_used, omega_used);

            // Bounding box in (u, v) (units of stripe period) to center
            // the flat map under the surface.
            double umin = +1e18, umax = -1e18, vmin = +1e18, vmax = -1e18;
            for (const auto& T : plane_tris)
                for (int c = 0; c < 3; c++) {
                    umin = std::min(umin, T.uv[c].x());
                    umax = std::max(umax, T.uv[c].x());
                    vmin = std::min(vmin, T.uv[c].y());
                    vmax = std::max(vmax, T.uv[c].y());
                }

            Vec3 mmin = mesh.V.colwise().minCoeff().transpose();
            Vec3 mmax = mesh.V.colwise().maxCoeff().transpose();
            double mesh_size = (mmax - mmin).norm();
            double y_below = std::min(0.0, mmin.y() - 0.15 * mesh_size);
            double uv_extent = std::max(umax - umin, vmax - vmin);
            if (uv_extent < 1e-12 || !std::isfinite(uv_extent)) uv_extent = 1.0;
            double layout_scale = mesh_size / uv_extent;
            double u_shift = 0.5 * (mmin.x() + mmax.x())
                             - 0.5 * (umin + umax) * layout_scale;
            double v_shift = 0.5 * (mmin.z() + mmax.z())
                             - 0.5 * (vmin + vmax) * layout_scale;

            int nT = (int)plane_tris.size();
            Eigen::MatrixXd Vlayout(3 * nT, 3);
            Eigen::MatrixXi Flayout(nT, 3);
            std::vector<glm::vec2> uv_layout(3 * nT);
            for (int i = 0; i < nT; i++) {
                for (int c = 0; c < 3; c++) {
                    double u = plane_tris[i].uv[c].x();
                    double v = plane_tris[i].uv[c].y();
                    Vlayout(3 * i + c, 0) = u * layout_scale + u_shift;
                    Vlayout(3 * i + c, 1) = y_below;
                    Vlayout(3 * i + c, 2) = v * layout_scale + v_shift;
                    Flayout(i, c) = 3 * i + c;
                    uv_layout[3 * i + c] = glm::vec2(u, v);
                }
            }

            polyscope::removeSurfaceMesh("layout", false);
            auto* lm = polyscope::registerSurfaceMesh("layout", Vlayout, Flayout);
            auto* lpq = lm->addParameterizationQuantity("grid", uv_layout);
            lpq->setStyle(polyscope::ParamVizStyle::GRID);
            // uv_layout is in α/π, so one checker cell = half stripe
            // period — matches the "grid" quantity on the 3D mesh above.
            lpq->setCheckerSize(1.0);
            lpq->setGridColors({glm::vec3(0.09f, 0.14f, 0.23f),
                                glm::vec3(0.50f, 0.58f, 0.68f)});
            lpq->setEnabled(true);
            lm->setEnabled(false);  // hide layout by default; toggle in Polyscope

            // --- Pull the integer grid back to the surface ---
            branch_attractor_current = branch_attractor;
            auto quads = extract_quads(plane_tris, branch_attractor_current);
            // Unified cleanup: drop non-quads and any quad vertex-incident
            // to a branch placement triangle. Leaves holes — that's the
            // shared starting geometry for both extractors. Then fill
            // with the existing `fill_polygon_mesh_holes` (diagonal-pair
            // for small holes, centroid-fan for long ones).
            purify_quads(quads, plane_tris);
            fill_holes_steiner(quads, /*max_edge_factor=*/1.4, &mesh);
            // Preserve the user's visibility choice across recomputes.
            // First compute: quad mesh on, quad grid off. Later: read
            // back what's currently shown and re-apply.
            bool show_qm = true, show_qn = false;
            if (polyscope::hasSurfaceMesh("quad mesh"))
                show_qm = polyscope::getSurfaceMesh("quad mesh")->isEnabled();
            if (polyscope::hasCurveNetwork("quad grid"))
                show_qn = polyscope::getCurveNetwork("quad grid")->isEnabled();
            polyscope::removeSurfaceMesh("quad mesh", false);
            polyscope::removeCurveNetwork("quad grid", false);
            if (!quads.E.empty()) {
                Eigen::MatrixXi E_mat((int)quads.E.size(), 2);
                for (int i = 0; i < (int)quads.E.size(); i++) {
                    E_mat(i, 0) = quads.E[i][0];
                    E_mat(i, 1) = quads.E[i][1];
                }
                auto* qn = polyscope::registerCurveNetwork(
                    "quad grid", quads.V, E_mat);
                qn->setColor({0.10f, 0.60f, 0.95f});
                qn->setRadius(0.0025);
                qn->setEnabled(show_qn);
            }
            if (!quads.F.empty()) {
                std::vector<std::vector<size_t>> Ff;
                Ff.reserve(quads.F.size());
                for (auto& f : quads.F) {
                    std::vector<size_t> row;
                    row.reserve(f.size());
                    for (int idx : f) row.push_back((size_t)idx);
                    Ff.push_back(std::move(row));
                }
                auto* qm = polyscope::registerSurfaceMesh(
                    "quad mesh", quads.V, Ff);
                qm->setEdgeWidth(1.0);
                qm->setEnabled(show_qm);

                // Highlight irregular faces (non-quads) in amber.
                std::vector<glm::vec3> fc(quads.F.size());
                for (size_t i = 0; i < quads.F.size(); i++)
                    fc[i] = (quads.F[i].size() == 4)
                          ? glm::vec3(0.60f, 0.80f, 0.50f)   // quad (green, ex-QEx)
                          : glm::vec3(0.98f, 0.78f, 0.20f);  // irregular
                auto* cq = qm->addFaceColorQuantity("face type", fc);
                cq->setEnabled(true);

                // And the raw side count for when you want to see n.
                std::vector<double> sides(quads.F.size());
                for (size_t i = 0; i < quads.F.size(); i++)
                    sides[i] = (double)quads.F[i].size();
                qm->addFaceScalarQuantity("side count", sides);
            }

        }

        VecXd idx_psi(mesh.nF), idx_phi(mesh.nF);
        for (int f = 0; f < mesh.nF; f++) {
            idx_psi[f] = ftc.index_psi(f);
            idx_phi[f] = ftc.index_phi(f);
        }
        ps_mesh->addFaceScalarQuantity("index(f) psi", idx_psi);
        ps_mesh->addFaceScalarQuantity("index(f) phi", idx_phi);

        // --- Diagnostics for grid glitches ---
        // (a) per-face rounding tension |raw − round(raw)| for both families.
        //     sum / 2π = the "raw" winding; if it lands near a half-integer,
        //     n_ijk rounding is unstable and the face's α-corner shifts no
        //     longer match the neighbors' (visible as an isolated swoop in
        //     the grid).
        auto sf = compute_spinning_form_sums(mesh, sp.k_shift, omega_used,
                                              psi_used, phi_used);
        VecXd tens_psi(mesh.nF), tens_phi(mesh.nF);
        for (int f = 0; f < mesh.nF; f++) {
            auto tension = [](double raw_2pi) {
                double raw = raw_2pi / (2.0 * M_PI);
                return std::isfinite(raw) ? std::abs(raw - std::round(raw))
                                          : 0.0;
            };
            tens_psi[f] = tension(sf.sum_psi[f]);
            tens_phi[f] = tension(sf.sum_phi[f]);
        }
        ps_mesh->addFaceScalarQuantity("rounding tension psi", tens_psi);
        ps_mesh->addFaceScalarQuantity("rounding tension phi", tens_phi);

        // (b) per-vertex min(|ψ|, |φ|). arg(Y_va) becomes noisy where this
        //     dips near 0 — the face's α_0 seed is an unstable angle.
        VecXd psiphi_min(mesh.nV);
        for (int v = 0; v < mesh.nV; v++)
            psiphi_min[v] = std::min(std::abs(sp.psi[v]), std::abs(sp.phi[v]));
        ps_mesh->addVertexScalarQuantity("min(|ψ|, |φ|)", psiphi_min);
    };

    update_pattern();

    // --- Streamline preview helper ---
    // Recomputes arm-0 per face from `alpha_use` and re-traces seeds. Used
    // during a drag to show how the cross field responds to the proposed
    // singularity location without waiting for the stripe eigensolve.
    auto update_streamlines = [&](const VecXd& alpha_use) {
        auto arm0 = compute_face_arm0(mesh, theta, face_frames, alpha_use);
        auto sl = trace_streamlines(mesh, face_frames, arm0, seed_faces,
                                     streamline_step, streamline_max_steps);
        polyscope::removeCurveNetwork("streamlines", false);
        auto* cn = polyscope::registerCurveNetwork("streamlines",
                                                    sl.nodes, sl.edges);
        cn->setRadius(streamline_radius);
        cn->setColor({0.95f, 0.55f, 0.15f});
        cn->setEnabled(true);
    };

    // --- Singularity-edit tool state ---
    // Drag: press-and-hold left mouse on a singular face, release on a
    // target face to relocate the singularity there. Place/Cancel pair
    // remain click-click.
    enum class Tool { Drag, PlacePair, CancelPair };
    static const char* tool_names[] = {
        "Drag singularity", "Place +1/−1 pair", "Cancel opposite pair"
    };
    Tool tool = Tool::Drag;
    int drag_source = -1;
    int pending_face = -1;   // for PlacePair / CancelPair click-click
    int hover_face  = -1;    // hovered face during a drag (for UI feedback)

    auto clear_pending = [&]() { pending_face = -1; drag_source = -1; };

    // Pick return values:
    //   >= 0 : face index (either on the mesh or resolved from a sphere hit)
    //    -1  : background / no hit
    //    -2  : hit the streamline overlay (caller should keep last hover)
    auto pick_face = [&]() -> int {
        ImGuiIO& io = ImGui::GetIO();
        glm::vec2 pos(io.MousePos.x, io.MousePos.y);
        auto hit = polyscope::pick::pickAtScreenCoords(pos);
        if (hit.first == nullptr) return -1;
        if (hit.first->name == "streamlines") return -2;
        if (hit.first->name == "sing+") {
            return (hit.second < sing_pos_faces.size())
                   ? sing_pos_faces[hit.second] : -1;
        }
        if (hit.first->name == "sing-") {
            return (hit.second < sing_neg_faces.size())
                   ? sing_neg_faces[hit.second] : -1;
        }
        if (hit.first != ps_mesh) return -1;
        size_t idx = hit.second;
        size_t nv = (size_t)mesh.nV;
        size_t nvf = nv + (size_t)mesh.nF;
        if (idx < nv || idx >= nvf) return -1;
        return (int)(idx - nv);
    };

    polyscope::state::userCallback = [&]() {
        bool nu_changed = ImGui::SliderFloat("nu", &nu_slider, 1.0f, 1000.0f,
                                              "%.1f", ImGuiSliderFlags_Logarithmic);
        bool hp_changed = ImGui::Checkbox("Hodge project omega to closed",
                                           &hodge_project);
        bool kd_changed = ImGui::Checkbox("Kill non-branch stripe defects",
                                           &kill_defects);
        bool ba_changed = ImGui::Checkbox("Branch-centroid attractor",
                                           &branch_attractor);

        if (ImGui::Button("Reset to GO")) {
            tc = tc_initial;
            alpha_dirty = true;
        }

        // Helper: commit a proposed face-index change — solves the face
        // Poisson, updates (tc.eta, tc.face_index), and canonicalizes.
        auto commit_k = [&](const Eigen::VectorXi& k_new) {
            apply_face_index_change(mesh, transport, tc, k_new, n);
            alpha_dirty = true;
        };

        int tool_idx = (int)tool;
        if (ImGui::Combo("Tool", &tool_idx, tool_names, IM_ARRAYSIZE(tool_names))) {
            tool = (Tool)tool_idx;
            clear_pending();
        }

        ImGuiIO& io = ImGui::GetIO();
        const bool left_click    = io.MouseClicked[ImGuiMouseButton_Left];
        const bool left_released = io.MouseReleased[ImGuiMouseButton_Left];
        const bool over_scene    = !io.WantCaptureMouse;

        if (tool == Tool::Drag) {
            if (left_click && over_scene && drag_source < 0) {
                int f = pick_face();
                if (f >= 0 && tc.face_index[f] != 0) {
                    drag_source = f;
                    // Disable Polyscope's default camera orbit for the
                    // duration of the drag; re-enabled on release. The flag
                    // is checked at the top of processInputEvents() (called
                    // before userCallback), so it affects the next frame
                    // onward — the current frame is just a click (no drag
                    // motion yet) so no camera orbit happens on it.
                    polyscope::state::doDefaultMouseInteraction = false;
                    // Swap the grid out for streamlines: the stripe resolve
                    // is too slow to run on every hover, but tracing the
                    // cross field is essentially free.
                    if (grid_q) grid_q->setEnabled(false);
                    // Choose seeds: random subset of the currently camera-
                    // facing faces. Stable across this drag (same RNG seed)
                    // so the streamline pattern doesn't scramble as the
                    // user drags; re-picked next time a drag starts.
                    {
                        glm::vec3 cam = polyscope::view::getCameraWorldPosition();
                        Vec3 cam_pos(cam.x, cam.y, cam.z);
                        std::vector<int> visible;
                        visible.reserve(mesh.nF);
                        for (int fi = 0; fi < mesh.nF; fi++) {
                            Vec3 p0 = mesh.V.row(mesh.F(fi, 0)).transpose();
                            Vec3 p1 = mesh.V.row(mesh.F(fi, 1)).transpose();
                            Vec3 p2 = mesh.V.row(mesh.F(fi, 2)).transpose();
                            Vec3 c = (p0 + p1 + p2) / 3.0;
                            Vec3 N = (p1 - p0).cross(p2 - p0);
                            if (N.dot(cam_pos - c) > 0) visible.push_back(fi);
                        }
                        seed_faces = choose_streamline_seeds_random(
                            mesh.nF, streamline_target_count, visible,
                            ++drag_counter);
                    }
                    update_streamlines(current_alpha);
                }
            }
            if (drag_source >= 0) {
                int new_hover = pick_face();
                // -2 = hover landed on the streamline overlay; keep the
                // previous on-mesh hover so releasing over a streamline
                // still commits the intended move.
                if (new_hover == -2) new_hover = hover_face;
                if (new_hover != hover_face) {
                    hover_face = new_hover;
                    Eigen::VectorXi preview = tc.face_index;
                    int k_src = preview[drag_source];
                    preview[drag_source] = 0;
                    if (hover_face >= 0 && hover_face != drag_source)
                        preview[hover_face] += k_src;
                    else
                        preview[drag_source] = k_src;  // off-mesh: restore
                    render_singularities(preview);

                    // Preview α for the proposed k: cached face-Poisson
                    // solve for η_patch, then tree reconstruct α. Both
                    // are O(|F|) / O(|V|); no stripe eigensolve.
                    Eigen::VectorXi k_diff = preview - tc.face_index;
                    VecXd eta_preview = tc.eta
                        + solve_curvature_patch(mesh, poisson_solver, k_diff);
                    TrivialConnection tc_preview;
                    tc_preview.eta = eta_preview;
                    tc_preview.alpha_ref = tc.alpha_ref;
                    VecXd alpha_preview = reconstruct_alpha(mesh, transport,
                                                             tc_preview, n);
                    update_streamlines(alpha_preview);
                }
                if (left_released) {
                    polyscope::removeCurveNetwork("streamlines", false);
                    if (hover_face >= 0 && hover_face != drag_source) {
                        Eigen::VectorXi k_new = tc.face_index;
                        k_new[hover_face] += k_new[drag_source];
                        k_new[drag_source] = 0;
                        commit_k(k_new);
                        // update_pattern will run at the end of this callback
                        // and rebuild a fresh grid_q.
                    } else {
                        render_singularities(tc.face_index);
                        if (grid_q) grid_q->setEnabled(true);
                    }
                    drag_source = -1;
                    hover_face = -1;
                    polyscope::state::doDefaultMouseInteraction = true;
                }
            }
            if (drag_source >= 0) {
                ImGui::Text("dragging face %d (k=%d)  →  %s",
                            drag_source, tc.face_index[drag_source],
                            hover_face >= 0 ? std::to_string(hover_face).c_str()
                                            : "(off mesh)");
            }
        } else if (left_click && over_scene) {
            int f = pick_face();
            if (f >= 0) {
                int k_f = tc.face_index[f];
                if (tool == Tool::PlacePair) {
                    if (pending_face < 0) pending_face = f;
                    else if (f == pending_face) pending_face = -1;
                    else {
                        Eigen::VectorXi k_new = tc.face_index;
                        k_new[pending_face] += 1;
                        k_new[f]            -= 1;
                        pending_face = -1;
                        commit_k(k_new);
                    }
                } else if (tool == Tool::CancelPair) {
                    if (pending_face < 0) {
                        if (k_f != 0) pending_face = f;
                    } else if (f == pending_face) {
                        pending_face = -1;
                    } else {
                        int k_p = tc.face_index[pending_face];
                        if (k_p != 0 && k_p + k_f == 0) {
                            Eigen::VectorXi k_new = tc.face_index;
                            k_new[pending_face] = 0;
                            k_new[f]            = 0;
                            commit_k(k_new);
                        }
                        pending_face = -1;
                    }
                }
            }
        }
        if (pending_face >= 0 && tool != Tool::Drag) {
            ImGui::Text("pending: face %d (k=%d)",
                        pending_face, tc.face_index[pending_face]);
        }

        if ((nu_changed || hp_changed || kd_changed || ba_changed || alpha_dirty)
            && (nu_slider != nu_current
                || hodge_project != hodge_project_current
                || kill_defects != kill_defects_current
                || branch_attractor != branch_attractor_current
                || alpha_dirty))
            update_pattern();
    };

    polyscope::show();
    return 0;
}

#include "mesh.h"
#include <cmath>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>

bool Mesh::load_obj(const std::string& path) {
    std::ifstream in(path);
    if (!in.is_open()) {
        std::cerr << "Failed to open " << path << "\n";
        return false;
    }

    std::vector<Vec3> verts;
    std::vector<Eigen::Vector3i> faces;
    std::string line;

    while (std::getline(in, line)) {
        std::istringstream ss(line);
        std::string token;
        ss >> token;

        if (token == "v") {
            Vec3 p;
            ss >> p.x() >> p.y() >> p.z();
            verts.push_back(p);
        } else if (token == "f") {
            // Handle "v", "v/vt", "v/vt/vn", "v//vn" formats
            Eigen::Vector3i f;
            for (int i = 0; i < 3; i++) {
                std::string vert_str;
                ss >> vert_str;
                // Extract vertex index (before first '/')
                size_t slash = vert_str.find('/');
                if (slash != std::string::npos)
                    vert_str = vert_str.substr(0, slash);
                f[i] = std::stoi(vert_str) - 1; // OBJ is 1-based
            }
            faces.push_back(f);
        }
    }

    nV = (int)verts.size();
    nF = (int)faces.size();

    V.resize(nV, 3);
    for (int i = 0; i < nV; i++)
        V.row(i) = verts[i].transpose();

    F.resize(nF, 3);
    for (int i = 0; i < nF; i++)
        F.row(i) = faces[i].transpose();

    std::cout << "Loaded mesh: " << nV << " vertices, " << nF << " faces\n";
    return true;
}

void Mesh::build() {
    build_edges();
    compute_angles_and_areas();
    compute_vertex_data();
}

void Mesh::build_edges() {
    // Build edge list and adjacency using a map from (min,max) vertex pair to edge index
    std::map<std::pair<int,int>, int> edge_map;

    // First pass: collect all edges from faces
    struct HalfEdge {
        int face;
        int opposite_corner; // corner index (0,1,2) opposite to this edge in the face
    };
    std::map<std::pair<int,int>, std::vector<HalfEdge>> edge_faces;

    for (int f = 0; f < nF; f++) {
        for (int c = 0; c < 3; c++) {
            int i = F(f, (c + 1) % 3);
            int j = F(f, (c + 2) % 3);
            auto key = std::make_pair(std::min(i, j), std::max(i, j));
            edge_faces[key].push_back({f, c});
        }
    }

    nE = (int)edge_faces.size();
    edges.resize(nE);
    E.resize(nE, 2);
    adj.resize(nV);

    int idx = 0;
    for (auto& [key, hes] : edge_faces) {
        auto& ed = edges[idx];
        ed.v0 = key.first;
        ed.v1 = key.second;
        ed.f0 = hes[0].face;
        ed.f1 = (hes.size() > 1) ? hes[1].face : -1;
        ed.beta0 = -1; // computed later
        ed.beta1 = -1;
        E(idx, 0) = ed.v0;
        E(idx, 1) = ed.v1;

        edge_map[key] = idx;
        adj[ed.v0].push_back({ed.v1, idx});
        adj[ed.v1].push_back({ed.v0, idx});
        idx++;
    }

    std::cout << "Built " << nE << " edges\n";
}

void Mesh::compute_angles_and_areas() {
    face_angles.resize(nF, 3);
    face_areas.resize(nF);

    for (int f = 0; f < nF; f++) {
        Vec3 p[3];
        for (int c = 0; c < 3; c++)
            p[c] = V.row(F(f, c)).transpose();

        // Edge vectors
        Vec3 e[3];
        for (int c = 0; c < 3; c++)
            e[c] = p[(c + 2) % 3] - p[(c + 1) % 3]; // edge opposite corner c

        // Angles at each corner
        for (int c = 0; c < 3; c++) {
            Vec3 a = p[(c + 1) % 3] - p[c];
            Vec3 b = p[(c + 2) % 3] - p[c];
            double cos_angle = a.dot(b) / (a.norm() * b.norm());
            cos_angle = std::clamp(cos_angle, -1.0, 1.0);
            face_angles(f, c) = std::acos(cos_angle);
        }

        // Area
        face_areas[f] = 0.5 * e[0].cross(e[1]).norm();
    }

    // Now fill in edge opposite angles and cotan weights
    // For each edge, find the opposite angles in its two adjacent faces
    for (int ei = 0; ei < nE; ei++) {
        auto& ed = edges[ei];
        int v0 = ed.v0, v1 = ed.v1;

        // In face f0, find the corner opposite to edge (v0,v1)
        for (int c = 0; c < 3; c++) {
            int a = F(ed.f0, (c + 1) % 3);
            int b = F(ed.f0, (c + 2) % 3);
            if ((a == v0 && b == v1) || (a == v1 && b == v0)) {
                ed.beta0 = face_angles(ed.f0, c);
                break;
            }
        }

        if (ed.f1 >= 0) {
            for (int c = 0; c < 3; c++) {
                int a = F(ed.f1, (c + 1) % 3);
                int b = F(ed.f1, (c + 2) % 3);
                if ((a == v0 && b == v1) || (a == v1 && b == v0)) {
                    ed.beta1 = face_angles(ed.f1, c);
                    break;
                }
            }
            ed.cot_weight = 0.5 * (1.0 / std::tan(ed.beta0) + 1.0 / std::tan(ed.beta1));
        } else {
            ed.cot_weight = 0.5 / std::tan(ed.beta0);
        }
    }
}

void Mesh::compute_vertex_data() {
    vertex_areas.setZero(nV);
    angle_sums.setZero(nV);
    is_boundary.resize(nV, false);

    for (int f = 0; f < nF; f++) {
        for (int c = 0; c < 3; c++) {
            int v = F(f, c);
            vertex_areas[v] += face_areas[f] / 3.0;
            angle_sums[v] += face_angles(f, c);
        }
    }

    for (int ei = 0; ei < nE; ei++) {
        if (edges[ei].f1 < 0) {
            is_boundary[edges[ei].v0] = true;
            is_boundary[edges[ei].v1] = true;
        }
    }
}

#include "pt/host_scene.h"

#include <fstream>
#include <sstream>

namespace pt {

bool load_obj(const std::string& path, MeshData& mesh, std::string& err) {
    std::ifstream in(path);
    if (!in) {
        err = "cannot open OBJ: " + path;
        return false;
    }
    mesh = MeshData{};
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ss(line);
        std::string tag;
        ss >> tag;
        if (tag == "v") {
            Vec3 p;
            ss >> p.x >> p.y >> p.z;
            mesh.positions.push_back(p);
        } else if (tag == "vn") {
            Vec3 n;
            ss >> n.x >> n.y >> n.z;
            mesh.normals.push_back(n);
        } else if (tag == "f") {
            std::vector<int> vidx;
            std::vector<int> nidx;
            std::string tok;
            while (ss >> tok) {
                int v = 0, vt = 0, vn = 0;
                char slash;
                std::istringstream ts(tok);
                ts >> v;
                if (ts.peek() == '/') {
                    ts >> slash;
                    if (ts.peek() != '/') ts >> vt;
                    if (ts.peek() == '/') {
                        ts >> slash >> vn;
                    }
                }
                if (v < 0) v = (int)mesh.positions.size() + v + 1;
                if (vn < 0) vn = (int)mesh.normals.size() + vn + 1;
                vidx.push_back(v - 1);
                nidx.push_back(vn - 1);
            }
            if (vidx.size() < 3) continue;
            bool use_n = !mesh.normals.empty() && nidx[0] >= 0;
            std::vector<Vec3> face_n;
            if (use_n) {
                // Expand to unique vertices if normals exist: store per-corner by duplicating.
            }
            for (size_t i = 1; i + 1 < vidx.size(); ++i) {
                mesh.indices.push_back(vidx[0]);
                mesh.indices.push_back(vidx[i]);
                mesh.indices.push_back(vidx[i + 1]);
            }
            (void)use_n;
            (void)face_n;
        }
    }
    if (mesh.positions.empty() || mesh.indices.empty()) {
        err = "OBJ has no triangles: " + path;
        return false;
    }
    // Drop mismatched normals; geometric normals will be generated.
    if (mesh.normals.size() != mesh.positions.size()) mesh.normals.clear();
    return true;
}

}  // namespace pt

#include "pt/host_scene.h"

#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace pt {
namespace {

// Minimal JSON reader for the subset of glTF 2.0 used by triangle meshes.
struct Json {
    enum Type { NUL, BOOL, NUM, STR, ARR, OBJ } type = NUL;
    bool b = false;
    double n = 0;
    std::string s;
    std::vector<Json> a;
    std::vector<std::pair<std::string, Json>> o;

    const Json* get(const std::string& k) const {
        if (type != OBJ) return nullptr;
        for (const auto& kv : o)
            if (kv.first == k) return &kv.second;
        return nullptr;
    }
    int as_int(int def = 0) const { return type == NUM ? (int)n : def; }
    double as_num(double def = 0) const { return type == NUM ? n : def; }
    const std::string& as_str() const { return s; }
};

struct Parser {
    const std::string& t;
    size_t i = 0;
    explicit Parser(const std::string& t_) : t(t_) {}
    void skip() {
        while (i < t.size() && (t[i] == ' ' || t[i] == '\n' || t[i] == '\r' || t[i] == '\t')) ++i;
    }
    bool eat(char c) {
        skip();
        if (i < t.size() && t[i] == c) {
            ++i;
            return true;
        }
        return false;
    }
    Json parse() {
        skip();
        if (i >= t.size()) return {};
        char c = t[i];
        if (c == '{') return parse_obj();
        if (c == '[') return parse_arr();
        if (c == '"') return parse_str();
        if (c == 't' || c == 'f') return parse_bool();
        if (c == 'n') {
            i += 4;
            return {};
        }
        return parse_num();
    }
    Json parse_obj() {
        Json j;
        j.type = Json::OBJ;
        ++i;
        skip();
        if (eat('}')) return j;
        while (i < t.size()) {
            Json key = parse_str();
            eat(':');
            Json val = parse();
            j.o.push_back({key.s, val});
            skip();
            if (eat('}')) break;
            eat(',');
        }
        return j;
    }
    Json parse_arr() {
        Json j;
        j.type = Json::ARR;
        ++i;
        skip();
        if (eat(']')) return j;
        while (i < t.size()) {
            j.a.push_back(parse());
            skip();
            if (eat(']')) break;
            eat(',');
        }
        return j;
    }
    Json parse_str() {
        Json j;
        j.type = Json::STR;
        skip();
        if (i < t.size() && t[i] == '"') ++i;
        while (i < t.size() && t[i] != '"') {
            if (t[i] == '\\' && i + 1 < t.size()) {
                ++i;
                char e = t[i++];
                if (e == 'n') j.s.push_back('\n');
                else if (e == 't') j.s.push_back('\t');
                else j.s.push_back(e);
            } else {
                j.s.push_back(t[i++]);
            }
        }
        if (i < t.size() && t[i] == '"') ++i;
        return j;
    }
    Json parse_bool() {
        Json j;
        j.type = Json::BOOL;
        if (t.compare(i, 4, "true") == 0) {
            j.b = true;
            i += 4;
        } else {
            j.b = false;
            i += 5;
        }
        return j;
    }
    Json parse_num() {
        Json j;
        j.type = Json::NUM;
        size_t start = i;
        if (t[i] == '-' || t[i] == '+') ++i;
        while (i < t.size() && ((t[i] >= '0' && t[i] <= '9') || t[i] == '.' || t[i] == 'e' || t[i] == 'E' ||
                                t[i] == '+' || t[i] == '-'))
            ++i;
        j.n = std::strtod(t.c_str() + start, nullptr);
        return j;
    }
};

std::string dir_of(const std::string& path) {
    auto p = path.find_last_of("/\\");
    if (p == std::string::npos) return ".";
    return path.substr(0, p);
}

bool read_file(const std::string& path, std::vector<uint8_t>& out) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    in.seekg(0, std::ios::end);
    std::streamoff n = in.tellg();
    in.seekg(0, std::ios::beg);
    out.resize((size_t)n);
    in.read(reinterpret_cast<char*>(out.data()), n);
    return true;
}

bool decode_base64_uri(const std::string& uri, std::vector<uint8_t>& out) {
    const std::string prefix = "data:application/octet-stream;base64,";
    const std::string prefix2 = "data:application/gltf-buffer;base64,";
    std::string b64;
    if (uri.compare(0, prefix.size(), prefix) == 0) b64 = uri.substr(prefix.size());
    else if (uri.compare(0, prefix2.size(), prefix2) == 0) b64 = uri.substr(prefix2.size());
    else return false;
    auto val = [](char c) -> int {
        if (c >= 'A' && c <= 'Z') return c - 'A';
        if (c >= 'a' && c <= 'z') return c - 'a' + 26;
        if (c >= '0' && c <= '9') return c - '0' + 52;
        if (c == '+') return 62;
        if (c == '/') return 63;
        return -1;
    };
    int buf = 0, bits = 0;
    for (char c : b64) {
        if (c == '=' || c == '\n' || c == '\r') continue;
        int v = val(c);
        if (v < 0) continue;
        buf = (buf << 6) | v;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back((uint8_t)((buf >> bits) & 0xff));
        }
    }
    return true;
}

int component_size(int component_type) {
    switch (component_type) {
        case 5120:
        case 5121:
            return 1;
        case 5122:
        case 5123:
            return 2;
        case 5125:
        case 5126:
            return 4;
        default:
            return 0;
    }
}

int type_count(const std::string& t) {
    if (t == "SCALAR") return 1;
    if (t == "VEC2") return 2;
    if (t == "VEC3") return 3;
    if (t == "VEC4") return 4;
    if (t == "MAT4") return 16;
    return 0;
}

}  // namespace

bool load_gltf(const std::string& path, MeshData& mesh, std::string& err) {
    mesh = MeshData{};
    std::vector<uint8_t> file;
    if (!read_file(path, file)) {
        err = "cannot open glTF: " + path;
        return false;
    }

    std::string json_text;
    std::vector<uint8_t> glb_bin;
    bool is_glb = file.size() >= 12 && file[0] == 'g' && file[1] == 'l' && file[2] == 'T' && file[3] == 'F';
    if (is_glb) {
        uint32_t json_len = 0;
        std::memcpy(&json_len, file.data() + 12, 4);
        if (20 + json_len > file.size()) {
            err = "invalid GLB header";
            return false;
        }
        json_text.assign(reinterpret_cast<char*>(file.data() + 20), json_len);
        size_t off = 20 + json_len;
        if (off + 8 <= file.size()) {
            uint32_t bin_len = 0, bin_type = 0;
            std::memcpy(&bin_len, file.data() + off, 4);
            std::memcpy(&bin_type, file.data() + off + 4, 4);
            if (bin_type == 0x004E4942 && off + 8 + bin_len <= file.size()) {
                glb_bin.assign(file.begin() + (off + 8), file.begin() + (off + 8 + bin_len));
            }
        }
    } else {
        json_text.assign(reinterpret_cast<char*>(file.data()), file.size());
    }

    Parser parser(json_text);
    Json root = parser.parse();
    const Json* buffers = root.get("buffers");
    const Json* views = root.get("bufferViews");
    const Json* accessors = root.get("accessors");
    const Json* meshes = root.get("meshes");
    if (!buffers || !views || !accessors || !meshes) {
        err = "glTF missing buffers/meshes";
        return false;
    }

    std::vector<std::vector<uint8_t>> buf_data(buffers->a.size());
    std::string base = dir_of(path);
    for (size_t i = 0; i < buffers->a.size(); ++i) {
        const Json& b = buffers->a[i];
        const Json* uri = b.get("uri");
        if (is_glb && i == 0 && (!uri || uri->s.empty())) {
            buf_data[i] = glb_bin;
            continue;
        }
        if (!uri) {
            err = "buffer without uri";
            return false;
        }
        if (!decode_base64_uri(uri->s, buf_data[i])) {
            std::string p = uri->s;
            if (p.find("://") == std::string::npos && p[0] != '/') p = base + "/" + p;
            if (!read_file(p, buf_data[i])) {
                err = "cannot read buffer " + p;
                return false;
            }
        }
    }

    auto read_accessor_f32 = [&](int acc_id, int expected_comps, std::vector<float>& out) -> bool {
        if (acc_id < 0 || acc_id >= (int)accessors->a.size()) return false;
        const Json& acc = accessors->a[acc_id];
        int view_id = acc.get("bufferView") ? acc.get("bufferView")->as_int(-1) : -1;
        int count = acc.get("count") ? acc.get("count")->as_int() : 0;
        int ctype = acc.get("componentType") ? acc.get("componentType")->as_int() : 0;
        std::string typ = acc.get("type") ? acc.get("type")->as_str() : "";
        int comps = type_count(typ);
        if (view_id < 0 || comps != expected_comps || ctype != 5126) return false;
        const Json& view = views->a[view_id];
        int buf_id = view.get("buffer") ? view.get("buffer")->as_int() : 0;
        int view_off = view.get("byteOffset") ? view.get("byteOffset")->as_int() : 0;
        int acc_off = acc.get("byteOffset") ? acc.get("byteOffset")->as_int() : 0;
        int stride = view.get("byteStride") ? view.get("byteStride")->as_int() : comps * 4;
        const auto& buf = buf_data[buf_id];
        out.resize((size_t)count * comps);
        for (int i = 0; i < count; ++i) {
            size_t off = (size_t)view_off + acc_off + (size_t)i * stride;
            if (off + comps * 4 > buf.size()) return false;
            for (int c = 0; c < comps; ++c) {
                float v;
                std::memcpy(&v, buf.data() + off + c * 4, 4);
                out[(size_t)i * comps + c] = v;
            }
        }
        return true;
    };

    auto read_indices = [&](int acc_id, std::vector<int>& out) -> bool {
        if (acc_id < 0 || acc_id >= (int)accessors->a.size()) return false;
        const Json& acc = accessors->a[acc_id];
        int view_id = acc.get("bufferView") ? acc.get("bufferView")->as_int(-1) : -1;
        int count = acc.get("count") ? acc.get("count")->as_int() : 0;
        int ctype = acc.get("componentType") ? acc.get("componentType")->as_int() : 0;
        if (view_id < 0) return false;
        const Json& view = views->a[view_id];
        int buf_id = view.get("buffer") ? view.get("buffer")->as_int() : 0;
        int view_off = view.get("byteOffset") ? view.get("byteOffset")->as_int() : 0;
        int acc_off = acc.get("byteOffset") ? acc.get("byteOffset")->as_int() : 0;
        int csize = component_size(ctype);
        int stride = view.get("byteStride") ? view.get("byteStride")->as_int() : csize;
        const auto& buf = buf_data[buf_id];
        out.resize(count);
        for (int i = 0; i < count; ++i) {
            size_t off = (size_t)view_off + acc_off + (size_t)i * stride;
            if (off + csize > buf.size()) return false;
            uint32_t v = 0;
            if (ctype == 5121) v = buf[off];
            else if (ctype == 5123) {
                uint16_t s;
                std::memcpy(&s, buf.data() + off, 2);
                v = s;
            } else if (ctype == 5125) {
                std::memcpy(&v, buf.data() + off, 4);
            } else return false;
            out[i] = (int)v;
        }
        return true;
    };

    for (const Json& mesh_j : meshes->a) {
        const Json* prims = mesh_j.get("primitives");
        if (!prims) continue;
        for (const Json& prim : prims->a) {
            int mode = prim.get("mode") ? prim.get("mode")->as_int(4) : 4;
            if (mode != 4) continue;
            const Json* attrs = prim.get("attributes");
            if (!attrs || !attrs->get("POSITION")) continue;
            int pos_id = attrs->get("POSITION")->as_int();
            std::vector<float> pos;
            if (!read_accessor_f32(pos_id, 3, pos)) {
                err = "failed to read POSITION";
                return false;
            }
            int base_v = (int)mesh.positions.size();
            int vcount = (int)pos.size() / 3;
            for (int i = 0; i < vcount; ++i) {
                mesh.positions.push_back(Vec3(pos[i * 3], pos[i * 3 + 1], pos[i * 3 + 2]));
            }
            if (attrs->get("NORMAL")) {
                std::vector<float> nrm;
                if (read_accessor_f32(attrs->get("NORMAL")->as_int(), 3, nrm) && (int)nrm.size() / 3 == vcount) {
                    if (mesh.normals.size() < mesh.positions.size() - vcount)
                        mesh.normals.resize(mesh.positions.size() - vcount, Vec3(0.f, 1.f, 0.f));
                    for (int i = 0; i < vcount; ++i)
                        mesh.normals.push_back(Vec3(nrm[i * 3], nrm[i * 3 + 1], nrm[i * 3 + 2]));
                }
            }
            std::vector<int> idx;
            if (prim.get("indices")) {
                if (!read_indices(prim.get("indices")->as_int(), idx)) {
                    err = "failed to read indices";
                    return false;
                }
            } else {
                idx.resize(vcount);
                for (int i = 0; i < vcount; ++i) idx[i] = i;
            }
            for (int id : idx) mesh.indices.push_back(base_v + id);
        }
    }

    if (mesh.positions.empty() || mesh.indices.empty()) {
        err = "glTF has no triangle primitives";
        return false;
    }
    if (mesh.normals.size() != mesh.positions.size()) mesh.normals.clear();
    return true;
}

}  // namespace pt

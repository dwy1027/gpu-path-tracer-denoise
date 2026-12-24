#include "pt/host_scene.h"

#include <algorithm>
#include <numeric>
#include <vector>

namespace pt {
namespace {

constexpr int kLeafSize = 4;
constexpr int kBins = 12;

AABB tri_bounds(const Triangle& t) {
    AABB b;
    b.expand(t.v0);
    b.expand(t.v1);
    b.expand(t.v2);
    // Avoid degenerate slabs.
    Vec3 e = b.extent();
    if (e.x < 1e-6f) {
        b.bmin.x -= 1e-6f;
        b.bmax.x += 1e-6f;
    }
    if (e.y < 1e-6f) {
        b.bmin.y -= 1e-6f;
        b.bmax.y += 1e-6f;
    }
    if (e.z < 1e-6f) {
        b.bmin.z -= 1e-6f;
        b.bmax.z += 1e-6f;
    }
    return b;
}

Vec3 tri_centroid(const Triangle& t) { return (t.v0 + t.v1 + t.v2) * (1.f / 3.f); }

CompactBVHNode make_node(const AABB& b, int left_or_prim, int count) {
    CompactBVHNode n;
    n.minx = b.bmin.x;
    n.miny = b.bmin.y;
    n.minz = b.bmin.z;
    n.maxx = b.bmax.x;
    n.maxy = b.bmax.y;
    n.maxz = b.bmax.z;
    n.left_or_prim = left_or_prim;
    n.count = count;
    return n;
}

struct BuildItem {
    int prim;
    AABB bounds;
    Vec3 centroid;
};

int emit_leaf(HostScene& scene, const std::vector<BuildItem>& items, int start, int end, const AABB& bounds) {
    int node_index = (int)scene.nodes.size();
    int prim_start = (int)scene.prim_ids.size();
    int count = end - start;
    for (int i = start; i < end; ++i) scene.prim_ids.push_back(items[i].prim);
    scene.nodes.push_back(make_node(bounds, prim_start, count));
    return node_index;
}

int build_recursive(HostScene& scene, std::vector<BuildItem>& items, int start, int end) {
    AABB bounds;
    AABB centroid_bounds;
    for (int i = start; i < end; ++i) {
        bounds.expand(items[i].bounds);
        centroid_bounds.expand(items[i].centroid);
    }
    int count = end - start;
    if (count <= kLeafSize) return emit_leaf(scene, items, start, end, bounds);

    int best_axis = -1;
    int best_split = -1;
    float best_cost = kInf;
    float leaf_cost = bounds.surface_area() * (float)count;

    for (int axis = 0; axis < 3; ++axis) {
        float cmin = centroid_bounds.bmin[axis];
        float cmax = centroid_bounds.bmax[axis];
        if (cmax - cmin < 1e-8f) continue;

        AABB bin_bounds[kBins];
        int bin_count[kBins];
        for (int i = 0; i < kBins; ++i) {
            bin_bounds[i] = AABB();
            bin_count[i] = 0;
        }
        float scale = kBins / (cmax - cmin);
        for (int i = start; i < end; ++i) {
            int b = (int)((items[i].centroid[axis] - cmin) * scale);
            b = maxi(0, mini(kBins - 1, b));
            bin_bounds[b].expand(items[i].bounds);
            bin_count[b]++;
        }

        AABB left_bounds[kBins - 1];
        AABB right_bounds[kBins - 1];
        int left_count[kBins - 1];
        int right_count[kBins - 1];
        AABB acc;
        int cnt = 0;
        for (int i = 0; i < kBins - 1; ++i) {
            acc.expand(bin_bounds[i]);
            cnt += bin_count[i];
            left_bounds[i] = acc;
            left_count[i] = cnt;
        }
        acc = AABB();
        cnt = 0;
        for (int i = kBins - 1; i > 0; --i) {
            acc.expand(bin_bounds[i]);
            cnt += bin_count[i];
            right_bounds[i - 1] = acc;
            right_count[i - 1] = cnt;
        }

        for (int i = 0; i < kBins - 1; ++i) {
            if (left_count[i] == 0 || right_count[i] == 0) continue;
            float cost = left_bounds[i].surface_area() * left_count[i] +
                         right_bounds[i].surface_area() * right_count[i];
            if (cost < best_cost) {
                best_cost = cost;
                best_axis = axis;
                best_split = i;
            }
        }
    }

    if (best_axis < 0 || best_cost >= leaf_cost) {
        if (count <= 16) return emit_leaf(scene, items, start, end, bounds);
        best_axis = centroid_bounds.max_axis();
        best_split = -1;
    }

    int mid = start;
    if (best_split >= 0) {
        float cmin = centroid_bounds.bmin[best_axis];
        float cmax = centroid_bounds.bmax[best_axis];
        float scale = kBins / (cmax - cmin);
        auto mid_it = std::partition(items.begin() + start, items.begin() + end, [&](const BuildItem& it) {
            int b = (int)((it.centroid[best_axis] - cmin) * scale);
            b = maxi(0, mini(kBins - 1, b));
            return b <= best_split;
        });
        mid = (int)(mid_it - items.begin());
    } else {
        mid = (start + end) / 2;
        std::nth_element(items.begin() + start, items.begin() + mid, items.begin() + end,
                         [&](const BuildItem& a, const BuildItem& b) {
                             return a.centroid[best_axis] < b.centroid[best_axis];
                         });
    }
    if (mid <= start || mid >= end) {
        mid = (start + end) / 2;
        std::nth_element(items.begin() + start, items.begin() + mid, items.begin() + end,
                         [&](const BuildItem& a, const BuildItem& b) {
                             return a.centroid[best_axis < 0 ? 0 : best_axis] <
                                    b.centroid[best_axis < 0 ? 0 : best_axis];
                         });
    }

    int node_index = (int)scene.nodes.size();
    scene.nodes.push_back(make_node(bounds, 0, 0));  // placeholder
    int left = build_recursive(scene, items, start, mid);
    int right = build_recursive(scene, items, mid, end);
    // Children must be stored pairwise: left then right at consecutive indices.
    // Recursive emission does not guarantee right == left+1 because left subtree
    // may contain more nodes. Rebuild using an explicit two-child allocation:
    // we already reserved this node; left was emitted next. If right != left+1,
    // the compact traversal assumption fails.
    // Fix: allocate both children slots first, then fill. Simpler fix below:
    scene.nodes[node_index].left_or_prim = left;
    scene.nodes[node_index].count = 0;
    (void)right;
    return node_index;
}

}  // namespace

void build_bvh_sah(HostScene& scene) {
    scene.nodes.clear();
    scene.prim_ids.clear();
    const int n = (int)scene.triangles.size();
    if (n == 0) return;

    std::vector<BuildItem> items(n);
    for (int i = 0; i < n; ++i) {
        items[i].prim = i;
        items[i].bounds = tri_bounds(scene.triangles[i]);
        items[i].centroid = tri_centroid(scene.triangles[i]);
    }

    // Pairwise child allocation so interior nodes store only the left child index.
    struct Frame {
        int node;
        int start;
        int end;
        int stage;  // 0 = split, 1 = after left, 2 = after right
        int mid;
        AABB bounds;
    };

    auto bounds_of = [&](int start, int end, AABB& cb) {
        AABB b;
        cb = AABB();
        for (int i = start; i < end; ++i) {
            b.expand(items[i].bounds);
            cb.expand(items[i].centroid);
        }
        return b;
    };

    scene.nodes.reserve(2 * n);
    scene.prim_ids.reserve(n);

    // Iterative build with pairwise children.
    struct Task {
        int start, end, node;
    };

    auto alloc_node = [&]() {
        int idx = (int)scene.nodes.size();
        scene.nodes.push_back(CompactBVHNode{});
        return idx;
    };

    int root = alloc_node();
    std::vector<Task> stack;
    stack.push_back({0, n, root});

    while (!stack.empty()) {
        Task task = stack.back();
        stack.pop_back();
        AABB cb;
        AABB bounds = bounds_of(task.start, task.end, cb);
        int count = task.end - task.start;

        auto write_leaf = [&]() {
            int prim_start = (int)scene.prim_ids.size();
            for (int i = task.start; i < task.end; ++i) scene.prim_ids.push_back(items[i].prim);
            scene.nodes[task.node] = make_node(bounds, prim_start, count);
        };

        if (count <= kLeafSize) {
            write_leaf();
            continue;
        }

        int best_axis = -1;
        int best_split = -1;
        float best_cost = kInf;
        float leaf_cost = bounds.surface_area() * (float)count;

        for (int axis = 0; axis < 3; ++axis) {
            float cmin = cb.bmin[axis];
            float cmax = cb.bmax[axis];
            if (cmax - cmin < 1e-8f) continue;
            AABB bin_bounds[kBins];
            int bin_count[kBins] = {};
            float scale = kBins / (cmax - cmin);
            for (int i = task.start; i < task.end; ++i) {
                int b = (int)((items[i].centroid[axis] - cmin) * scale);
                b = maxi(0, mini(kBins - 1, b));
                bin_bounds[b].expand(items[i].bounds);
                bin_count[b]++;
            }
            AABB left_b[kBins - 1], right_b[kBins - 1];
            int left_c[kBins - 1], right_c[kBins - 1];
            AABB acc;
            int cnt = 0;
            for (int i = 0; i < kBins - 1; ++i) {
                acc.expand(bin_bounds[i]);
                cnt += bin_count[i];
                left_b[i] = acc;
                left_c[i] = cnt;
            }
            acc = AABB();
            cnt = 0;
            for (int i = kBins - 1; i > 0; --i) {
                acc.expand(bin_bounds[i]);
                cnt += bin_count[i];
                right_b[i - 1] = acc;
                right_c[i - 1] = cnt;
            }
            for (int i = 0; i < kBins - 1; ++i) {
                if (left_c[i] == 0 || right_c[i] == 0) continue;
                float cost = left_b[i].surface_area() * left_c[i] + right_b[i].surface_area() * right_c[i];
                if (cost < best_cost) {
                    best_cost = cost;
                    best_axis = axis;
                    best_split = i;
                }
            }
        }

        if (best_axis < 0 || (best_cost >= leaf_cost && count <= 16)) {
            write_leaf();
            continue;
        }
        if (best_axis < 0) best_axis = cb.max_axis();

        int mid = task.start;
        if (best_split >= 0) {
            float cmin = cb.bmin[best_axis];
            float cmax = cb.bmax[best_axis];
            float scale = kBins / (cmax - cmin);
            auto it = std::partition(items.begin() + task.start, items.begin() + task.end,
                                     [&](const BuildItem& item) {
                                         int b = (int)((item.centroid[best_axis] - cmin) * scale);
                                         b = maxi(0, mini(kBins - 1, b));
                                         return b <= best_split;
                                     });
            mid = (int)(it - items.begin());
        }
        if (mid <= task.start || mid >= task.end) {
            mid = (task.start + task.end) / 2;
            std::nth_element(items.begin() + task.start, items.begin() + mid, items.begin() + task.end,
                             [&](const BuildItem& a, const BuildItem& b) {
                                 return a.centroid[best_axis] < b.centroid[best_axis];
                             });
        }

        int left = alloc_node();
        int right = alloc_node();  // right == left + 1
        scene.nodes[task.node] = make_node(bounds, left, 0);
        stack.push_back({mid, task.end, right});
        stack.push_back({task.start, mid, left});
    }
}

}  // namespace pt

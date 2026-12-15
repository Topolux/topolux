// Ray casting on a triangle mesh with a bounding volume hierarchy (BVH).
#pragma once

#include <cstdint>
#include <vector>

namespace topolux {

class MeshBvh {
 public:
  // V: nv x 3 vertices, F: nf x 3 vertex indices (copied).
  MeshBvh(const double* V, int64_t nv, const int32_t* F, int64_t nf);

  int64_t n_faces() const { return static_cast<int64_t>(F_.size() / 3); }
  int64_t n_nodes() const { return static_cast<int64_t>(nodes_.size()); }

  // Nearest hit of o + s d with tmin < s < tmax (both sides of a face count).
  // Returns the face index or -1; s, u, v are the ray parameter and the
  // barycentric coordinates of the hit (point = (1-u-v) A + u B + v C).
  int64_t intersect(const double* o, const double* d, double tmin, double tmax, double& s, double& u,
                    double& v) const;

  // n rays (OpenMP); t[i] = NaN and face[i] = -1 where nothing is hit.
  void intersect_many(const double* O, const double* D, int64_t n, double tmin, double tmax, double* t,
                      int64_t* face, double* uv) const;

  // Faces whose bounding box comes within r of p.
  std::vector<int64_t> faces_near(const double* p, double r) const;

 private:
  struct Node {
    double lo[3], hi[3];
    int32_t left;   // inner node: index of the left child (the right one is left + 1)
    int32_t first;  // leaf: first entry in order_
    int32_t count;  // leaf: number of faces, 0 for an inner node
  };
  std::vector<double> V_;
  std::vector<int32_t> F_;
  std::vector<int32_t> order_;
  std::vector<Node> nodes_;
};

}  // namespace topolux

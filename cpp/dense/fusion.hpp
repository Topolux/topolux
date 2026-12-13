// Voxel fusion of the depth maps of many stereo pairs.
//
// Each pair adds its points; a voxel keeps the sum of its points and colours,
// the number of points and the number of pairs that put a point in it. The
// result is one mean point per voxel that enough pairs support, counting the
// pairs of the voxels just above and below as support too.
#pragma once

#include <cstdint>
#include <vector>

namespace topolux {

struct Rectification {
  int vertical;      // 1: the disparity runs along the rows
  double fx, fy;     // rectified focal lengths of the left camera
  double cx, cy;     // rectified principal point of the left camera
  double dc;         // c_left - c_right along the disparity axis
  double tf;         // P2[k][3] = -f * baseline
  double M[9];       // rectified left frame -> world (row major)
  double b[3];       // world position of the rectified origin
};

class VoxelFusion {
 public:
  VoxelFusion(double ox, double oy, double oz, double cell);

  // Triangulate a disparity map (NaN = no match) and add its points as one pair.
  // rgb is the rectified left image (h x w x 3). Returns the number of points added.
  int64_t add_disparity(const float* disp, int64_t h, int64_t w, const uint8_t* rgb, const Rectification& r);

  // Add points of one pair directly.
  int64_t add_points(const double* xyz, const uint8_t* rgb, int64_t n);

  int64_t voxels() const { return static_cast<int64_t>(acc_.size()); }
  int64_t pairs() const { return static_cast<int64_t>(pair_); }

  // Mean point and colour of the voxels with at least min_support pairs.
  void result(int min_support, std::vector<double>& xyz, std::vector<uint8_t>& rgb,
              std::vector<int32_t>& support) const;

 private:
  struct Acc {
    double x, y, z;
    float r, g, b;
    uint32_t n, pairs, last;
  };
  bool key(double x, double y, double z, int64_t& k) const;
  void add(double x, double y, double z, const uint8_t* c);
  // open addressing hash table: voxel key -> index into acc_ (or kEmpty)
  uint32_t find_or_insert(int64_t k);
  int64_t find(int64_t k) const;
  void grow();

  double o_[3], cell_;
  uint32_t pair_ = 0;
  std::vector<int64_t> keys_;   // table slots, -1 = empty
  std::vector<uint32_t> slots_;
  uint64_t mask_ = 0;
  int64_t last_key_ = -1;  // neighbouring pixels often fall in the same voxel
  uint32_t last_index_ = 0;
  std::vector<int64_t> order_;  // key of each voxel, in insertion order
  std::vector<Acc> acc_;
};

}  // namespace topolux

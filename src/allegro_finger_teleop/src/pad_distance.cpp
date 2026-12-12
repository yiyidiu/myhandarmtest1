// Signed separation of two convex working surfaces. The caller supplies
// outward-oriented triangular hulls and palm-frame link transforms in metres.
#include <fcl/fcl.h>
#include <limits>
#include <memory>
#include <vector>

namespace {
using Pad = fcl::Convexd;

fcl::Transform3d transform(const double* pose) {
  auto t = fcl::Transform3d::Identity();
  t.translation() = Eigen::Map<const fcl::Vector3d>(pose);
  t.linear() = Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>(pose + 3);
  return t;
}
}  // namespace

extern "C" Pad* fr3_pad_new(const double* vertices, int count, const int* faces, int triangles) {
  if (!vertices || count < 4 || !faces || triangles < 4) return nullptr;
  try {
    auto points = std::make_shared<std::vector<fcl::Vector3d>>();
    points->reserve(count);
    for (int i = 0; i < count; ++i) points->emplace_back(vertices + 3 * i);
    auto indices = std::make_shared<std::vector<int>>(faces, faces + 4 * triangles);
    for (int i = 0; i < 4 * triangles; ++i) {
      if (i % 4 == 0 ? faces[i] != 3 : (faces[i] < 0 || faces[i] >= count)) return nullptr;
    }
    return new Pad(points, triangles, indices, true);
  } catch (...) {
    return nullptr;
  }
}

extern "C" void fr3_pad_free(Pad* pad) { delete pad; }

extern "C" double fr3_pad_gap(const Pad* a, const double* pa, const Pad* b, const double* pb,
                              double* witnesses) {
  if (a && b && pa && pb && witnesses) {
    try {
      fcl::DistanceResultd result;
      const double gap = fcl::distance(a, transform(pa), b, transform(pb),
                                      fcl::DistanceRequestd(true, true, 0., 0., 1.e-10), result);
      for (int i = 0; i < 2; ++i)
        for (int k = 0; k < 3; ++k)
          witnesses[3 * i + k] = result.nearest_points[i][k];
      return gap;
    } catch (...) {}
  }
  return std::numeric_limits<double>::quiet_NaN();
}

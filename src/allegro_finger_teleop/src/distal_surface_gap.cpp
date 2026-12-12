// Euclidean distance between the open triangle surfaces attached to the distal
// phalanges. All coordinates are from one MANO inference, in metres.
#include <fcl/fcl.h>
#include <algorithm>
#include <array>
#include <cmath>

extern "C" int fr3_distal_patch_gaps(const double* xyz, int triangles, int digits,
                                    const int* offsets, double* gaps)
{
  if (!xyz || !offsets || !gaps || (digits != 4 && digits != 5) ||
      offsets[0] != 0 || offsets[digits] != triangles)
    return 0;
  try {
    std::array<fcl::BVHModel<fcl::OBBRSSd>, 5> patches;
    for (int f = 0; f < digits; ++f) {
      const int count = offsets[f + 1] - offsets[f];
      if (count <= 0 || offsets[f + 1] > triangles)
        return 0;
      auto& patch = patches[f];
      if (patch.beginModel(count, 3 * count) != fcl::BVH_OK)
        return 0;
      for (int i = offsets[f]; i < offsets[f + 1]; ++i) {
        const double* t = xyz + i * 9;
        if (patch.addTriangle(fcl::Vector3d(t[0], t[1], t[2]),
                              fcl::Vector3d(t[3], t[4], t[5]),
                              fcl::Vector3d(t[6], t[7], t[8])) != fcl::BVH_OK)
          return 0;
      }
      if (patch.endModel() != fcl::BVH_OK)
        return 0;
    }
    const auto identity = fcl::Transform3d::Identity();
    for (int f = 0; f < digits - 1; ++f) {
      fcl::DistanceResultd result;
      const double d = fcl::distance(&patches[f], identity, &patches[digits - 1], identity,
                                     fcl::DistanceRequestd(), result);
      if (!std::isfinite(d))
        return 0;
      if (d < 0.0) {
        fcl::CollisionResultd collision;
        fcl::collide(&patches[f], identity, &patches[digits - 1], identity,
                     fcl::CollisionRequestd(), collision);
        if (!collision.isCollision()) return 0;
      }
      gaps[f] = std::max(0.0, d);
    }
    return 1;
  } catch (...) {
    return 0;
  }
}

// Keep the four-patch ABI for existing native replay tools.
extern "C" int fr3_distal_surface_gaps(const double* xyz, int triangles,
                                      const int* offsets, double* gaps) {
  return fr3_distal_patch_gaps(xyz, triangles, 4, offsets, gaps);
}

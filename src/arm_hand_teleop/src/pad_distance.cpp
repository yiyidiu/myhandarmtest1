// Signed gap and nearest points of the declared convex collision shapes.
// The FCL 0.6 signed convex query can get stuck at near tangency. Keep the
// hand solver bounded. The independent swept collision guard is unchanged.
#include <BulletCollision/CollisionShapes/btConvexHullShape.h>
#include <BulletCollision/NarrowPhaseCollision/btGjkEpa2.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>

namespace {
using Pad = btConvexHullShape;
static_assert(sizeof(btScalar) == sizeof(double), "Use the double precision Bullet ABI");

// Solve in millimetres so the contact features are well above the absolute
// epsilon in the convex query. All inputs and outputs of the C API are in m.
constexpr double kMm = 1000.;
btVector3 point(const double* p) { return kMm * btVector3(p[0], p[1], p[2]); }

btTransform transform(const double* pose) {
  return btTransform(btMatrix3x3(pose[3], pose[4], pose[5], pose[6], pose[7], pose[8],
                                 pose[9], pose[10], pose[11]), point(pose));
}
}  // namespace

extern "C" Pad* teleop_pad_hull(const double* vertices, int count) {
  if (!vertices || count < 4) return nullptr;
  try {
    std::unique_ptr<Pad> pad(new Pad);
    pad->setMargin(0.);  // The vertices already describe the outer surface.
    for (int i = 0; i < count; ++i) pad->addPoint(point(vertices + 3*i), false);
    pad->recalcLocalAabb();
    return pad.release();
  } catch (...) {
    return nullptr;
  }
}

extern "C" void fr3_pad_free(Pad* pad) { delete pad; }

extern "C" double fr3_pad_gap(const Pad* a, const double* pa, const Pad* b, const double* pb,
                              double* witnesses) {
  const double invalid = std::numeric_limits<double>::quiet_NaN();
  if (!a || !b || !pa || !pb || !witnesses) return invalid;
  try {
    const auto ta = transform(pa), tb = transform(pb);
    // The gap is symmetric. If a degenerate simplex fails the support
    // check, repeat the same bounded query in the other local frame.
    for (bool swap : {false, true}) {
      const auto& from = swap ? tb : ta;
      const auto& to = swap ? ta : tb;
      const auto guess = from.getBasis().transpose() * (to.getOrigin() - from.getOrigin());
      for (const auto& axis : {guess, -guess, btVector3(1, 0, 0), btVector3(0, 1, 0), btVector3(0, 0, 1)}) {
        btGjkEpaSolver2::sResults result;
        if (!btGjkEpaSolver2::SignedDistance(swap ? b : a, from, swap ? a : b, to, axis, result)) continue;
        if (swap) std::swap(result.witnesses[0], result.witnesses[1]);
        const double d = result.distance;
        if (!std::isfinite(d)) continue;
        if (std::abs(d) > 1.e-7) {
          const auto n = (result.witnesses[1] - result.witnesses[0]) / d;
          const auto p = ta * a->localGetSupportingVertexWithoutMargin(ta.getBasis().transpose() * n);
          const auto q = tb * b->localGetSupportingVertexWithoutMargin(tb.getBasis().transpose() * -n);
          // Bound the discrepancy to 1 micrometre near contact, 0.1% at range.
          if ((q - p).dot(n) < d - 1.e-3 * std::max(1., std::abs(d))) continue;
        }
        for (int i = 0; i < 2; ++i)
          for (int k = 0; k < 3; ++k)
            witnesses[3*i+k] = result.witnesses[i][k] / kMm;
        return d / kMm;
      }
    }
  } catch (...) {}
  return invalid;  // The caller rejects the entire frame, never a false zero.
}

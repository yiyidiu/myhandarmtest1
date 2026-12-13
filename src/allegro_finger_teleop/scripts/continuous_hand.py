"""One palm-local IK problem for the free hand. Lengths are in metres."""
from collections import deque
from typing import NamedTuple, Optional

import numpy as np
from scipy.optimize import least_squares

from hand_shape import PalmRegistration
from retarget import direction_alignment, palm_basis, unit
from surface_model import SurfaceModel


LONG_TIPS = np.arange(8, 21, 4)  # Include the little finger even when the robot has fewer digits.


def _dot(x, y):
    return np.einsum("fi,fi->f", x, y)


def _projection(normal, jacobian):
    return np.einsum("fi,fij->fj", normal, jacobian)


def _normalize(v):
    length = np.linalg.norm(v, axis=-1)
    return length, v/np.maximum(length[..., None], 1.e-10)


def _relative_bends(segments, jacobian=None):
    """Middle and distal angles about the proximal link, for all long fingers."""
    u, v = segments[:-1, :1], segments[:-1, 1:]
    sine, axis = _normalize(np.cross(u, v))
    angle = np.arctan2(sine, np.sum(u*v, axis=2))
    if jacobian is None:
        return angle
    # Project the relative angular velocity onto the bend axis.
    du = np.cross(axis, u)/np.sum(u*u, axis=2, keepdims=True)
    dv = np.cross(axis, v)/np.sum(v*v, axis=2, keepdims=True)
    return angle, (np.einsum("fki,fkij->fkj", dv, jacobian[:-1, 1:])
                   - np.einsum("fki,fij->fkj", du, jacobian[:-1, 0]))


def _hinge_angle(directions):
    a, b = directions[-1, -2:]
    return np.arctan2(np.linalg.norm(np.cross(a, b)), a @ b)


def _centre(hand):
    return .75*hand[..., 3, :]+.25*hand[..., 2, :]


def _facing(hand):
    """Signed axial position of the thumb pad along each distal phalanx.

    A pad near the fingertip can face sideways in an oblique pinch. Compare
    proximity to the two ends of the phalanx, independent of camera roll.
    """
    start, end = hand[:-1, 2], hand[:-1, 3]
    return _dot(_centre(hand[-1])-.5*(start+end), unit(end-start))


def _box_gap(offset, frame, centre, extent):
    local = np.einsum("fi,fij->fj", offset, frame)-centre
    closest = local.clip(-extent, extent)
    gap, normal = _normalize((frame @ (local-closest)[..., None])[..., 0])
    # The unsigned projection vanishes inside a box. Use its nearest
    # outward face so an overlapping trial step still has an escape gradient.
    inside = gap < 1.e-10
    if inside.any():
        face = np.abs(local)-extent
        rows = np.flatnonzero(inside)
        cols = np.argmax(face[rows], axis=1)
        gap[rows] = face[rows, cols]
        sign = np.where(local[rows, cols] < 0., -1., 1.)
        normal[rows] = frame[rows, :, cols]*sign[:, None]
    return gap, normal


def _cylinder_gap(offset, frame, shafts):
    """Distance and outward normal at the side, end disc or circular rim."""
    delta = offset-(frame @ shafts[:, :3, None])[..., 0]
    axis = (frame @ shafts[:, 3:6, None])[..., 0]
    height = _dot(delta, axis)
    radius, radial = _normalize(delta-axis*height[:, None])
    side = radius-shafts[:, 6]
    end = np.abs(height)-shafts[:, 7]
    cap = np.sign(height)[:, None]*axis
    distance, normal = _normalize(radial*np.maximum(0., side)[:, None]+cap*np.maximum(0., end)[:, None])
    inside = (side <= 0.) & (end <= 0.)
    normal[inside] = np.where((side > end)[:, None], radial, cap)[inside]
    distance[inside] = np.maximum(side, end)[inside]
    return np.where(shafts[:, 6] > 0., distance, np.inf), normal


def _shell(model, fk, reverse=False):
    """Sphere on one digit to the solid phalanx of the other, in either order."""
    bones, pads, rotations = fk[:3]
    long, thumb = slice(None, -1), slice(-1, None)
    a, b = (long, thumb) if reverse else (thumb, long)
    offset = pads[a]-bones[b, 2]
    frame = np.broadcast_to(rotations[b], (len(offset), 3, 3))
    gap, normal = _box_gap(offset, frame, model.body_offsets[b], model.half_extents[b])
    if model.shafts is not None:
        shaft, outward = _cylinder_gap(offset, frame, model.shafts[b])
        use = shaft < gap
        gap[use], normal[use] = shaft[use], outward[use]
    shell = gap-model.pad_radii[a]
    if len(fk) == 4:
        return shell
    jb, jp, jw = fk[4:7]
    relative = jp[a]-jb[b, 2]-np.cross(jw[b], offset[:, :, None], axis=1)
    return shell, _projection(normal, relative)


def _convex_gap(surfaces, centres, fk):
    bones, _, rotations = fk[:3]
    origins = bones[:, 2]
    _, direction = _normalize(centres[-1]-centres[:-1])
    gap, normal, nearest = surfaces.measure(origins, rotations, direction)
    if len(fk) == 4:
        return gap
    jb, _, jw = fk[4:7]
    arm = nearest[:, 0]-origins[:-1]
    thumb = nearest[:, 1]-origins[-1]
    a = jb[:-1, 2]+np.cross(jw[:-1], arm[:, :, None], axis=1)
    b = jb[-1:, 2]+np.cross(jw[-1:], thumb[:, :, None], axis=1)
    return gap, _projection(normal, b-a)


def distances(model, fk):
    """Signed pad-to-pad and thumb-pad-to-distal-body gaps, with optional Jacobians."""
    pads = fk[1]
    if model.surfaces is not None:
        cap = _convex_gap(model.surfaces, pads, fk)
    else:
        span, direction = _normalize(pads[-1]-pads[:-1])
        cap = span-model.pad_radii[-1]-model.pad_radii[:-1]
        if len(fk) != 4:
            cap = cap, _projection(direction, fk[5][-1]-fk[5][:-1])
    shell = _shell(model, fk)
    if len(fk) == 4:
        return cap, shell
    return cap[0], shell[0], cap[1], shell[1]


class FingerClearance:
    """Separate the solid links while allowing the thumb working pad to touch."""

    def __init__(self, model):
        count = model.chain_size
        i, j = np.triu_indices(count*3, k=1)
        # Pairs on the same digit and the thumb mount are handled by the robot.
        keep = (i//3 != j//3) & (j != 3*(count-1))
        self.i, self.j = i[keep], j[keep]
        radius = np.maximum(model.pad_radii[:-1], np.linalg.norm(model.half_extents[:-1, :2], axis=1))
        radii = np.repeat(np.r_[radius, max(radius.mean(), model.pad_radii[-1])], 3)
        i, j = self.i, self.j
        self.margin = radii[i]+radii[j]
        self.long_pairs = j//3 < count-1
        # Do not double-count a working pad as a solid capsule end. Its
        # actual surface is measured separately. Other fingers keep their
        # full envelope, including while the thumb is inside the fist.
        end = np.maximum(0., 1.-model.pad_radii/np.linalg.norm(model.pad_offsets, axis=1))
        thumb = j == 3*count-1
        self.opposed = (i % 3 == 2) & thumb
        self.thumb_end = np.where(thumb, end[-1], 1.)
        if model.surfaces is None:
            self.free_end = self.thumb_end
            self.wrap_end = np.where((i % 3 == 2) & (j//3 == count-1), end[i//3], 1.)
        else:
            self.free_end = np.where(self.opposed, end[-1], 1.)
            self.wrap_end = np.where(self.opposed, end[i//3], 1.)

        self.boxes = model.palm_boxes
        if self.boxes is not None:
            centres, rotations, sizes = self.boxes
            self.nbox = len(centres)
            self.frame = np.tile(rotations, (count+2, 1, 1))
            self.centres = np.tile(centres, (count+2, 1))
            self.extents = np.tile(sizes, (count+2, 1))
            self.rows = np.arange(count+2)*self.nbox
            # Include the middle and the end of the thumb's proximal
            # phalanx. Leave the same 20% reserve as for contact travel.
            self.radii = 1.2*np.r_[model.pad_radii, np.repeat(model.pad_radii[-1], 2)]

    def palm(self, state):
        bones, pads, _, _, jb, jp = state[:6]
        p = np.vstack((pads, bones[-1, 1:3].mean(0), bones[-1, 2]))
        jac = np.concatenate((jp, jb[-1, 1:3].mean(0, keepdims=True), jb[-1, 2:3]))
        offset = p.repeat(self.nbox, axis=0)-self.centres
        gap, normal = _box_gap(offset, self.frame, 0., self.extents)
        nearest = self.rows+gap.reshape(len(p), -1).argmin(1)
        loss = gap[nearest]-self.radii
        return np.minimum(0., loss), _projection(normal[nearest], jac)*(loss < 0.)[:, None]

    def _contacts(self, fk, wrap=False, outside=False, planes=None):
        x = np.concatenate([fk[0], fk[1][:, None]], axis=1)
        start = x[:, :-1].reshape(-1, 3)
        edge = x[:, 1:].reshape(-1, 3)-start
        i, j = self.i, self.j
        trim_i = self.wrap_end if wrap else 1.
        trim_j = self.thumb_end if outside else self.free_end
        # Closest points on two finite segment axes, including parallel links.
        u, v, r = edge[i], edge[j], start[i]-start[j]
        uu, uv, vv = _dot(u, u), _dot(u, v), _dot(v, v)
        du, dv = _dot(u, r), _dot(v, r)
        s = np.clip((uv*dv-vv*du)/np.maximum(uu*vv-uv**2, 1.e-15), 0., trim_i)
        t = np.clip((uv*s+dv)/vv, 0., trim_j)
        s = np.clip((uv*t-du)/uu, 0., trim_i)
        length, normal = _normalize(r+s[:, None]*u-t[:, None]*v)
        if planes is not None:
            # Use the facing ends of each segment on the measured separating
            # axis. Endpoints could otherwise be clear after crossing a neighbour.
            mask, axis = planes
            normal[mask] = axis
            s[mask] = _dot(axis, u[mask]) < 0.
            t[mask] = _dot(axis, v[mask]) > 0.
            length[mask] = _dot(axis, (r+s[:, None]*u-t[:, None]*v)[mask])
        return length, normal, s, t

    def separating_planes(self, fk, releasing):
        # Retain the local ordering within one mean segment radius. Distant
        # digits remain free to rotate and move sideways. While moving
        # the thumb away from a finger keep its full pad on the same side
        # until it is clear of that digit.
        length, normal, _, _ = self._contacts(fk)
        keep = self.long_pairs | (self.opposed & releasing[self.i//3])
        close = keep & (length < 1.5*self.margin)
        return close, normal[close]

    def evaluate(self, fk, wrap=False, outside=False, planes=None):
        i, j = self.i, self.j
        length, normal, s, t = self._contacts(fk, wrap, outside, planes)
        jac = np.concatenate([fk[4], fk[5][:, None]], axis=1)
        js = jac[:, :-1].reshape(-1, 3, jac.shape[-1])
        je = jac[:, 1:].reshape(js.shape)-js
        diff = length-self.margin
        change = js[i]+s[:, None, None]*je[i]-js[j]-t[:, None, None]*je[j]
        return np.minimum(0., diff), _projection(normal, change)*(diff < 0.)[:, None]


class _Patch(NamedTuple):
    digit: int            # Anatomical finger at contact onset.
    source: int           # Current raw HaMeR chain.
    pixel: Optional[int]  # Supporting colour landmark, if observed.
    offsets: np.ndarray   # Projected fingertips relative to the thumb, in metres.
    observed: float       # Last direct support. Missing depth cannot renew this.


class _View(NamedTuple):
    """Same-frame wrist-local chains, camera depths and pair measurements."""
    hand: np.ndarray
    colour: np.ndarray
    primary_z: np.ndarray
    colour_z: np.ndarray
    distal: np.ndarray
    measured: np.ndarray
    bounds: np.ndarray
    named: np.ndarray
    slit: np.ndarray
    pad_pair: Optional[int] = None  # Index in the robot's long-finger channels.


class _Fold(NamedTuple):
    """Shared curl and thumb location observed in two palm-aligned poses."""
    bend: Optional[np.ndarray]
    thumb: np.ndarray
    inside: Optional[bool]  # None when the observations disagree on which side.
    supported: bool
    gaps: np.ndarray


class _Closure(NamedTuple):
    """Move around the inner part of the grasp before trying to make contact."""
    movable: np.ndarray
    centre: Optional[np.ndarray] = None
    inside: bool = False
    gaps: Optional[np.ndarray] = None


def _tracking_increment(error, limit, dt):
    # Integrate small, persistent servo deflections, not the distance in transit.
    return dt/(dt+.1)*np.exp(-.5*(error/limit)**2)*error


def _braking_gap(actual, target, span):
    """Leave the same approach reserve at a pad and at a phalanx."""
    return .20*np.clip(actual-target, 0., span)


def segment_duration(start, rate, goal, measured, measured_rate, rated, dt):
    """Time a replacement waypoint from both reference and joint feedback.

    At rest leave half the rate for servo transients. Use momentum only
    when the reference and the joint agree on the direction of travel.
    All axes finish together. Lag cannot request more than the rated rate.
    """
    direction = np.sign(goal-start)
    carried = np.minimum(direction*rate, direction*measured_rate)
    cruise = .5*rated
    limit = cruise+.5*np.clip(carried, -cruise, cruise)
    # A small positive rate does not justify catching up at full speed.
    # Only credit motion shared by the measured joint and the active ramp.
    feedback_limit = np.minimum(rated, limit + np.maximum(carried, 0.))
    return max(dt, np.max(np.abs(goal-start)/limit), np.max(np.abs(goal-measured)/feedback_limit))


class ContinuousHand:
    def __init__(self, model, open_q, reference, observation, housing_guard=None, *, contact_travel=0.):
        if not isinstance(model, SurfaceModel):
            model = SurfaceModel.allegro(model.urdf, model.names)
        self.model = model
        self.housing_guard = housing_guard
        self.open_q = np.asarray(open_q, dtype=float).copy()
        if (self.open_q.shape != (model.n,) or not np.isfinite(self.open_q).all()
                or np.any(self.open_q < model.lower) or np.any(self.open_q > model.upper)):
            raise ValueError("机器人张手标定角无效")
        self.cover = FingerClearance(model)
        self.hist = deque(maxlen=5)
        self.last_time = self.feedback = None
        self.seating = None
        self.patch = None
        self.fold_time = -np.inf
        self.held = None  # "inside" or "outside" until the enclosing surface is clear.
        self.grasp = None
        self.uses_rgbd = "rgbd_fingers" in observation
        self.uses_mesh = "distal_surface_gaps_m" in observation
        self.status = "continuous_rgbd" if self.uses_rgbd else (
            "continuous_surface" if self.uses_mesh else "continuous_landmarks")
        if self.uses_rgbd:
            rgb_reference, opening, _, known, _ = self._rgbd(observation)
            if not self.uses_mesh:
                reference = rgb_reference
            if not known.all():
                raise ValueError("张手标定时需要看清所有参与映射的手指")
        else:
            opening = self._legacy_opening(reference, observation)
        if not np.isfinite(opening).all() or (opening < 1.e-5).any():
            raise ValueError("标定时拇指与长指须分开")
        self.basis = palm_basis(reference)
        self.palm = PalmRegistration(reference)
        self.robot_axes = model.palm_axes()
        ref = (reference @ self.basis) @ self.robot_axes
        fk = model.forward(self.open_q)
        bones, pads = fk[:2]
        self.rest = np.diff(np.concatenate([bones, pads[:, None]], axis=1), axis=1)
        self.neutral = ref[model.human]
        self.human_bones = unit(np.diff(self.neutral, axis=1))
        self.align = direction_alignment(self.human_bones, unit(self.rest))
        self.lengths = np.linalg.norm(self.rest, axis=2)
        self.band = np.linalg.norm(ref[model.tips]-ref[model.tips-1], axis=1)/2.
        self.open_span = np.linalg.norm(pads[-1]-pads[:-1], axis=1)
        self.radii = model.pad_radii[-1]+model.pad_radii[:-1]
        self.open_gap = distances(model, fk[:4])[0]
        if (self.open_gap <= 0.).any():
            raise ValueError("机器人的标定手形未张开")
        roots = (reference @ self.basis)[model.human[:-1, 0]]
        base = bones[:-1, 0] @ self.robot_axes.T
        self.fold_root = base.mean(axis=0)
        self.thumb_base = bones[-1, 0].copy()
        scale = self.lengths[:-1, 0].mean()/np.linalg.norm(
            reference[model.human[:-1, 1]]-reference[model.human[:-1, 0]], axis=1).mean()
        self.fold_scale = np.array([scale, np.ptp(base[:, 1])/max(np.ptp(roots[:, 1]), 1.e-6), scale])
        self.start = opening.copy()
        self.last = opening.copy()
        self.gap_scale = self.open_gap/opening
        self.bias = np.zeros(len(opening))
        self.limit = .2*np.minimum(model.pad_radii[-1], model.pad_radii[:-1])
        if not 0. <= contact_travel <= self.limit.min():
            raise ValueError("接触补偿超出指腹可补偿范围")
        self.contact_travel = contact_travel
        self.rounding = model.pad_radii[model.owner]
        self.levers = np.maximum(np.linalg.norm(fk[5], axis=1).max(0), self.rounding)
        self.thumb_ip = model.indices[-1, -1]
        self.thumb_lever = self.lengths[-1].sum()
        self.palm_weight = self.thumb_lever/self.limit.min()
        self.thumb_gradient = np.eye(model.n)[self.thumb_ip]*self.thumb_lever
        self.start_flexion = _hinge_angle(self.human_bones)
        self.articulation = None  # active pairs, initial bends, peak share
        self.depth_conflict = None  # digit, first inconsistent sample
        self.regularizers = np.vstack((np.diag(self.levers), np.diag(self.rounding)))

    def _pairs(self, value, *, missing=False):
        x = np.asarray(value, dtype=float)
        if (x.shape not in ((3,), (4,)) or len(x) <= self.model.ids.max() or
                np.isinf(x).any() or (not missing and np.isnan(x).any()) or (x[np.isfinite(x)] < 0.).any()):
            raise ValueError("指端表面间隙无效")
        return x[self.model.ids]

    def _legacy_opening(self, points, observation):
        if self.uses_mesh:
            return self._pairs(observation.get("distal_surface_gaps_m"))
        tips = points[self.model.tips]
        return np.linalg.norm(tips[:-1]-tips[-1], axis=1)

    def _rgbd(self, observation):
        data = observation.get("rgbd_fingers")
        if not isinstance(data, dict):
            raise ValueError("等待同帧彩色指节与深度")
        points = np.asarray(data.get("points"), dtype=float)
        if points.shape != (21, 3) or not np.isfinite(points).all():
            raise ValueError("无效的彩色深度手形")
        gaps = self._pairs(data.get("gaps_m"), missing=True)
        known = np.asarray(data.get("traceable"))
        count = len(data["gaps_m"])
        if known.shape != (count,) or known.dtype != bool:
            raise ValueError("缺少手指身份观测")
        slit = np.asarray(data.get("visible_slit", np.zeros(count, dtype=bool)))
        if slit.shape != (count,) or slit.dtype != bool:
            raise ValueError("无效的可见指缝观测")
        if "bounds_m" in data:
            bounds = np.asarray(data["bounds_m"], dtype=float)
            if bounds.shape != (count, 2):
                raise ValueError("指端间隙范围维度无效")
            bounds = bounds[self.model.ids]
        else:
            bounds = np.column_stack((gaps, gaps))
        lo, hi = bounds.T
        observed = np.isfinite(gaps)
        finite = np.isfinite(hi)
        if (not np.isfinite(lo).all() or np.isinf(hi).any() or (lo < 0.).any() or
                (hi[finite] < lo[finite]).any() or (observed & ~finite).any() or
                (gaps[observed] < lo[observed]).any() or (gaps[observed] > hi[observed]).any()):
            raise ValueError("指端间隙范围无效")
        if np.any(slit[self.model.ids] & ~(lo > 0.)):
            raise ValueError("可见指缝缺少正开口")
        return points, gaps, bounds, known[self.model.ids], slit[self.model.ids]

    def _fold(self, pairs, depth, known, distal):
        """Infer the order of enclosure before the thumb can disappear."""
        if len(known) < 2:
            return None
        long, thumb = pairs[:, :-1], pairs[:, -1]
        base, pip, end = long[0, :, 0], long[:, :, 1], long[:, :, 3]
        reach = end[..., 2]-base[:, 2]
        curled = (np.all(end[..., 2] < pip[..., 2]) and np.all(np.median(reach, axis=1) < 0.)
                  and np.all(pip[..., 0] > base[:, 0]))

        # Observe a thumb crossing the palm while the long fingers are clear.
        # The proximal phalanges bound the space that the fist can enclose.
        row, centre = base.mean(0), _centre(thumb)
        across = np.all((centre[:, 1] >= base[:, 1].min()) & (centre[:, 1] <= base[:, 1].max()))
        length = np.linalg.norm(pip[0]-base, axis=1).mean()
        pocket = (across and np.all(centre[:, 2] <= row[2]+self.band[-1])
                  and np.all(centre[:, 0] < row[0]+length+self.band[-1]))
        span = self.band[:-1]+self.band[-1]
        tucked = pocket and np.all(distal > span)
        prior = self.grasp
        enclosing = prior is not None and prior.inside and (pocket or np.any(reach < span))
        if not (curled or tucked or enclosing):
            return None
        if not known.all() and not enclosing and (depth.shape != (21,) or
                not np.all(np.isfinite(depth[self.model.human[:-1, 2:]]).any(axis=1))):
            return None

        apex = np.median(long[:, :, 1:3, 0].max(axis=2), axis=1)
        behind = centre[:, 0] < apex
        visible_inside = across and np.all(behind)
        inside = tucked or enclosing or visible_inside
        if not inside and across and np.any(behind):
            inside = None
        supported = (tucked or enclosing or known.any() or
                     (np.linalg.norm(centre[0]-centre[1]) < 2.*self.band[-1] and np.isfinite(depth[4])))
        same = prior is not None and prior.inside == inside
        # Preserve the ordering through occlusion, updating the thumb position
        # as soon as both poses show it behind the knuckles again.
        centres = self.fold_root+(thumb[:, 3]-row)*self.fold_scale
        if tucked:
            target = self.fold_root+(centre.mean(0)-row)*self.fold_scale
        elif enclosing and not visible_inside:
            target = prior.thumb.copy()
        elif same:
            target = np.clip(prior.thumb, centres.min(axis=0), centres.max(axis=0))
        else:
            target = centres.mean(axis=0)
        if inside:
            target[2] = min(target[2], self.fold_root[2]-self.radii.mean())
            target[0] = min(target[0], self.fold_root[0]+self.lengths[:-1, 0].mean()-self.radii.mean())
        elif inside is not None:
            distal = np.maximum(distal-.5*np.linalg.norm(centre[0]-centre[1]), 0.)

        # Thumb entry alone must never command a fist.
        bend = None
        if curled:
            seg = np.diff(long, axis=2)
            angles = np.unwrap(np.arctan2(seg[..., 0], seg[..., 2]), axis=2)
            bends = np.median(angles, axis=1)
            if same and prior.bend is not None:
                evidence = bends if known.all() and self.held is None else angles.reshape(-1, 3)
                bend = np.clip(prior.bend, evidence.min(axis=0), evidence.max(axis=0))
            else:
                bend = bends.min(axis=0)
        return _Fold(bend, target, inside, supported, distal)

    def _associate(self, view, xy, uv, half, thumb, source, prior):
        """Match the two displaced tips, never the wrist or the finger roots."""
        ids, tips = self.model.ids, LONG_TIPS
        if source not in ids:
            return view, xy, uv, source

        def exchange(a, b, reach):
            crossed = np.linalg.norm(a-b[::-1], axis=1)
            straight = np.linalg.norm(a-b, axis=1)
            return np.all(crossed < reach) and np.sum(crossed**2) < np.sum(straight**2)

        def order(a, b):
            points = np.arange(21)
            ends = tips[[a, b], None]+np.arange(-2, 1)
            points[ends] = ends[::-1]
            channels = np.arange(len(ids))
            pair = np.flatnonzero((ids == a) | (ids == b))
            channels[pair] = pair[::-1]
            return points, channels

        # Keep the anatomical finger through a continuous opposition.
        k = source
        if prior is not None and prior.digit != source and prior.digit in ids:
            pair = [prior.source, source]
            if source == prior.source or exchange(prior.offsets[pair], xy[tips[pair]], half[pair]+thumb):
                k = prior.digit
                p, q = order(k, source)
                view = view._replace(hand=view.hand[p], primary_z=view.primary_z[p],
                                     distal=view.distal[q])
                xy = xy[p]

        # The colour labels may exchange earlier or later. Move the depth,
        # interval and visible slit with their own observed image chain.
        j = np.linalg.norm(uv[tips]-uv[4], axis=1).argmin()
        if j in ids and j != k:
            pair = [k, j]
            a = xy[tips[pair]]
            b = uv[tips[pair]]-uv[4]
            matched = (np.any(view.named & (ids == j))
                       and np.all(np.linalg.norm(a-b, axis=1) > half[pair])
                       and exchange(a, b, half[pair]))
            if (source != k and j == source) or matched:
                p, q = order(k, j)
                uv = uv[p]
                view = view._replace(colour=view.colour[p], colour_z=view.colour_z[p],
                                     measured=view.measured[q], bounds=view.bounds[q],
                                     named=view.named[q], slit=view.slit[q])
        return view, xy, uv, k

    def _overlap(self, view, observation, stamp):
        """Locate one opposing pair, including competition from the little finger."""
        prior, self.patch = self.patch, None
        ids = self.model.ids
        empty = np.zeros(len(ids), dtype=bool)
        xy = np.asarray(observation.get("primary_image_landmarks_px"), dtype=float)
        uv = np.asarray(observation.get("image_landmarks_px"), dtype=float)
        if (xy.shape != (21, 2) or uv.shape != xy.shape or view.colour_z.shape != (21,)
                or view.primary_z.shape != (21,) or not np.isfinite([xy, uv]).all()):
            return view, empty, empty, empty

        human = view.hand
        tips = LONG_TIPS
        half = .5*np.linalg.norm(human[tips]-human[tips-1], axis=1)
        thumb = .5*np.linalg.norm(human[4]-human[3])
        span = half+thumb
        distance = np.linalg.norm(human[tips]-human[4], axis=1)
        within = np.flatnonzero(distance < span)
        unique = len(within) == 1
        if not unique and prior is None:
            return view, empty, empty, empty
        source = within[0] if unique else distance.argmin()
        # Weak-perspective scale from the whole hand stays usable edge-on.
        design = human-human.mean(axis=0)
        projection = np.linalg.lstsq(design, xy-xy.mean(axis=0), rcond=None)[0]
        scale = np.linalg.norm(projection)/np.sqrt(2.)
        if scale <= 0.:
            return view, empty, empty, empty
        xy, uv = (xy-xy[4])/scale, (uv-xy[4])/scale
        offsets = xy[tips]
        k = source
        if unique and np.linalg.norm(offsets[source]) < span[source]:
            view, xy, uv, k = self._associate(view, xy, uv, half, thumb, source, prior)
        f = tips[k]
        j = tips[np.linalg.norm(uv[tips]-uv[4], axis=1).argmin()]
        extent = np.linalg.norm([xy[f], uv[j]-uv[4], uv[4], xy[f]-uv[j]], axis=1)
        primary, depth = view.primary_z, view.colour_z
        width = span[source]
        near = shared = empty
        # An oblique pinch can put the thumb centre behind the midpoint
        # while the two pads still overlap. Use the same anatomical pair
        # as the image association, including competition from the little finger.
        if unique and k in ids:
            channel = np.flatnonzero(ids == k)[0]
            joint, end = view.hand[f-1:f+1]
            axis = end-joint
            pad = _centre(view.hand[1:5])
            # The proximal quarter is next to the hinge. Let an intentional
            # thumb-to-joint contact there use the shaft instead of the pad.
            forward = (pad-joint) @ axis > .25*(axis @ axis)
            if (forward and np.linalg.norm(pad-_centre(view.hand[f-3:f+1])) < width
                    and view.distal[channel] < self.band[channel]):
                view = view._replace(pad_pair=channel)

        # A distant colour reading on a neighbouring finger does not
        # constrain the candidate. Preserve a visible slit and measured
        # positive gaps within this pair's footprint.
        error = np.linalg.norm(xy[f]-uv[f])
        lost = np.isnan(view.measured) & (~view.named | (error > width)
                                          | (np.isnan(view.bounds[:, 1]) & (error > thumb)))
        if error > width and np.min(np.linalg.norm(xy[tips[tips != f]]-uv[f], axis=1)) < thumb:
            lost |= np.nan_to_num(view.measured) > width
        candidate = (ids == k) & ~view.slit & lost
        if candidate.any() and not np.any(view.measured == 0.):
            # Separate distal joints and agreement at the thumb must
            # corroborate the primary tip. One skin return is insufficient.
            supported = (extent[2] < thumb and np.linalg.norm(xy[3]-xy[f-1]) > width
                         and abs(primary[3]-primary[f-1]) < thumb)
            separation = np.hypot(extent[0], primary[4]-primary[f])
            seen = unique and abs(primary[4]-depth[4]) < thumb and separation < thumb
            partial = (prior is not None and prior.digit == k and prior.observed >= self.hist[0][0]
                       and len(within) <= 1 and extent[0] < width and not np.isfinite(separation))
            if supported and (seen or partial):
                # Retain an image identity only if it actually saw this patch.
                witness = j if extent[1] < thumb and extent[3] < width else None
                self.patch = _Patch(k, source, witness, offsets, stamp if seen else prior.observed)
                return view, empty, empty, candidate

        if extent.max() >= width:
            other = np.flatnonzero(np.linalg.norm(view.colour[tips]-view.colour[4], axis=1) < span)
            collapsed = np.linalg.norm(view.colour[4]-view.colour[3]) < self.band[-1]
            supported = (collapsed and extent[2] >= width and distance[source] < thumb
                         and np.hypot(extent[0], primary[4]-primary[f]) < thumb)
            if unique and (np.array_equal(other, [k]) or supported):
                near = ids == k
        else:
            end = np.array([primary[4]-primary[f], depth[4]-depth[j]])
            if np.isfinite(end).any():
                together = np.nanmin(np.abs(end)) < thumb
            else:
                joint = np.array([primary[3]-primary[f-1], depth[3]-depth[j-1]])
                together = np.isfinite(joint).all() and np.max(np.abs(joint)) < half[source]
            if together and prior is not None and prior.pixel == j and extent[1] < thumb:
                k = prior.digit
                shared = near = ids == k
            elif unique:
                near = ids == k
                if together and extent.max() < thumb:
                    shared = near
        if shared.any():
            self.patch = _Patch(k, source, j, offsets, stamp)
        return view, near, shared, empty

    def _aperture(self, view, observation, near, shared, depth_contact, stamp):
        human, photo, distal = view.hand, view.colour, view.distal
        measured, bounds, labelled, slit = view.measured, view.bounds, view.named, view.slit
        lo, upper = bounds.T
        hi = np.where(np.isnan(upper), np.inf, upper)
        tips = self.model.tips
        a = human[tips[:-1]]-human[tips[-1]]
        b = photo[tips[:-1]]-photo[tips[-1]]

        # One physical patch can change label in a side view. Do not also
        # assign its zero to a second digit in the same image.
        reassigned = self.patch is not None and self.patch.pixel != 8+4*self.patch.digit
        if reassigned and np.any(shared & ~labelled & (lo == 0.)):
            contested = (tips[:-1] == self.patch.pixel) & (measured == 0.)
            hi[contested], measured[contested] = np.inf, np.nan

        # Positive depths on an overlapping silhouette can be different
        # returns from one pad. Only reinterpret that estimate if the image
        # was checked for a slit and both reconstructed tips are very close.
        close = np.maximum(np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1))
        merged = (("visible_slit" in observation["rgbd_fingers"])
                  & (close < np.maximum(self.band[:-1], self.band[-1])) & (distal < .5*self.band[:-1]))
        # A range on a different image chain cannot constrain this pair.
        alias = shared & reassigned & np.isnan(measured)
        recovered = near & ~slit & (~np.isfinite(hi) | alias)
        contact = depth_contact | (near & merged & ~slit) | (recovered & shared & (alias | (lo == 0.)))
        labelled = labelled | recovered | contact
        estimated = np.where(contact, 0., np.maximum(lo, distal))
        lo = np.where(contact, 0., lo)
        hi = np.where(recovered | contact, estimated, hi)
        measured = np.where(recovered | contact, estimated, measured)
        if not np.any((shared | depth_contact) & (measured == 0.)):
            self.patch = None

        # Incompatible depth projections give a range, except where a
        # visible air gap directly establishes a positive lower bound.
        span = np.linalg.norm(human[tips[:-1]]-human[tips[:-1]-1], axis=1)
        conflict = ((_dot(a, b) < 0.) & (np.linalg.norm(a-b, axis=1) > span)
                    & labelled & ~slit & (lo > distal) & np.isfinite(hi))
        lo = np.where(conflict, distal, lo)

        # Two sampled depths or two projected tip vectors may disagree
        # on a shared silhouette. While a previously closed pair remains
        # opposed, use the existing short conflict window for either case.
        prior, self.depth_conflict = self.depth_conflict, None
        k = near.argmax() if near.any() else view.pad_pair
        if (k is not None and self.hist and not slit[k] and self.last[k] == 0.
                and "visible_slit" in observation["rgbd_fingers"]):
            digit, thumb = tips[k], tips[-1]
            p = view.primary_z[digit]-view.primary_z[thumb]
            c = view.colour_z[digit]-view.colour_z[thumb]
            radius = self.band[k]
            layers = abs(p) < radius <= abs(c) and abs(p-c) > measured[k]
            shifted = (distal[k] == 0. and np.linalg.norm(a[k]) < radius
                       and np.linalg.norm(a[k]-b[k]) > radius)
            ambiguous = (near[k] and labelled[k] and lo[k] > 0. and distal[k] < radius
                         and close[k] < radius+self.band[-1] and (layers or shifted))
            lost = (view.pad_pair == k and not np.isfinite(hi[k]) and lo[k] == distal[k] == 0.
                    and self.articulation is not None and self.articulation[0][k]
                    and not np.any(measured == 0.))
            if ambiguous or lost:
                start = prior[1] if prior is not None and prior[0] == k else stamp
                self.depth_conflict = k, start
                lo[k] = 0.
                # Missing data cannot renew this window or start a pinch.
                if start >= self.hist[0][0]:
                    conflict[k] = True
                    if lost:
                        hi[k], labelled[k] = 0., True
        return np.where(conflict, np.nan, measured), lo, hi, labelled

    def _inputs(self, points, observation, stamp):
        model = self.model
        fold = None
        if self.uses_rgbd:
            while self.hist and stamp-self.hist[0][0] > .20:
                self.hist.popleft()
            human = np.asarray(points, dtype=float)
            points, aperture, bounds, known, slit = self._rgbd(observation)
            if self.uses_mesh:
                distal = self._pairs(observation.get("distal_surface_gaps_m"))
                if np.shape(human) != (21, 3) or not np.isfinite(human).all():
                    raise ValueError("指端网格与手部关节不匹配")
                if not self.hist:
                    self.patch = None
                primary = np.asarray(observation.get("primary_surface_depths_m"), dtype=float)
                depth = np.asarray(observation.get("surface_depths_m"), dtype=float)
                # Colour rays and the hand model use the same relative
                # depths. Reject the direction of a thumb segment that
                # shrank below half its calibrated length in 3D.
                thumb_resolved = np.linalg.norm(points[4]-points[3]) >= self.band[-1]
                view = _View(human, points, primary, depth, distal, aperture, bounds, known, slit)
                view, near, shared, depth_contact = self._overlap(view, observation, stamp)
                human, points, distal, slit = view.hand, view.colour, view.distal, view.slit
                primary, depth = view.primary_z, view.colour_z
                aperture, lo, hi, known = self._aperture(view, observation, near, shared, depth_contact, stamp)
                human = self.palm.register(human)[0] @ self.basis
            else:
                lo, hi = bounds.T
                hi = np.where(np.isnan(hi), np.inf, hi)
            gap = np.where(np.isfinite(aperture), aperture, np.clip(self.last, lo, hi))
            if not self.uses_mesh:
                distal = gap
        else:
            # Earlier archives have no independent pixel/depth observations.
            gap = distal = self._legacy_opening(points, observation)
            known = np.ones(gap.shape, dtype=bool)
            lo = hi = gap
        palm = self.palm.register(points)[0] @ self.basis
        facing = np.ones_like(gap)
        if self.uses_rgbd and self.uses_mesh:
            facing = _facing(human[model.human])
            if thumb_resolved:
                facing = np.where(depth_contact, facing, .5*(facing+_facing(palm[model.human])))
        posture = human if self.uses_rgbd and self.uses_mesh else palm
        x = (posture @ self.robot_axes)[model.human]
        missing = ~known | ~np.isfinite(hi)
        if self.uses_rgbd:
            self.last = gap.copy()
            poses = (human[model.human], palm[model.human]) if self.uses_mesh else None
            self.hist.append((stamp, x, gap, facing, distal, poses))
            # Measure history against the current pose per digit. Using a
            # lagged centre here rejects the leading frame of a fast bend.
            samples = np.array([v[1] for v in self.hist])
            distance = np.linalg.norm(samples-samples[-1], axis=3).max(axis=2)
            logw = -.5*(distance/self.band)**2
            weights = np.exp(logw-logw.max(axis=0))
            weights /= weights.sum(axis=0)
            x = (weights[:, :, None, None]*samples).sum(axis=0)
            # Near C, wrist registration noise also shifts the apparent tips.
            # Scale the measured change by its support in calibrated pad units.
            delta = x-self.neutral
            evidence = np.sum(delta**2, axis=2).max(axis=1)/self.band**2
            x = self.neutral-np.expm1(-.5*evidence)[:, None, None]*delta
            recent = list(self.hist)[-3:]
            gap = np.median([v[2] for v in recent], axis=0)
            gap = np.clip(gap, np.minimum(distal, lo), np.maximum(distal, hi))
            # Respect the visible slit even if the median still contains
            # the preceding contact. Other positive bounds cancel closing travel.
            gap = np.where((lo > gap) & (slit | (gap == 0.)), lo, gap)
            facing = np.median([v[3] for v in recent], axis=0)
            distal = np.median([v[4] for v in recent], axis=0)
            if self.uses_mesh:
                tracks = np.median([v[5] for v in recent], axis=0)
                if len(recent) == 1:
                    self.grasp = None
                # A first group return must cancel the old pinch immediately.
                # Start to release as soon as the current tips clearly extend.
                current = np.asarray(poses)[:, :-1]
                extended = np.median(current[:, :, 3, 2]-current[:, :, 0, 2], axis=1) >= 0.
                if not (self.held == "outside" and extended.any()):
                    entry = self.grasp is None
                    fold = self._fold(np.asarray(poses) if entry else tracks, depth, known,
                                      self.hist[-1][4] if entry else distal)
                if fold is not None:
                    self.fold_time = stamp
                elif (self.held == "outside" and self.grasp is not None
                      and self.fold_time >= self.hist[0][0]):
                    # A tip can pass its base with the last joint still curled.
                    # Bridge only a short disagreement in the existing window.
                    if np.any(np.all(current[:, :, 3, 2] < current[:, :, 1, 2], axis=1)):
                        fold = self.grasp
                self.grasp = fold
        # The mesh measures the whole distal surface when viewed obliquely.
        # Keep that distance, but select the robot contact surface by pad overlap.
        side = (facing < 0.) & (distal < self.radii) & ~missing
        if self.uses_rgbd:
            side &= ~slit
        gap = np.where(missing, lo, np.where(side, distal, gap))
        k = view.pad_pair if self.uses_rgbd and self.uses_mesh else None
        if k is not None and not missing[k] and gap[k] < self.radii[k]:
            # An observed zero upper bound still holds after choosing the
            # pad. An oblique mesh estimate must not reopen that pair.
            if side[k] and hi[k] == 0.:
                gap[k] = 0.
            side[k] = False
            if slit[k] or gap[k] == 0. or distal[k] == 0.:
                # The current pair has contact evidence or a visible slit.
                # A different digit outside the attraction span in both
                # reconstructions and the mesh can only repel the thumb.
                fingers, thumb = model.tips[:-1], model.tips[-1]
                primary_span = np.linalg.norm(view.hand[fingers]-view.hand[thumb], axis=1)
                colour_span = np.linalg.norm(view.colour[fingers]-view.colour[thumb], axis=1)
                apart = np.minimum(primary_span, colour_span)-self.band[:-1]-self.band[-1]
                missing |= ((gap < self.radii) & ~slit & (apart >= self.radii)
                            & (distal >= self.radii))
        if self.articulation is not None:
            # Opening a pinch keeps the same two pads facing each other.
            # A positive separation alone cannot establish side contact.
            side &= ~(self.articulation[0] & (gap > 0.))
        directions = unit(np.diff(x, axis=1))
        goal = (self.align @ directions[..., None])[..., 0]*self.lengths[..., None]
        thumb = _centre(x[-1])
        if self.uses_rgbd:
            # Human and robot thumbs have different basal offsets. As the
            # thumb opposes the palm, refer its pad to the MCP row instead.
            centre = self.fold_root+((thumb-x[:-1, 0].mean(0)) @ self.robot_axes.T)*self.fold_scale
            travel = np.linalg.norm(x[-1, 3]-self.neutral[-1, 3])
            amount = min(1., (travel/(2.*self.band[-1]))**2)
            goal[-1] += amount*(centre @ self.robot_axes-self.thumb_base-goal[-1].sum(0))/3.
        _, approach = _normalize(thumb-x[:-1, 2])
        # A metric aperture does not scale with the robot's open span.
        # At large separations the calibrated skeleton determines posture.
        target = gap.copy() if self.uses_rgbd else gap*self.gap_scale
        # A shared separation bound can request release as far as C.
        target[~known] = np.minimum(target[~known], self.open_gap[~known])
        # A chain with observed joints can still articulate without a
        # usable aperture. Keep the independent missing-distance mask.
        if self.uses_rgbd and self.uses_mesh:
            if depth.shape == primary.shape == (21,):
                links = model.human[:-1, 1:]
                supported = np.isfinite(depth[links]).any(1) & np.isfinite(primary[links]).any(1)
                known = known | supported
        unseen = ~np.r_[known, known.any()]
        goal[unseen] = self.rest[unseen]
        return goal, target, 1.-side, missing, known, directions, approach, fold

    def _pinch_bend(self, directions, target, tip, missing, feedback):
        """Track the bend of a pinching digit within the same IK objective."""
        prior, self.articulation = self.articulation, None
        if feedback is None or not (self.uses_mesh and self.uses_rgbd):
            return None
        # Feedback samples can alternate across tangency. The existing
        # servo travel bounds when to remember the starting pose. This
        # does not change the target, pressure or collision criterion.
        held = (target == 0.) & (feedback[0] <= self.contact_travel)
        if prior is not None:
            held |= prior[0] & (target < self.radii)
        held &= (tip != 0.) & ~missing
        if not held.any():
            return None

        angles = _relative_bends(directions)
        origin = angles if prior is None else np.where((held & prior[0])[:, None], prior[1], angles)
        # Compare link sweeps at fixed knuckle orientation. Ramp from
        # the sum of squared pad radii to the squared pair span. This
        # scale only affects posture, never the requested gap.
        sweep = 2.*self.lengths[:-1, 1:]*np.sin(.5*(angles-origin))
        radii = self.model.pad_radii
        floor = radii[:-1]**2 + radii[-1]**2
        share = np.clip((_dot(sweep, sweep)-floor)/(self.radii**2-floor), 0., 1.)
        share *= (target == 0.)
        if prior is not None:
            # Keep the same coordinate frame when the finger bends back.
            share = np.maximum(share, prior[2]*held)
        self.articulation = held, origin, share
        if not share.any():
            return None
        # Release the distance immediately. Fade posture through the opening
        # so a small positive gap does not reset the whole finger.
        return angles, (share*np.maximum(0., 1.-target/self.radii))[:, None]

    def _correction(self, feedback, target, tip, missing, dt):
        if feedback is not None and self.feedback is not None:
            cap, shell = feedback
            previous, blend = self.feedback
            error = blend*cap+(1.-blend)*shell-previous
            self.bias += _tracking_increment(error, self.limit, dt)
            self.bias = np.clip(self.bias, -self.limit, self.limit)
            self.bias *= np.exp(-.5*((target-previous)/self.radii)**2)
        self.feedback = target, tip
        closed = (target == 0.) & ~missing
        self.bias[closed | missing] = 0.
        # Do not integrate unfinished servo motion into a command beyond
        # tangency. Only a measured zero permits extra closing travel.
        self.bias = np.minimum(self.bias, target)
        # A simulated compliant servo may need finite travel at tangency. Do
        # not carry it across release or use it for a missing or positive gap.
        if feedback is None:
            return np.zeros_like(target)
        return np.where(closed, self.contact_travel, self.bias)

    def _closure(self, fold, goal, fk, measured, gaps, feedback):
        """Clear the outer layer first on release, position the inner one first on entry."""
        if self.held is None and fold is None:
            return None
        axes = self.robot_axes
        thumb = self.model.owner == self.model.chain_size-1
        span = self.radii.mean()
        reach = np.stack([(state[1][:-1]-state[0][:-1, 0]) @ axes[2] for state in (fk, measured)])
        if self.held == "outside" and (fold is None or fold.inside):
            surface = 1 if self.model.surfaces is None else 0
            if gaps[surface].min() < span or (feedback is not None and feedback[surface].min() < span):
                goal[-1] = self.rest[-1]
                return _Closure(thumb)
            self.held = None
        if self.held == "inside" and (fold is None or not fold.inside):
            if np.any(reach < self.radii):
                goal[:-1] = self.rest[:-1]
                return _Closure(~thumb)
            self.held = None
        if fold is None:
            return None
        movable = ~thumb | fold.supported
        centre = fold.thumb.copy()
        if fold.inside and self.held != "inside" and fold.supported:
            if any(np.linalg.norm(state[1][-1] @ axes.T-centre) > span for state in (fk, measured)):
                # Only open the fingers blocking entry. Leave an already clear finger at rest.
                goal[:-1] = self.rest[:-1]
                movable = np.r_[reach[0] <= self.radii, True][self.model.owner]
                return _Closure(movable, centre @ axes, True)
            self.held = "inside"

        if fold.bend is None:
            return _Closure(movable, centre @ axes, True)
        folded = np.stack((np.sin(fold.bend), np.zeros_like(fold.bend), np.cos(fold.bend)), axis=1)
        goal[:-1] = (folded @ axes)*self.lengths[:-1, :, None]
        if not fold.supported:
            return _Closure(movable)
        if fold.inside:
            ready = np.all(reach[0] < 0.)
        else:
            # Release a preceding tip pinch before its finger curls past
            # the thumb. The remaining fingers need not wait.
            if self.held is None:
                blocked = (reach[0] > 0.) & (gaps[0] < self.radii)
                if feedback is not None:
                    blocked |= (reach[1] > 0.) & (feedback[0] < self.radii)
                if blocked.any():
                    goal[-1] = self.rest[-1]
                    return _Closure(np.r_[~blocked, True][self.model.owner])
            # Only digits along the thumb's approach need to clear its
            # path. Compare both command and feedback with the intended
            # bend, using the two pad radii as for thumb-first entry.
            lateral = fk[0][:, 0] @ axes[1]
            from_low = lateral[-1] < self.fold_root[1]
            span_to_thumb = lateral[:-1]-centre[1]
            across = (span_to_thumb if from_low else -span_to_thumb) <= self.radii
            # Outside the whole row an extended thumb has no supporting
            # knuckle. If contact is observed, wait for the nearest finger
            # instead of treating the empty approach as clear.
            if not across.any():
                if fold.gaps.min() > 0.:
                    return _Closure(movable, centre @ axes)
                across[np.argmin(np.abs(span_to_thumb))] = True
            ready = np.all(reach[:, across] <= 0.)
            if ready and self.held is None:
                intended = goal[:-1].sum(axis=1)
                for state in (fk, measured):
                    delta = state[1][:-1]-state[0][:-1, 0]-intended
                    if np.any(np.linalg.norm(delta[across], axis=1) > self.radii[across]):
                        ready = False
                        break
            if not ready:
                if from_low:
                    centre[1] = min(centre[1], lateral[:-1].min()-span)
                else:
                    centre[1] = max(centre[1], lateral[:-1].max()+span)
        return _Closure(movable, centre @ axes, fold.inside, fold.gaps if ready else None)

    def _outer_contact(self, joints, gap, proximity, actual, dt):
        """The thumb follows one outer surface without pulling all fingers sideways."""
        axes = self.robot_axes
        # The enclosing thumb first meets the nearest knuckle. Reaching
        # through it for a laterally closer one stores servo error until
        # the thumb housing slips free. Keep this surface until release.
        k = self.seating[0] if self.seating is not None else np.argmin(gap if actual is None else actual)
        self.held = "outside"
        width = self.model.half_extents[k, 0]
        centre = joints[k, 2]+axes[0]*(width+self.model.pad_radii[-1]+proximity)
        pressure = 0.
        if actual is not None and proximity == 0.:
            if self.seating is not None and self.seating[0] == k:
                increment = _tracking_increment(actual[k], self.limit[k], dt)
                pressure = np.clip(self.seating[1]+increment, 0., self.contact_travel)
            self.seating = k, pressure
        else:
            self.seating = None
        radius = self.radii[k]
        strength = (self.open_gap[k]/radius)**2*(radius/(radius+max(gap[k], proximity)))**3
        return centre, k, proximity-pressure, strength

    def step(self, points, observation, previous, dt, measured=None, restart=False, source_time=None):
        model = self.model
        if not np.isfinite(dt) or dt <= 0. or (source_time is not None and not np.isfinite(source_time)):
            raise ValueError("手指时间步无效")
        stamp = source_time if source_time is not None else (self.last_time or 0.)+dt
        if restart or (self.last_time is not None and not 0. < stamp-self.last_time <= .25):
            self.hist.clear()
            self.grasp = None
            self.bias.fill(0.)
            self.seating = None
            self.feedback = None
            self.last = self.start.copy()
            self.articulation = None
        goal, target, tip, missing, known, directions, approach, fold = self._inputs(points, observation, stamp)
        self.last_time = stamp
        if fold is not None and fold.inside is None:
            self.articulation = None
            return previous.copy()
        fk = model.forward(previous, False)
        cap, shell = distances(model, fk)
        actual_fk = fk if measured is None else model.forward(measured, False)
        feedback = None if measured is None else distances(model, actual_fk)
        axes = self.robot_axes
        closing = self._closure(fold, goal, fk, actual_fk, (cap, shell), feedback)
        if closing is None:
            # An unknown digit may only retreat in response to a separating lower bound.
            free = known | ((target > 0.) & (target > cap))
            movable = np.r_[free, free.any()][model.owner]
        else:
            # In a fist there is no independent fingertip pinch objective.
            movable = closing.movable
            missing.fill(True)
            tip.fill(1.)
            target.fill(0.)
        bend = self._pinch_bend(directions, target, tip, missing, feedback)
        correction = self._correction(feedback, target, tip, missing, dt)
        travel = model.speed*dt
        if self.seating is not None:
            # The thumb is moving along a loaded knuckle. Keep the same
            # speed reserve as at rest while contact can deflect the joint.
            travel[model.owner == model.chain_size-1] *= .5
        lower = np.maximum(model.lower, previous-travel)
        upper = np.minimum(model.upper, previous+travel)
        if self.uses_rgbd:
            hinges = model.flexion_only
            lower[hinges] = np.maximum(lower[hinges], np.minimum(0., upper[hinges]))
        # A digit stationary at C must not bend to improve a neighbouring gap.
        excursion = np.sum(np.arctan2(np.linalg.norm(np.cross(self.human_bones, directions), axis=2),
                                      (self.human_bones*directions).sum(axis=2)), axis=1)
        extent = np.zeros(model.chain_size)
        np.maximum.at(extent, model.owner, np.abs(previous-self.open_q))
        budget = np.maximum(extent, excursion)[model.owner]
        lower = np.maximum(self.open_q-budget, lower)
        upper = np.minimum(self.open_q+budget, upper)
        unseen = ~np.r_[known, known.any()][model.owner]
        if closing is not None:
            unseen.fill(False)
        lower[unseen] = np.maximum(lower[unseen], np.minimum(self.open_q, previous)[unseen])
        upper[unseen] = np.minimum(upper[unseen], np.maximum(self.open_q, previous)[unseen])
        active = movable & (upper-lower > 1.e-9)
        q = np.clip(previous, lower, upper)
        q[~movable] = previous[~movable]
        if not active.any():
            return q
        r = self.radii
        prior = tip*cap+(1.-tip)*shell
        if self.uses_rgbd:
            # Leave braking distance in the last interval of an approach.
            predicted = prior+correction
            if feedback is not None:
                # Keep braking even at zero aperture. The desired waypoint
                # can reach the surface well before the actual finger.
                actual = tip*feedback[0]+(1.-tip)*feedback[1]
                predicted = np.maximum(predicted, actual)
            target = target+_braking_gap(predicted, target, r)
        transit = np.maximum(target, prior)
        # Secant slope of the reciprocal centre distance. Far targets
        # still influence the approach, fine separations have higher leverage.
        accuracy = self.open_gap**2/((r+transit)*(r+target))
        # The shared thumb cannot drive all apertures independently.
        # A pair farther away than the closest by one pad span loses
        # attraction smoothly. A one-sided bound can only repel.
        near = np.ones_like(r)
        if self.uses_rgbd:
            spread = np.maximum(target-np.min(np.where(missing, np.inf, target)), 0.)
            near = np.exp(-(target/r)**2)*np.maximum(0., 1.-(spread/r)**2)**2
            accuracy *= np.where(missing, 1., near)
        else:
            closure = max(0., np.max(1.-target/r))
            accuracy *= r/(r+closure*target)
        # Delay the shared thumb while the long phalanges cross its approach
        # path. Near the surface the gap itself remains observable even when
        # the human and robot bend by different amounts.
        joints, pads = fk[:2]
        distal = (pads[:-1]-joints[:-1, 2])-goal[:-1, -1]
        middle = (joints[:-1, 2]-joints[:-1, 1])-goal[:-1, -2]
        ready = np.exp(-.5*(_dot(distal, distal)+_dot(middle, middle))/model.pad_radii[:-1]**2)
        progress = tip+(1.-tip)*ready
        accuracy *= np.maximum(progress, np.exp(-.5*(prior/model.pad_radii[:-1])**2))
        hold = np.max((1.-progress)*~missing)
        goal[-1] = goal[-1]*(1.-hold)+self.rest[-1]*hold
        reach = r+target
        align = (near*self.open_gap/r*(r/reach)**3*(~missing)
                 * np.maximum(0., 1.-target/self.open_gap))[:, None]
        facing_weight = align*tip[:, None]*(1.-hold)
        side_weight = align*((1.-tip)*ready)[:, None]
        centre = reach[:, None]*approach
        # The same pad locus can be reached by basal opposition or by
        # folding the last joint. Its relative rotation is directly observed.
        hinge = _hinge_angle(directions)
        thumb_goal = self.open_q[self.thumb_ip]+hinge-self.start_flexion
        centre_goal = None if closing is None else closing.centre
        inside = centre_goal is not None and closing.inside
        exterior = centre_goal is not None and not inside
        wrap = inside and closing.gaps is not None
        scale = self.thumb_lever/r.mean()
        # The finger supporting a side contact should keep its bend.
        # Each long finger contributes an aperture for the same thumb,
        # so scale its squared posture cost by that number as well.
        posture = np.ones(model.chain_size)
        if exterior:
            posture[:-1] = scale
        elif closing is None:
            posture[:-1] = np.where(tip == 0., scale, 1.)
            posture[-1] = np.sqrt(len(r))
        if wrap:
            # The thumb lies across the palm. Near its base, a returning pad
            # touches the thumb shaft. Beyond its end, the roles are reversed.
            reverse = ((joints[:-1, 0]-centre_goal) @ axes[1])*((centre_goal-joints[-1, 0]) @ axes[1]) <= 0.
            approach_gap = cap if model.surfaces is not None else np.minimum(_shell(model, fk, True), shell)
            distance = closing.gaps
            if measured is not None:
                # Share one travel budget in squared norm across simultaneous contacts.
                travel_per_pad = self.contact_travel/np.sqrt(max(1, np.count_nonzero(distance == 0.)))
                actual_gap = feedback[0]
                if model.surfaces is None:
                    actual_gap = np.where(reverse, _shell(model, actual_fk, True), feedback[1])
                braking = _braking_gap(actual_gap, distance, r)
                distance = np.where(distance == 0., -travel_per_pad, distance)+braking
            touch = (self.open_gap/r)**2*(r/(r+np.maximum(approach_gap, distance)))**3
        pressing = exterior and closing.gaps is not None and closing.gaps.min() < r.min()
        if pressing:
            surface = 1 if model.surfaces is None else 0
            actual = None if feedback is None else feedback[surface]
            centre_goal, k, seat, strength = self._outer_contact(
                joints, (cap, shell)[surface], closing.gaps.min(), actual, dt)
        else:
            self.seating = None
        # A mesh represents the entire distal surface. When that exact
        # distance is already fitted below, omit the generic exclusion term.
        if model.surfaces is not None:
            if wrap:
                accuracy.fill(0.)
            elif pressing:
                accuracy[k] = 0.
        planes = None
        if self.uses_rgbd:
            planes = self.cover.separating_planes(actual_fk, (closing is None) & (target >= r))
        posture = posture[:, None]
        if bend is not None:
            bend_goal, share = bend
            # The same angular lever as the opposing normals. Trade the
            # two absolute directions for relative bends in this one solve.
            bend_weight = share*facing_weight*reach[:, None]
            posture = np.repeat(posture, 3, axis=1)
            posture[:-1, 1:] *= 1.-share
        cached = None

        def evaluate(x):
            nonlocal cached
            if cached is not None and np.array_equal(x, cached[0]):
                return cached[1:]
            q[active] = x
            state = model.forward(q)
            bones, pad, _, normal, jb, jp, _, jn = state
            pad_gap, body_gap, jc, js = distances(model, state)
            err = tip*pad_gap+(1.-tip)*body_gap+correction-target
            weight = np.where(missing & (err >= 0.), 0., accuracy)
            derivative = tip[:, None]*jc+(1.-tip[:, None])*js
            segments = np.diff(np.concatenate([bones, pad[:, None]], axis=1), axis=1)
            jshape = np.diff(np.concatenate([jb, jp[:, None]], axis=1), axis=1)
            shape = (segments-goal)*posture[..., None]
            if bend is not None:
                angles, jangles = _relative_bends(segments, jshape)
            jshape *= posture[..., None, None]
            sep = pad[-1]-pad[:-1]
            jsep = jp[-1]-jp[:-1]
            # Oppose the working faces at a fingertip approach.
            finger = sep-reach[:, None]*normal[:-1]
            thumb = sep+reach[:, None]*normal[-1]
            jf = jsep-reach[:, None, None]*jn[:-1]
            jt = jsep+reach[:, None, None]*jn[-1]
            side_error = pad[-1]-bones[:-1, 2]-centre
            side_jac = jp[-1]-jb[:-1, 2]
            clearance, slope = self.cover.evaluate(state, wrap, exterior, planes)
            # The measured shell gap is the minimum over the whole distal
            # surface. Its fingertip must not be closer than this minimum.
            excluded = (1.-tip)*accuracy*(pad_gap < target)
            residual = [weight*err, shape.ravel(), (facing_weight*finger).ravel(),
                        (facing_weight*thumb).ravel(), self.levers*(q-previous),
                        self.rounding*(q-self.open_q), 25.*clearance, (side_weight*side_error).ravel(),
                        excluded*(pad_gap-target)]
            jacobian = [weight[:, None]*derivative, jshape.reshape(-1, model.n),
                        (facing_weight[..., None]*jf).reshape(-1, model.n),
                        (facing_weight[..., None]*jt).reshape(-1, model.n), self.regularizers, 25.*slope,
                        (side_weight[..., None]*side_jac).reshape(-1, model.n),
                        excluded[:, None]*jc]
            if bend is not None:
                residual.append((bend_weight*(angles-bend_goal)).ravel())
                jacobian.append((bend_weight[..., None]*jangles).reshape(-1, model.n))
            if model.solids is not None:
                # Pad travel is reserved for intended surfaces. Never spend
                # it by driving one rigid distal housing through another.
                centres = bones[:, 2]+(state[2] @ model.body_offsets[..., None])[..., 0]
                solid, change = _convex_gap(model.solids, centres, state)
                residual.append(self.palm_weight*np.minimum(0., solid-self.limit))
                jacobian.append(self.palm_weight*(solid < self.limit)[:, None]*change)
            if self.cover.boxes is not None:
                avoid, change = self.cover.palm(state)
                residual.append(self.palm_weight*avoid)
                jacobian.append(self.palm_weight*change)
            if pressing:
                face, jac = (body_gap, js) if model.surfaces is None else (pad_gap, jc)
                residual.append(np.array([strength*(face[k]-seat)]))
                jacobian.append(strength*jac[k:k+1])
            if wrap:
                if model.surfaces is not None:
                    g, gradient = pad_gap, jc
                else:
                    other, jo = _shell(model, state, True)
                    g = np.where(reverse, other, body_gap)
                    gradient = np.where(reverse[:, None], jo, js)
                # Keep the returning fingers outside the thumb, away from its joint.
                rim = model.pad_radii[:-1]+np.min(model.half_extents[-1, :2])
                outer = (pad[:-1]-bones[-1, 2]) @ axes[0]-rim-distance
                w = scale*(outer < 0.)*reverse
                residual.append(w*outer)
                jacobian.append(w[:, None]*(axes[0] @ (jp[:-1]-jb[-1, 2])))
                residual.append(touch*(g-distance))
                jacobian.append(touch[:, None]*gradient)
            if centre_goal is not None:
                residual.append(scale*(pad[-1]-centre_goal))
                jacobian.append(scale*jp[-1])
                if inside:
                    edge = self.fold_root[0]+self.lengths[:-1, 0].mean()-model.pad_radii[-1]
                    outside = bones[-1, 2] @ axes[0]-edge
                    residual.append(np.array([scale*max(0., outside)]))
                    jacobian.append((scale*(outside > 0.)*axes[0] @ jb[-1, 2])[None, :])
            else:
                residual.append(np.array([self.thumb_lever*(q[self.thumb_ip]-thumb_goal)]))
                jacobian.append(self.thumb_gradient)
            if self.housing_guard is not None:
                val, slope = self.housing_guard.housing_residual(q)
                residual.append(np.array([val*20.]))
                jacobian.append(slope[None, :]*20.)
            cached = x.copy(), np.concatenate(residual), np.vstack(jacobian)[:, active]
            return cached[1:]

        result = least_squares(lambda x: evaluate(x)[0], q[active], jac=lambda x: evaluate(x)[1],
                               bounds=(lower[active], upper[active]), max_nfev=16, gtol=1.e-9)
        q[active] = result.x
        return q

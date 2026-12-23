"""One palm-local IK problem for the free hand. Lengths are in metres."""
from typing import NamedTuple, Optional

import numpy as np
from scipy.optimize import least_squares

from intent import HumanIntent, _centre, _dot, _normalize
from retarget import direction_alignment, unit


def _projection(normal, jacobian):
    return np.einsum("fi,fij->fj", normal, jacobian)


def _open_shape_residual(sep, jsep, formation):
    """Match the opening at the thumb and the direction of the opposite edge."""
    a, b, desired, angular_lever = formation
    length, ray = _normalize(sep)
    cosine = _dot(ray[a], ray[b])
    distance, edge = _normalize(sep[a]-sep[b])
    opening = 1.-cosine
    error = angular_lever[:, None]*(opening[:, None]*edge-desired)
    # d(v/|v|)/dv = (I - u u^T)/|v|. The angular part
    # has no radial component. The edge contributes only
    # its direction, so no second absolute length is fitted.
    da = ray[b]-cosine[:, None]*ray[a]
    db = ray[a]-cosine[:, None]*ray[b]
    lengths = np.maximum(length, 1.e-10)
    jcos = (_projection(da, jsep[a])/lengths[a, None]
            + _projection(db, jsep[b])/lengths[b, None])
    diff = jsep[a]-jsep[b]
    tangent_edge = diff-edge[..., None]*_projection(edge, diff)[:, None, :]
    slope = (opening/np.maximum(distance, 1.e-10))[:, None, None]
    jform = slope*tangent_edge-edge[..., None]*jcos[:, None, :]
    return error.ravel(), (angular_lever[:, None, None]*jform).reshape(-1, jsep.shape[-1])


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


def _stage_flexion(current, goal, axes):
    """Follow the finger's bending arc during a large pose change.

    The squared vector error drives a rotation in proportion to sin(error).
    It stalls at a half turn and reverses beyond it. Unwrap along each
    chain, then aim at most a quarter turn ahead, where that slope peaks.
    Only the long fingers' posture residual uses this intermediate direction.
    """
    local = np.stack((current, goal)) @ axes.T
    start, end = np.unwrap(np.arctan2(local[..., 0], local[..., 2]), axis=-1)
    delta = end-start
    far = np.abs(delta) > np.pi/2
    if not far.any():
        return
    angle = start[far]+np.copysign(np.pi/2, delta[far])
    target = local[1, far]
    # Rotate in the flexion plane, preserving length and lateral motion.
    radius = np.hypot(target[:, 0], target[:, 2])
    target[:, 0] = radius*np.sin(angle)
    target[:, 2] = radius*np.cos(angle)
    goal[far] = target @ axes


def _pad_directions(radii, thumb_radius, normals, axes):
    """Soft approach directions on one thumb, in anatomical finger order.

    Adjacent centres must be at least one sum of long-pad radii apart.
    Use the cosine rule on the triangle of their two centres and the
    thumb centre. The actual signed gaps still use the collision shapes.
    """
    reach = radii+thumb_radius
    a, b = reach[:-1], reach[1:]
    spacing = radii[:-1]+radii[1:]
    step = np.arccos(np.clip((a*a+b*b-spacing*spacing)/(2.*a*b), -1., 1.))
    angle = np.r_[0., np.cumsum(step)]
    angle -= angle[-1]/2.
    # Estimate the opposition axis in the palm plane perpendicular to
    # the knuckle row. Freeze the frame for this one IK step.
    lateral = axes[1]
    mid = normals[-1]-normals[:-1].mean(axis=0)
    forward = mid-lateral*(mid @ lateral)
    forward = unit(forward) if np.linalg.norm(forward) > 1.e-6 else axes[2]
    return np.sin(angle)[:, None]*lateral+np.cos(angle)[:, None]*forward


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


def _rim_normals(model, clearance):
    """Limiting normal on an equal-radius shaft with a hemispherical end."""
    if model.shafts is None or clearance <= 0.:
        return None, None
    s, r = model.shafts, model.pad_radii
    delta = model.pad_offsets-s[:, :3]
    sign = np.sign(_dot(delta, s[:, 3:6]))
    match = np.isclose(s[:, 6], r) & np.all(np.isclose(delta, (sign*s[:, 7])[:, None]*s[:, 3:6]), axis=1)

    def pair(host, guest):
        # At the boundary the other centre is R+r from the cap centre
        # and r+clearance from the rim point, which is R from the centre.
        R, other = r[host], r[guest]
        radial = ((R+other)**2-R**2-(other+clearance)**2)/(2.*R*(other+clearance))
        axial = np.sqrt(np.maximum(0., 1.-radial**2))
        return radial, np.where(match[host], sign[host], 0.), axial

    return pair(slice(None, -1), -1), pair(-1, slice(None, -1))


def _cylinder_gap(offset, frame, shafts, rim=None):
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
    if rim is not None:
        # The pure side distance has no gradient along the shaft. Extend
        # only the cap-facing rim by its tangent on the hidden side.
        co, sign, si = rim
        z = sign*height-shafts[:, 7]
        use = (sign != 0.) & (co*z < si*side)
        plane = co*side+si*z
        use &= plane < distance
        distance = np.where(use, plane, distance)
        direction = co[:, None]*radial+(si*sign)[:, None]*axis
        normal = np.where(use[:, None], direction, normal)
    return np.where(shafts[:, 6] > 0., distance, np.inf), normal


def _shell(model, fk, reverse=False, rim=None):
    """Sphere on one digit to the solid phalanx of the other, in either order."""
    bones, pads, rotations = fk[:3]
    long, thumb = slice(None, -1), slice(-1, None)
    a, b = (long, thumb) if reverse else (thumb, long)
    offset = pads[a]-bones[b, 2]
    frame = np.broadcast_to(rotations[b], (len(offset), 3, 3))
    gap, normal = _box_gap(offset, frame, model.body_offsets[b], model.half_extents[b])
    if model.shafts is not None:
        shaft, outward = _cylinder_gap(offset, frame, model.shafts[b], rim)
        use = shaft < gap
        gap[use], normal[use] = shaft[use], outward[use]
    shell = gap-model.pad_radii[a]
    if len(fk) == 4:
        return shell
    jb, jp, jw = fk[4:7]
    relative = jp[a]-jb[b, 2]-np.cross(jw[b], offset[:, :, None], axis=1)
    return shell, _projection(normal, relative)


def _convex_gap(surfaces, centres, fk, pairs=None):
    bones, _, rotations = fk[:3]
    origins = bones[:, 2]
    digits = slice(None, -1) if pairs is None else pairs
    _, direction = _normalize(centres[-1]-centres[digits])
    gap, normal, nearest = surfaces.measure(origins, rotations, direction, pairs)
    if len(fk) == 4:
        return gap
    jb, _, jw = fk[4:7]
    arm = nearest[:, 0]-origins[digits]
    thumb = nearest[:, 1]-origins[-1]
    a = jb[digits, 2]+np.cross(jw[digits], arm[:, :, None], axis=1)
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
            # Also sample the midpoint and end of the thumb segment
            # between the two distal pivots. Leave the same 20% reserve
            # as for contact travel.
            self.radii = 1.2*np.r_[model.pad_radii, np.repeat(model.pad_radii[-1], 2)]
            # Include palm clearance at the two shaft samples too. The
            # sweep guard checks the whole distal assembly, so targeting
            # the skin of the palm here could block unrelated fingers.
            self.radii += getattr(model, "pad_palm_clearance", 0.)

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


class _Closure(NamedTuple):
    """Move around the inner part of the grasp before trying to make contact."""
    movable: np.ndarray
    centre: Optional[np.ndarray] = None
    inside: bool = False
    gaps: Optional[np.ndarray] = None


def _tracking_increment(error, limit, dt):
    # Integrate small, persistent servo deflections, not the distance in transit.
    return dt/(dt+.1)*np.exp(-.5*(error/limit)**2)*error


APPROACH_FRACTION = .20


def _braking_gap(actual, target, span):
    """Leave the same approach reserve at a pad and at a phalanx."""
    return APPROACH_FRACTION*np.clip(actual-target, 0., span)


def _rigid_shortfall(error, width):
    """Positive clearance deficit and its slope, rounded over ±width.

    A steep one-sided residual at zero made the bounded solver shrink the
    step of every digit when just one housing was grazing its margin. This
    C1 upper bound never penalizes a violation less than max(error, 0).
    It uses the existing geometric tolerance, not a smaller clearance.
    """
    if width <= 0.:
        return np.maximum(error, 0.), np.greater(error, 0.)
    slope = np.minimum(1., np.maximum(0., (error+width)/(2.*width)))
    return np.maximum(error-width, 0.) + width*slope*slope, slope


def segment_duration(start, goal, measured, model, dt, horizon, *, holding=False, enclosure=None,
                     previous_sample=None, compression_cap=0.):
    """Time all motors together from both the active ramp and feedback.

    Use the unloaded drive reserve on approach and release. Leave half
    the rated speed available for landing and moving in contact.
    The sweep guard also checks each physical joint, including J1/J2.
    """
    # A pointing gesture can put the thumb against the side of a
    # curled digit while the two tip centres are still far apart.
    # Time the nearer surface in either direction. A convex distal mesh
    # already describes the entire contact surface in one measurement.
    def clearance_at(q):
        state = model.forward(q, False)
        pad, side = distances(model, state)
        if model.surfaces is not None:
            return pad, False
        gap = np.minimum(np.minimum(pad, side), _shell(model, state, True))
        return gap, gap < pad

    before, flank_start = clearance_at(measured)
    after, flank_end = clearance_at(goal)
    flank = flank_start | flank_end
    span = model.pad_radii[:-1] + model.pad_radii[-1]
    feedback = model.motors(measured)
    transit = np.abs(goal-feedback)/model.speed
    # A distant waypoint can request contact well before the hand can
    # reach it. Apply the early angular reserve only to pairs that could
    # reach that waypoint within this sweep, using both motor groups.
    travel_time = np.zeros(model.chain_size)
    np.maximum.at(travel_time, model.owner, transit)
    pair_time = np.maximum(travel_time[:-1], travel_time[-1])
    entering = ((before <= span) & (after < before) & (after <= APPROACH_FRACTION*span)
                & (pair_time <= horizon))
    # Two separated endpoints can pass closer in the middle of the
    # joint segment. In that case the endpoint distance change misses
    # the approach. Reserve the contact rate from the measured motors
    # as well as the running ramp. The whole sweep is still checked.
    edge = np.minimum(before, after)
    passing = (edge > 0.) & (edge <= span) & (pair_time <= horizon)
    if passing.any():
        mid = .5*(measured + model.joints(goal))
        halfway, _ = clearance_at(mid)
        passing &= (halfway < edge) & (halfway <= APPROACH_FRACTION*span)
    # A relief waypoint may have shortened the previous move. For a
    # loaded pair enforce the contact rate from the encoder as well.
    loaded = (((enclosure is not None) | flank) & (before <= APPROACH_FRACTION*span)
              & (after <= APPROACH_FRACTION*span))
    near = entering | passing | loaded
    fraction = np.where(np.r_[near, near.any()][model.owner] | holding, .50, .75)
    duration = max(dt, np.max(np.abs(goal-start)/(fraction*model.speed)), transit.max())
    # The pad controller uses measured joints on landing. A side
    # approach has no pad anchor. Apply that same reserve explicitly
    # from feedback when a preceding relief shortened the active ramp.
    from_feedback = passing | loaded | (entering & flank)
    if from_feedback.any():
        duration = max(duration, pair_time[from_feedback].max()/.50)
    # Time the remaining approach from the latest encoder sample. For
    # a constant deceleration a, v(d)^2 = v_touch^2 + 2*a*d. Use one
    # sweep horizon to brake from the touch speed scale to rest. This
    # bounds average approach per waypoint, not the contact impulse.
    # Only the portion within a pad span is a landing. Outside that range
    # retain the joint-limited transit time, including for an opening.
    progress = 1.
    if enclosure is None and not holding and np.all(before > span) and np.any(after < span):
        # limitHandStep clips the largest physical joint displacement to
        # max_speed * horizon. Reserve landing time for the part of this
        # command that can run, not for a discarded endpoint. Use physical
        # angles here so a tendon sum is never counted as one joint.
        end = model.joints(goal)
        reach = horizon*np.max(model.chain.speed)
        longest = np.max(np.abs(end-measured))
        if longest > reach:
            progress = reach/longest
            after, _ = clearance_at(measured + progress*(end-measured))
    clearance = np.clip([before, after], 0., span)
    rates = np.sqrt(model.touch_speed**2 + 2.*(model.touch_speed/horizon)*clearance)
    # When the path dips towards a pad, the starting slope can be
    # steeper than the net change over the segment. A different surface
    # may become closest as the fingers roll. Limit all closing surfaces
    # in that approach, using the same braking law and physical joint path.
    # An opening finger can be asked to reclose before its joints
    # reverse together. Only consider the final approach from outside
    # the existing contact allowance. Keep steady rolling unconstrained
    # by this check. With no previous encoder, assume a reversal.
    reversing = (entering & (before <= APPROACH_FRACTION*span)
                 & (before > compression_cap) & (after <= compression_cap))
    if reversing.any() and previous_sample is not None:
        reversing &= before > clearance_at(previous_sample[0])[0]
    crossing = passing | loaded | reversing
    if crossing.any():
        state = model.chain.forward(measured[model.active])
        pad, side, jp, js = distances(model.chain, state)
        delta = (model.joints(goal)-measured)[model.active]
        faces = [(pad, jp)]
        if model.surfaces is None:
            faces.extend(((side, js), _shell(model.chain, state, True)))
        for gap, slope in faces:
            close = crossing & (gap > 0.) & (gap <= span)
            if close.any():
                speed = model.touch_speed[close]
                allowed = np.sqrt(speed**2 + 2.*speed*gap[close]/horizon)
                approach = -slope[close]*delta
                # A motor still opening a finger may stop before the
                # closing motor does. Do not rely on that cancellation.
                turn = reversing[close]
                approach[turn] = np.maximum(approach[turn], 0.)
                duration = max(duration, np.max(approach.sum(axis=1)/allowed))
    landing = np.maximum(0., clearance[0]-clearance[1])
    nominal = landing / np.maximum(before-after, 1.e-9) * duration
    # The guard scales time and distance together. Convert the required
    # landing time back to the duration of the original request.
    return duration + max(0., np.max(landing / (progress*rates.mean(axis=0))-nominal))


class ContinuousHand:
    def __init__(self, model, open_q, reference, observation, housing_guard=None, *, compression_cap=0.):
        self.model = model
        self.housing_guard = housing_guard
        self.open_q = np.asarray(open_q, dtype=float).copy()
        if (self.open_q.shape != (model.n,) or not np.isfinite(self.open_q).all()
                or np.any(self.open_q < model.lower) or np.any(self.open_q > model.upper)):
            raise ValueError("机器人张手标定角无效")
        self.cover = FingerClearance(model)
        self.last_time = self.feedback = self.seating = self.held = None
        self.observer = HumanIntent(reference, observation)
        self.rows = np.r_[model.ids, len(self.observer.ids)]
        if not np.array_equal(self.observer.tips[self.rows], model.tips):
            raise ValueError("驱动角色与有效观测指对不匹配")
        self.status = "continuous_rgbd"
        basis = self.observer.basis
        opening = self.observer.start[model.ids]
        self.robot_axes = model.palm_axes()
        ref = (reference @ basis) @ self.robot_axes
        fk = model.forward(self.open_q)
        bones, pads = fk[:2]
        self.rest = np.diff(np.concatenate([bones, pads[:, None]], axis=1), axis=1)
        self.neutral = ref[model.human]
        self.human_bones = unit(np.diff(self.neutral, axis=1))
        self.align = direction_alignment(self.human_bones, unit(self.rest))
        self.lengths = np.linalg.norm(self.rest, axis=2)
        lengths = np.linalg.norm(np.diff(self.neutral[:-1], axis=1), axis=2)
        self.human_reach = lengths.sum(1)
        self.reach_scale = self.human_reach/self.observer.band[model.ids]
        self.open_spans = self.observer.neutral[model.ids, 3]-self.observer.neutral[model.ids, 0]
        self.reach = self.lengths[:-1].sum(1)
        self.long_pairs = np.triu_indices(len(model.ids), 1)
        # Only rotation about the palm normal directly spreads a straight
        # finger. Do not spend this motion allowance on curling or axial roll.
        self.spread_axes = np.abs(self.robot_axes[0] @ fk[6][:-1]).sum(axis=0)
        self.spread_axes[model.flexion_only] = 0.
        self.radii = model.pad_radii[-1]+model.pad_radii[:-1]
        self.open_gap = distances(model, fk[:4])[0]
        if (self.open_gap <= 0.).any():
            raise ValueError("机器人的标定手形未张开")
        roots = (reference @ basis)[model.human[:-1, 0]]
        base = bones[:-1, 0] @ self.robot_axes.T
        self.fold_root = base.mean(axis=0)
        self.fold_edge = self.fold_root[0]+self.lengths[:-1, 0].mean()-model.pad_radii[-1]
        self.thumb_base = bones[-1, 0].copy()
        scale = self.lengths[:-1, 0].mean()/np.linalg.norm(
            reference[model.human[:-1, 1]]-reference[model.human[:-1, 0]], axis=1).mean()
        self.fold_scale = np.array([scale, np.ptp(base[:, 1])/max(np.ptp(roots[:, 1]), 1.e-6), scale])
        self.start = opening.copy()
        self.last = opening.copy()
        self.bias = np.zeros(len(opening))
        self.limit = APPROACH_FRACTION*np.minimum(model.pad_radii[-1], model.pad_radii[:-1])
        if not 0. <= compression_cap <= self.limit.min():
            raise ValueError("接触补偿超出指腹可补偿范围")
        self.compression_cap = compression_cap
        self.long_rim, self.thumb_rim = _rim_normals(model, compression_cap)
        if model.solids is not None:
            # A box fits inside the sphere of radius half its diagonal.
            # Include the full transition width of the one-sided penalty.
            radius = np.linalg.norm(model.half_extents, axis=1)
            self.box_range2 = (radius[:-1]+radius[-1]+self.limit+compression_cap)**2
        self.rounding = model.pad_radii[model.owner]
        self.levers = np.maximum(np.linalg.norm(fk[5], axis=1).max(0), self.rounding)
        self.thumb_basis = unit(np.array([[1., 1., 1.], [1., -1., 0.], [-1., -1., 2.]]))
        self.thumb_ip = model.indices[-1, -1]
        self.thumb_lever = self.lengths[-1].sum()
        # Distinguish geometry by how it was measured, on every model.
        # A rigid mesh or housing uses the checked geometric tolerance.
        # A spherical pad estimate uses its own 20% radius allowance.
        # Overweighting a pad proxy stalls unrelated joints at the edge
        # of its inflated envelope. The independent swept check is unchanged.
        self.pad_weight = self.thumb_lever/self.limit.min()
        self.rigid_weight = self.thumb_lever/(self.compression_cap or self.limit.min())
        self.thumb_gradient = np.eye(model.n)[self.thumb_ip]*self.thumb_lever
        self.start_flexion = _hinge_angle(self.human_bones)
        self.contact_anchor = None
        self.articulation = None  # active pairs, initial bends, peak share
        self.landing = False
        self.regularizers = np.vstack((np.diag(self.levers), np.diag(self.rounding)))

    @property
    def holding_pinch(self):
        """Have the robot pads arrived, with zero aperture still requested?"""
        if self.articulation is None or self.feedback is None:
            return False
        active, _, _ = self.articulation
        requested = self.feedback[0]
        return bool(np.any(active & (requested == 0.)))

    def _inputs(self, points, observation, stamp):
        """Project measured anatomical roles to the installed chains once."""
        intent = self.observer.observe(points, observation, stamp)
        self.intent = intent
        ids = self.model.ids
        x = intent.points[self.rows] @ self.robot_axes
        target = intent.gap[ids].copy()
        tip = intent.tip[ids].astype(float)
        missing = intent.lower_only[ids].copy()
        known = intent.known[ids].copy()
        self.last = target.copy()
        self.contact_anchor = None
        if intent.anchor is not None and intent.anchor.digit in ids:
            k = int(np.flatnonzero(ids == intent.anchor.digit)[0])
            self.contact_anchor = intent.anchor._replace(digit=k)
        # Keep observed motion, but never attract the thumb to a substitute
        # if the operator selected a finger absent from this embodiment.
        closed = (intent.gap == 0.) & ~intent.lower_only
        self.unsupported = bool(closed.any() and not closed[ids].any() and intent.fold is None)
        if self.unsupported:
            missing.fill(True)
        target[~known] = np.minimum(target[~known], self.open_gap[~known])
        directions = unit(np.diff(x, axis=1))
        goal = (self.align @ directions[..., None])[..., 0]*self.lengths[..., None]
        thumb = _centre(x[-1])
        # Oppose the thumb relative to the MCP row; preserve each mounting offset.
        centre = self.fold_root+((thumb-x[:-1, 0].mean(0)) @ self.robot_axes.T)*self.fold_scale
        travel = np.linalg.norm(x[-1, 3]-self.neutral[-1, 3])
        amount = min(1., (travel/(2.*self.observer.band[-1]))**2)
        goal[-1] += amount*(centre @ self.robot_axes-self.thumb_base-goal[-1].sum(0))/3.
        _, approach = _normalize(thumb-x[:-1, 2])
        unseen = ~np.r_[known, known.any()]
        goal[unseen] = self.rest[unseen]
        fold = intent.fold
        if fold is not None:
            # Convert the human displacement to the robot MCP row. The
            # coverage decision still needs the measured thumb position.
            c = self.fold_root+fold.thumb*self.fold_scale
            if fold.inside:
                c[2] = min(c[2], self.fold_root[2]-self.radii.mean())
                c[0] = min(c[0], self.fold_root[0]+self.lengths[:-1, 0].mean()-self.radii.mean())
            fold = fold._replace(thumb=c, gaps=fold.gaps[ids])
        return goal, target, tip, missing, known, directions, approach, fold

    def _spread(self, goal, known, target, excursion):
        """Restore observed in-plane heading on freely extended fingers.

        The reference describes the operator's lengths and flexion zero, not
        an anatomical zero for abduction. Turn the whole chain about the
        palm normal so its internal angles and lengths are unchanged.
        """
        hand = self.intent.points[self.model.ids]
        zone = self.observer.band[self.model.ids]
        # Near C, small joint direction errors must not unlock the full
        # anatomical spread. Ramp from half to one distal length of actual
        # change in hand shape. Translation of a whole chain cancels.
        offset = hand[:, 3]-hand[:, 0]-self.open_spans
        activity = np.max(known*np.linalg.norm(offset, axis=1)/zone)
        if activity <= 1.:
            return None
        base = hand[:, 1]-hand[:, 0]
        local = goal[:-1] @ self.robot_axes.T
        root = local[:, 0]
        # The longitudinal projection and a forward-reaching fingertip
        # disappear in a deep curl. A pad already in opposition should
        # remain free to approach its partner.
        ahead = np.minimum(base[:, 2], hand[:, 3, 2]-hand[:, 1, 2])
        evidence = np.minimum(ahead, target)
        weight = known*np.clip(evidence/(2.*zone), 0., 1.)
        # A stationary finger at calibration must not move on its own.
        weight *= min(1., activity-1.)*np.minimum(1., excursion[:-1]*self.reach_scale)
        theta = np.arctan2(base[:, 1], base[:, 2])-np.arctan2(root[:, 1], root[:, 2])
        theta *= weight
        co, si = np.cos(theta)[:, None], np.sin(theta)[:, None]
        y, z = local[..., 1], local[..., 2]
        local[..., 1], local[..., 2] = co*y+si*z, co*z-si*y
        goal[:-1] = local @ self.robot_axes
        return np.r_[np.abs(theta), 0.]

    def _open_angles(self, target, tip, known, missing, previous_gap):
        """Angular shape between open fingertip rays about the thumb.

        Apertures with only a lower bound cannot attract the thumb. Omit
        fingers returning to the palm and fade a ray out at contact, where
        actual pad dimensions have precedence over human fingertip angles.
        """
        reliable = known & ~missing & (tip > 0.)
        if np.count_nonzero(reliable) < 2:
            return None
        hand = self.intent.points[self.rows]
        rays = hand[-1, 3]-hand[:-1, 3]
        length, unit_rays = _normalize(rays)
        forward = hand[:-1, 3, 2]-hand[:-1, 0, 2]
        # Only form a triangle when both rays lie within reach, point
        # beyond the base and still have room to close. Reserve half a
        # distal segment and one observed closing step. This changes only
        # angular participation, never the commanded aperture or timing.
        band = self.observer.band[self.model.ids]
        room = target-np.maximum(previous_gap-target, 0.)
        room = np.minimum(np.minimum(forward, room), self.human_reach-length)
        support = reliable*np.clip((room-band)/band, 0., 1.)
        a, b = self.long_pairs
        evidence = support[a]*support[b]
        valid = evidence > 0.
        if not valid.any():
            return None
        a, b, evidence = a[valid], b[valid], evidence[valid]
        # Equivalent linear displacement at one finger length. Extra
        # pairs share the same total angular influence on any hand.
        scale = evidence*np.sqrt(self.reach[a]*self.reach[b]/max(1., evidence @ evidence))
        # Use 1 - cos(opening) for magnitude. The direction is along
        # the two real fingertips, retaining their relative height.
        _, edge = _normalize(rays[a]-rays[b])
        goal = (1.-_dot(unit_rays[a], unit_rays[b]))[:, None]*(edge @ self.robot_axes)
        return a, b, goal, scale

    def _pinch_bend(self, directions, target, tip, missing, feedback, tip_contacts=None):
        """Track the bend of a pinching digit within the same IK objective."""
        prior, self.articulation = self.articulation, None
        if feedback is None:
            return None
        # Begin at tangency or after fresh confirmation from the actual tip pair.
        # It never closes a positive aperture or sets a pressing distance.
        arrived = feedback[0] <= 0.
        if tip_contacts is not None:
            arrived |= tip_contacts & (feedback[0] < self.radii)
        held = (target == 0.) & arrived
        if prior is not None:
            held |= prior[0] & (target < self.radii)
        held &= (tip != 0.) & ~missing
        if not held.any():
            return None

        angles = _relative_bends(directions)
        origin = angles if prior is None else np.where((held & prior[0])[:, None], prior[1], angles)
        # Use the released pad-scaled transition on every hand. A small
        # sweep still drives the bone directions. Only transfer their
        # weight to relative bends between the two pad scales.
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

    def _correction(self, feedback, target, tip, missing, dt, shared):
        # Estimate only small, persistent tracking errors of the same pair.
        # The cap limits compliance correction. It is not a target indentation.
        previous = self.feedback
        measured = None if feedback is None else tip*feedback[0]+(1.-tip)*feedback[1]
        self.feedback = target, tip, measured
        if measured is None or previous is None or previous[2] is None:
            self.bias.fill(0.)
            return np.zeros_like(target)
        last, blend, prior = previous
        increment = _tracking_increment(measured-last, self.limit, dt)
        # An open aperture must not accumulate extra closing travel
        # already delivered by the preceding ramp. Both quantities are
        # displacements between consecutive observations, in metres.
        progress = np.maximum(0., prior-measured)
        closing = (target > 0.) & (increment > 0.)
        self.bias += np.where(closing, np.maximum(0., increment-progress), increment)
        self.bias *= np.exp(-.5*((target-last)/self.radii)**2)
        closed = target == 0.
        # Never carry a seated bias through a visible opening, a surface
        # switch or a lost observation. Tangency starts with zero correction.
        self.bias[missing | (closed != (last == 0.)) | (tip != blend)] = 0.
        minimum = np.where(closed, 0., -self.limit)
        maximum = np.where(closed, self.compression_cap, np.minimum(self.limit, target))
        self.bias = np.clip(self.bias, minimum, maximum)
        # Several contacts share the same thumb. Do not spend a seated
        # pad's compliance allowance while the others are still in flight.
        # Keep zero as the requested gap and restore the normal correction
        # continuously inside the existing feedback tolerance.
        if shared.any():
            remaining = np.maximum(0., measured[shared])/self.limit[shared]
            self.bias[shared] *= np.exp(-.5*remaining.max()**2)
        return self.bias.copy()

    def _thumb_under_fingers(self, state):
        """Is the thumb pad inside the space the long fingers can cover?"""
        x, y, z = state[1][-1] @ self.robot_axes.T
        row = state[0][:-1, 0] @ self.robot_axes[1]
        return (self.fold_root[0] <= x <= self.fold_edge and row.min() <= y <= row.max()
                and z <= self.fold_root[2])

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
            # Plan each finger's opening once the thumb trajectory clears
            # it. Keep retracting until feedback also confirms clearance.
            # The guard checks the whole sweep from the actual hand pose.
            blocked = gaps[surface] < span
            nearby = feedback is not None and feedback[surface].min() < span
            if blocked.any() or nearby:
                goal[-1] = self.rest[-1]
                return _Closure(np.r_[~blocked, True][self.model.owner])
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
        bend = fold.bend
        entering = False
        if fold.inside and self.held != "inside" and fold.supported:
            # The projected human point can be unreachable at a thumb stop.
            # Both the plan and the encoders must confirm entry before wrapping.
            entering = not (self._thumb_under_fingers(fk) and self._thumb_under_fingers(measured))
            if not entering:
                self.held = "inside"
            elif bend is None:
                # Thumb motion on its own must never curl the fingers.
                goal[:-1] = self.rest[:-1]
                movable = np.r_[reach[0] <= self.radii, True][self.model.owner]
                return _Closure(movable, centre @ axes, True)
            else:
                # Pre-flex only the forward part of the observed arc. Aim
                # the PIP beyond the nearer thumb sweep by one pair of pad
                # radii, with no segment pointing back toward the palm.
                roots = fk[0][:-1, 0] @ axes[2]
                edge = max(state[1][-1] @ axes[2] for state in (fk, measured))
                space = self.radii + np.maximum(0., edge-roots)
                angle = np.arccos(np.minimum(1., space/self.lengths[:-1, 0]))
                fraction = np.minimum(1., angle / max(abs(bend[0]), 1.e-9))
                fraction = np.minimum(fraction, (.5*np.pi) / max(np.max(np.abs(bend)), 1.e-9))
                bend = fraction[:, None]*bend

        if bend is None:
            return _Closure(movable, centre @ axes, True)
        folded = np.stack((np.sin(bend), np.zeros_like(bend), np.cos(bend)), axis=-1)
        goal[:-1] = (folded @ axes)*self.lengths[:-1, :, None]
        if entering:
            return _Closure(movable, centre @ axes, True)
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
            # The cap can be folded onto the palm with its centre still
            # within one tracking tolerance of the plane of its root.
            # After seating use the existing support span for release.
            border = self.radii if self.held == "outside" else self.limit
            ready = np.all(reach[:, across] <= border[across])
            if ready and self.held is None:
                intended = goal[:-1].sum(axis=1)
                for state in (fk, measured):
                    delta = state[1][:-1]-state[0][:-1, 0]-intended
                    if np.any(np.linalg.norm(delta[across], axis=1) > self.radii[across]):
                        ready = False
                        break
            if not ready:
                # The approach must not re-enter the sweep that just
                # moved the thumb aside. Let the long fingers finish.
                return _Closure(movable & ~thumb)
        return _Closure(movable, centre @ axes, fold.inside, fold.gaps if ready else None)

    def _outer_contact(self, gap, proximity, actual, dt):
        """The thumb follows one outer surface without pulling all fingers sideways."""
        axes = self.robot_axes
        # The enclosing thumb first meets the nearest knuckle. Reaching
        # through it for a laterally closer one stores servo error until
        # the thumb housing slips free. Keep this surface until release.
        k = self.seating[0] if self.seating is not None else np.argmin(gap if actual is None else actual)
        self.held = "outside"
        width = self.model.half_extents[k, 0]
        offset = axes[0]*(width+self.model.pad_radii[-1]+proximity)
        pressure = 0.
        if actual is not None and proximity == 0.:
            if self.seating is not None and self.seating[0] == k:
                increment = _tracking_increment(actual[k], self.limit[k], dt)
                pressure = np.clip(self.seating[1]+increment, 0., self.compression_cap)
            self.seating = k, pressure
        else:
            self.seating = None
        radius = self.radii[k]
        near = (radius/(radius+max(gap[k], proximity)))**3
        strength = (self.open_gap[k]/radius)**2*near
        return offset, k, proximity-pressure, strength, near*near

    def step(self, points, observation, previous, dt, measured=None, restart=False, source_time=None,
             tip_contacts=None, previous_sample=None):
        model = self.model
        if not np.isfinite(dt) or dt <= 0. or (source_time is not None and not np.isfinite(source_time)):
            raise ValueError("手指时间步无效")
        stamp = source_time if source_time is not None else (self.last_time or 0.)+dt
        if restart or (self.last_time is not None and not 0. < stamp-self.last_time <= .25):
            self.observer.reset()
            self.contact_anchor = None
            self.bias.fill(0.)
            self.seating = None
            self.feedback = None
            self.last = self.start.copy()
            self.articulation = None
        prior_contact = self.observer.supported_contact[model.ids]
        previous_gap = self.last
        goal, target, tip, missing, known, directions, approach, fold = self._inputs(points, observation, stamp)
        # Use the same supported pairs for the measured motor-to-joint
        # allocation and the contact task. A single persistent tip contact
        # need not have a colour anchor. An opening or a finger swap must
        # not inherit the previous pair's passive joint displacement.
        contact = (target == 0.) & (tip != 0.) & ~missing
        group = contact & (prior_contact | self.observer.group[model.ids])
        if fold is not None or self.held is not None:
            group.fill(False)
        model.observe_split(measured, group)
        if group.sum() < 2:
            group.fill(False)
        shared = group.any()
        self.landing = False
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
            contact.fill(False)
            movable = closing.movable
            missing.fill(True)
            tip.fill(1.)
            target.fill(0.)
        bend = self._pinch_bend(directions, target, tip, missing, feedback, tip_contacts)
        correction = self._correction(feedback, target, tip, missing, dt, group)
        travel = model.speed*dt
        if shared and feedback is not None and np.all(feedback[0][group] > self.limit[group]):
            # No finger has seated yet. An obstructed approach cannot
            # start from a waypoint that the sweep guard could not reach.
            # A midpoint in collision proves obstruction, never clearance.
            mid = .5*(measured+model.joints(previous))
            if (distances(model, model.forward(mid, False))[0][group] < -self.compression_cap).any():
                current = np.clip(model.motors(measured), model.lower, model.upper)
                previous = np.where(np.r_[group, True][model.owner], current, previous)
                fk = model.forward(previous, False)
                cap, shell = distances(model, fk)
        if self.articulation is not None and measured is not None:
            # The path from one tangent pose to another can cut through
            # a pad. Do not build up motion behind a shortened waypoint.
            # Fit one executable step at the same speed as the contact
            # ramp, from the measured motor coordinates of this pair.
            # Keep the same travel budget through a small opening. A
            # positive aperture remains a positive target, even on reversal.
            fine = self.articulation[0] & (target <= APPROACH_FRACTION*self.radii)
            if fine.any():
                self.landing = True
                pair = np.r_[fine, True][model.owner]
                current = np.clip(model.motors(measured), model.lower, model.upper)
                previous = np.where(pair, current, previous)
                travel[pair] *= .5
                fk = model.forward(previous, False)
                cap, shell = distances(model, fk)
        if closing is not None:
            # Inserting or withdrawing the thumb can load it against
            # a knuckle or the coupled base axes. Keep the same speed
            # reserve throughout wrapping, not just at final seating.
            travel[model.owner == model.chain_size-1] *= .5
        lower = np.maximum(model.lower, previous-travel)
        upper = np.minimum(model.upper, previous+travel)
        hinges = model.flexion_only
        lower[hinges] = np.maximum(lower[hinges], np.minimum(0., upper[hinges]))
        # A digit stationary at C must not bend to improve a neighbouring gap.
        excursion = np.sum(np.arctan2(np.linalg.norm(np.cross(self.human_bones, directions), axis=2),
                                      (self.human_bones*directions).sum(axis=2)), axis=1)
        extent = np.zeros(model.chain_size)
        np.maximum.at(extent, model.owner, np.abs(previous-self.open_q))
        formation = None
        budget = np.maximum(extent, excursion)[model.owner]
        if closing is None:
            splay = self._spread(goal, known, target, excursion)
            if not np.any(contact):
                formation = self._open_angles(target, tip, known, missing, previous_gap)
            if splay is not None:
                budget = np.maximum(budget, (excursion+splay)[model.owner]*self.spread_axes)
        # An occluded chain can look fully extended during a measured
        # pinch. Use the existing motion bounds for its own active joints,
        # without borrowing the excursion of a stationary neighbour.
        confirmed = group.copy()
        if self.contact_anchor is not None:
            k = self.contact_anchor.digit
            confirmed[k] = contact[k]
        own = np.r_[confirmed, False][model.owner]
        budget[own] = (model.upper-model.lower)[own]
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
        # Leave braking distance in the last interval of an approach.
        predicted = prior+correction
        if feedback is not None:
            actual = tip*feedback[0]+(1.-tip)*feedback[1]
            self.landing |= bool(np.any(contact & (actual <= APPROACH_FRACTION*r)))
            predicted = np.maximum(predicted, actual)
        reserve = _braking_gap(predicted, target, r)
        if contact.any() and feedback is not None:
            # Keep the contact intention at zero. In flight, do not
            # reserve more than one measured feedback cycle of closing
            # travel. Both samples use physical joints, including tendons.
            # Missing samples retain the conservative geometric bound.
            if previous_sample is not None:
                prev, period_ratio = previous_sample
                older = distances(model, model.forward(prev, False))[0]
                closing_step = np.maximum(0., (older-feedback[0])*period_ratio)
                reserve[contact] = np.minimum(reserve[contact], closing_step[contact])
            arrived = self.articulation[0] if self.articulation is not None else False
            reserve[contact & (arrived | (feedback[0] <= APPROACH_FRACTION*r))] = 0.
        target = target+reserve
        transit = np.maximum(target, prior)
        # Secant slope of the reciprocal centre distance. Far targets
        # still influence the approach, fine separations have higher leverage.
        accuracy = self.open_gap**2/((r+transit)*(r+target))
        # The shared thumb cannot drive all apertures independently.
        # A pair farther away than the closest by one pad span loses
        # attraction smoothly. A one-sided bound can only repel.
        spread = np.maximum(target-np.min(np.where(missing, np.inf, target)), 0.)
        near = np.exp(-(target/r)**2)*np.maximum(0., 1.-(spread/r)**2)**2
        accuracy *= np.where(missing, 1., near)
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
        orientation = None
        if closing is None and not shared:
            # An open pair can turn the distal link independently of its
            # contact normal. Recover the original seating objective at zero
            # aperture. A lower bound alone is not an observed opening.
            observed = known & ~missing
            gaps = np.where(observed, self.intent.gap[model.ids], np.inf)
            seated = np.max((self.limit/np.hypot(gaps, self.limit))**2)
            # A commanded slit may still be a long approach in the model.
            # Acquire the measured aperture before steering the thumb, so
            # an in-flight pad need not reverse a distal rotation at touch.
            # Reuse the existing landing tolerance. Only the extra direction
            # term yields, leaving normal gap control at full authority.
            agreement = 1.
            if feedback is not None:
                error = feedback[0]-self.intent.gap[model.ids]
                agreement = (self.limit/np.hypot(error, self.limit))**2
            blend = np.max(near*tip*observed*agreement)*(1.-seated)
            if blend > 1.e-6:
                # Rotate residual coordinates, not the thumb. The first row
                # measures endpoint translation, the other two cancel it.
                transform = self.thumb_basis.copy()
                transform[0] *= 1.+blend*(np.sqrt(3.)-1.)
                transform[2] *= 1.-blend
                lever = np.sqrt(len(r))*self.thumb_lever/self.lengths[-1, 2]
                orientation = (transform, blend*lever, self.lengths[-1, 2]*directions[-1, -1])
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
                actual_gap = feedback[0]
                if model.surfaces is None:
                    actual_gap = np.where(reverse, _shell(model, actual_fk, True), feedback[1])
                braking = _braking_gap(actual_gap, distance, r)
                distance = distance+braking
            touch = (self.open_gap/r)**2*(r/(r+np.maximum(approach_gap, distance)))**3
        pressing = exterior and closing.gaps is not None and closing.gaps.min() < r.min()
        if pressing:
            surface = 1 if model.surfaces is None else 0
            actual = None if feedback is None else feedback[surface]
            offset_goal, k, seat, strength, contact_share = self._outer_contact(
                (cap, shell)[surface], closing.gaps.min(), actual, dt)
            aimed_knuckle = joints[k, 0]+goal[k, :2].sum(axis=0)
        else:
            self.seating = None
        # A mesh represents the entire distal surface. When that exact
        # distance is already fitted below, omit the generic exclusion term.
        if model.surfaces is not None:
            if wrap:
                accuracy.fill(0.)
            elif pressing:
                accuracy[k] = 0.
        planes = self.cover.separating_planes(actual_fk, (closing is None) & (target >= r))
        posture = posture[:, None]
        if bend is not None:
            bend_goal, share = bend
            # The same angular lever as the opposing normals. Trade the
            # two absolute directions for relative bends in this one solve.
            bend_weight = share*facing_weight*reach[:, None]
            posture = np.repeat(posture, 3, axis=1)
            posture[:-1, 1:] *= 1.-share
        opening_weight = tangent = None
        clearance_weight = np.full(len(self.cover.i), 25.)
        if shared:
            # Give each requested zero the same precision rule as it
            # approaches. Do not pull an in-flight pad through its neighbour.
            distance_scale = np.maximum(self.compression_cap or self.limit, transit)
            accuracy[group] = np.maximum(accuracy[group], (self.open_gap/distance_scale)[group])
            clearance_weight[self.cover.long_pairs] = max(25., self.pad_weight)
            normals = np.vstack((fk[3][:-1][group], fk[3][-1]))
            arc = _pad_directions(model.pad_radii[:-1][group], model.pad_radii[-1], normals, axes)
            if feedback is not None:
                # An endpoint can be clear but the chord to it can cut
                # through a neighbouring pad. Keep the measured local
                # ordering while already seated contacts roll on the thumb.
                supported = group & (feedback[0] <= self.limit)
                if supported.any():
                    centres = actual_fk[1][-1]-actual_fk[1][:-1][supported]
                    distance, tangent = _normalize(centres)
                    support_offset = distance-feedback[0][supported]
        elif self.contact_anchor is not None:
            # For a confirmed human pinch, use the displacement scale of
            # small servo errors. Keep the ordinary gap residual,
            # its zero target and the original weight against penetration.
            held = (np.arange(len(target)) == self.contact_anchor.digit) & (target == 0.) & ~missing
            opening_weight = np.where(held, np.maximum(accuracy, self.open_gap/self.limit), accuracy)
        current = np.diff(np.concatenate((joints[:-1], pads[:-1, None]), axis=1), axis=1)
        _stage_flexion(current, goal[:-1], axes)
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
            weight = accuracy if opening_weight is None else np.where(err > 0., opening_weight, accuracy)
            weight = np.where(missing & (err >= 0.), 0., weight)
            derivative = tip[:, None]*jc+(1.-tip[:, None])*js
            segments = np.diff(np.concatenate([bones, pad[:, None]], axis=1), axis=1)
            jshape = np.diff(np.concatenate([jb, jp[:, None]], axis=1), axis=1)
            shape = (segments-goal)*posture[..., None]
            if bend is not None:
                angles, jangles = _relative_bends(segments, jshape)
            jshape *= posture[..., None, None]
            if orientation is not None:
                transform = orientation[0]
                shape[-1] = transform @ shape[-1]
                jshape[-1] = (transform @ jshape[-1].reshape(3, -1)).reshape(3, 3, -1)
            sep = pad[-1]-pad[:-1]
            jsep = jp[-1]-jp[:-1]
            # Oppose the working faces at a fingertip approach.
            finger = sep-reach[:, None]*normal[:-1]
            thumb = sep+reach[:, None]*normal[-1]
            jf = jsep-reach[:, None, None]*jn[:-1]
            jt = jsep+reach[:, None, None]*jn[-1]
            if shared:
                # Split the original two face errors into their mean
                # (position) and half-difference (opposing normals). Only
                # the common position changes to distinct contact locations.
                offset = sep[group]+reach[group, None]*arc
                face = .5*(finger[group]-thumb[group])
                jface = .5*(jf[group]-jt[group])
                finger[group], thumb[group] = offset+face, offset-face
                jf[group], jt[group] = jsep[group]+jface, jsep[group]-jface
            side_error = pad[-1]-bones[:-1, 2]-centre
            side_jac = jp[-1]-jb[:-1, 2]
            clearance, slope = self.cover.evaluate(state, wrap, exterior, planes)
            # The measured shell gap is the minimum over the whole distal
            # surface. Its fingertip must not be closer than this minimum.
            excluded = (1.-tip)*accuracy*(pad_gap < target)
            residual = [weight*err, shape.ravel(), (facing_weight*finger).ravel(),
                        (facing_weight*thumb).ravel(), self.levers*(q-previous),
                        self.rounding*(q-self.open_q), clearance_weight*clearance, (side_weight*side_error).ravel(),
                        excluded*(pad_gap-target)]
            jacobian = [weight[:, None]*derivative, jshape.reshape(-1, model.n),
                        (facing_weight[..., None]*jf).reshape(-1, model.n),
                        (facing_weight[..., None]*jt).reshape(-1, model.n), self.regularizers,
                        clearance_weight[:, None]*slope,
                        (side_weight[..., None]*side_jac).reshape(-1, model.n),
                        excluded[:, None]*jc]
            if bend is not None:
                residual.append((bend_weight*(angles-bend_goal)).ravel())
                jacobian.append((bend_weight[..., None]*jangles).reshape(-1, model.n))
            if orientation is not None:
                _, lever_arm, directed = orientation
                residual.append(lever_arm*(segments[-1, 2]-directed))
                jacobian.append(lever_arm*(jp[-1]-jb[-1, 2]))
            if formation is not None:
                angular_error, angular_jac = _open_shape_residual(sep, jsep, formation)
                residual.append(angular_error)
                jacobian.append(angular_jac)
            if tangent is not None:
                clearance = _dot(sep[supported], tangent)-support_offset+self.compression_cap
                residual.append(self.rigid_weight*np.minimum(clearance, 0.))
                jacobian.append(self.rigid_weight*(clearance < 0.)[:, None]
                                * _projection(tangent, jsep[supported]))
            if shared and model.surfaces is None:
                # Separate shells have their own rigid geometry. A convex
                # pad mesh already includes its distal backing.
                backing = _shell(model, state, True, self.thumb_rim)
                cover = _shell(model, state, rim=self.long_rim) if self.long_rim is not None else (body_gap, js)
                for gap, change in (backing, cover):
                    # Reserve the existing compliance allowance for the
                    # round pad, not the cylindrical backing at its rim.
                    deficit, slope = _rigid_shortfall(self.compression_cap-gap[group],
                                                      self.compression_cap)
                    residual.append(self.rigid_weight*deficit)
                    jacobian.append(-self.rigid_weight*slope[:, None]*change[group])
            if model.solids is not None:
                # Pad travel is reserved for intended surfaces. Never spend
                # it by driving one rigid distal housing through another.
                centres = bones[:, 2]+(state[2] @ model.body_offsets[..., None])[..., 0]
                # Beyond this range the exact residual and derivative are
                # identically zero. A distant, nearly parallel box must not
                # invalidate an unrelated finger's contact observation.
                delta = centres[-1]-centres[:-1]
                pairs = np.flatnonzero(_dot(delta, delta) <= self.box_range2)
                deficit = np.zeros_like(self.limit)
                change = np.zeros((len(deficit), model.n))
                if len(pairs):
                    solid, jac = _convex_gap(model.solids, centres, state, pairs)
                    deficit[pairs], slope = _rigid_shortfall(self.limit[pairs]-solid, self.compression_cap)
                    change[pairs] = -slope[:, None]*jac
                residual.append(self.rigid_weight*deficit)
                jacobian.append(self.rigid_weight*change)
            if self.cover.boxes is not None:
                avoid, change = self.cover.palm(state)
                residual.append(self.pad_weight*avoid)
                jacobian.append(self.pad_weight*change)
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
            if pressing:
                # During the approach, aim the thumb at the curled finger's
                # intended knuckle. Pulling the finger towards an unseated
                # thumb causes a lateral reversal. The fraction of the squared
                # contact weight reaches one at tangency.
                knuckle = aimed_knuckle+contact_share*(bones[k, 2]-aimed_knuckle)
                residual.append(scale*(pad[-1]-knuckle-offset_goal))
                jacobian.append(scale*(jp[-1]-contact_share*jb[k, 2]))
            elif centre_goal is not None:
                residual.append(scale*(pad[-1]-centre_goal))
                jacobian.append(scale*jp[-1])
                if inside:
                    outside = bones[-1, 2] @ axes[0]-self.fold_edge
                    residual.append(np.array([scale*max(0., outside)]))
                    jacobian.append((scale*(outside > 0.)*axes[0] @ jb[-1, 2])[None, :])
            else:
                residual.append(np.array([self.thumb_lever*(q[self.thumb_ip]-thumb_goal)]))
                jacobian.append(self.thumb_gradient)
            if self.housing_guard is not None:
                error, change = self.housing_guard.housing_shortfall(q, self.compression_cap)
                deficit, slope = _rigid_shortfall(error, self.compression_cap)
                residual.append(np.array([self.rigid_weight*deficit]))
                jacobian.append(self.rigid_weight*slope*change[None, :])
            cached = x.copy(), np.concatenate(residual), np.vstack(jacobian)[:, active]
            return cached[1:]

        # Stop when the relative cost improvement is below 0.01% instead
        # of spending the next camera interval refining a moving target.
        result = least_squares(lambda x: evaluate(x)[0], q[active], jac=lambda x: evaluate(x)[1],
                               bounds=(lower[active], upper[active]), max_nfev=16, ftol=1.e-4, gtol=1.e-9)
        q[active] = result.x
        return q

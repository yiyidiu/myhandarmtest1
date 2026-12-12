"""One palm-local IK problem for the free hand. Lengths are in metres."""
from collections import deque

import numpy as np
from scipy.optimize import least_squares

from hand_shape import PalmRegistration
from retarget import direction_alignment, palm_basis, unit
from surface_model import SurfaceModel


def _dot(x, y):
    return np.einsum("fi,fi->f", x, y)


def _projection(normal, jacobian):
    return np.einsum("fi,fij->fj", normal, jacobian)


def _normalize(v):
    length = np.linalg.norm(v, axis=-1)
    return length, v/np.maximum(length[..., None], 1.e-10)


def _hinge_angle(directions):
    a, b = directions[-1, -2:]
    return np.arctan2(np.linalg.norm(np.cross(a, b)), a @ b)


def _centre(hand):
    return .75*hand[..., 3, :]+.25*hand[..., 2, :]


def _facing(hand):
    """Projection toward the working hemisphere of the human fingertip.

    In palm coordinates +Y is across the fingers. The working direction
    bisects the distal axis and its palmar normal, as for the robot pads.
    """
    axis = unit(hand[:-1, 3]-hand[:-1, 2])
    _, palmar = _normalize(np.cross([0., 1., 0.], axis))
    centres = _centre(hand)
    _, toward_thumb = _normalize(centres[-1]-centres[:-1])
    return _dot(toward_thumb, axis+palmar)


def distances(model, fk):
    """Signed pad-to-pad and thumb-pad-to-distal-box gaps, with optional Jacobians."""
    bones, pads, rotations = fk[:3]
    span, direction = _normalize(pads[-1]-pads[:-1])
    cap = span-model.pad_radii[-1]-model.pad_radii[:-1]
    if model.surfaces is not None:
        cap, direction, nearest = model.surfaces.measure(bones[:, 2], rotations, direction)
    frame = rotations[:-1]
    offset = pads[-1]-bones[:-1, 2]
    local = np.einsum("fi,fij->fj", offset, frame)-model.body_offsets
    closest = local.clip(-model.half_extents, model.half_extents)
    gap, normal = _normalize((frame @ (local-closest)[..., None])[..., 0])
    # The unsigned projection vanishes inside a box. Use its nearest
    # outward face so an overlapping trial step still has an escape gradient.
    inside = gap < 1.e-10
    if inside.any():
        face = np.abs(local)-model.half_extents
        rows = np.flatnonzero(inside)
        cols = np.argmax(face[rows], axis=1)
        gap[rows] = face[rows, cols]
        sign = np.where(local[rows, cols] < 0., -1., 1.)
        normal[rows] = frame[rows, :, cols]*sign[:, None]
    shell = gap-model.pad_radii[-1]
    if len(fk) == 4:
        return cap, shell
    jb, jp, jw, _ = fk[4:]
    if model.surfaces is None:
        delta = jp[-1]-jp[:-1]
    else:
        arm = nearest[:, 0]-bones[:-1, 2]
        thumb = nearest[:, 1]-bones[-1, 2]
        a = jb[:-1, 2]+np.cross(jw[:-1], arm[:, :, None], axis=1)
        b = jb[-1:, 2]+np.cross(jw[-1:], thumb[:, :, None], axis=1)
        delta = b-a
    relative = jp[-1]-jb[:-1, 2]-np.cross(jw[:-1], offset[:, :, None], axis=1)
    return cap, shell, _projection(direction, delta), _projection(normal, relative)


class FingerClearance:
    """Separate the solid links while allowing the thumb working pad to touch."""

    def __init__(self, model):
        count = model.chain_size
        i, j = np.triu_indices(count*3, k=1)
        # Pairs on the same digit and the thumb mount are handled by the robot.
        keep = (i//3 != j//3) & (j != 3*(count-1))
        self.i, self.j = i[keep], j[keep]
        radius = np.maximum(model.pad_radii[:-1], np.linalg.norm(model.half_extents[:, :2], axis=1))
        radii = np.repeat(np.r_[radius, radius.mean()], 3)
        self.margin = radii[self.i]+radii[self.j]
        self.end = 1.-model.pad_radii[-1]/np.linalg.norm(model.pad_offsets[-1])

    def evaluate(self, fk):
        bones, pads, _, _, jb, jp, _, _ = fk
        x = np.concatenate([bones, pads[:, None]], axis=1)
        jac = np.concatenate([jb, jp[:, None]], axis=1)
        x[-1, -1] = bones[-1, 2]+self.end*(pads[-1]-bones[-1, 2])
        jac[-1, -1] = jb[-1, 2]+self.end*(jp[-1]-jb[-1, 2])
        start = x[:, :-1].reshape(-1, 3)
        edge = x[:, 1:].reshape(-1, 3)-start
        js = jac[:, :-1].reshape(len(start), 3, -1)
        je = jac[:, 1:].reshape(js.shape)-js
        i, j = self.i, self.j
        # Closest points on two finite segment axes, including parallel links.
        u, v, r = edge[i], edge[j], start[i]-start[j]
        uu, uv, vv = _dot(u, u), _dot(u, v), _dot(v, v)
        du, dv = _dot(u, r), _dot(v, r)
        s = np.clip((uv*dv-vv*du)/np.maximum(uu*vv-uv**2, 1.e-15), 0., 1.)
        t = np.clip((uv*s+dv)/vv, 0., 1.)
        s = np.clip((uv*t-du)/uu, 0., 1.)
        length, normal = _normalize(r+s[:, None]*u-t[:, None]*v)
        diff = length-self.margin
        change = js[i]+s[:, None, None]*je[i]-js[j]-t[:, None, None]*je[j]
        return np.minimum(0., diff), _projection(normal, change)*(diff < 0.)[:, None]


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
        self.uses_rgbd = "rgbd_fingers" in observation
        self.uses_mesh = "distal_surface_gaps_m" in observation
        self.status = "continuous_rgbd" if self.uses_rgbd else (
            "continuous_surface" if self.uses_mesh else "continuous_landmarks")
        if self.uses_rgbd:
            reference, opening, _, known = self._rgbd(observation)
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
        self.human_bones = unit(np.diff(ref[model.human], axis=1))
        self.align = direction_alignment(self.human_bones, unit(self.rest))
        self.lengths = np.linalg.norm(self.rest, axis=2)
        self.band = np.linalg.norm(ref[model.tips]-ref[model.tips-1], axis=1)/2.
        self.open_span = np.linalg.norm(pads[-1]-pads[:-1], axis=1)
        self.radii = model.pad_radii[-1]+model.pad_radii[:-1]
        self.open_gap = distances(model, fk[:4])[0]
        if (self.open_gap <= 0.).any():
            raise ValueError("机器人的标定手形未张开")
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
        self.thumb_gradient = np.eye(model.n)[self.thumb_ip]*self.thumb_lever
        self.start_flexion = _hinge_angle(self.human_bones)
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
        return points, gaps, bounds, known[self.model.ids]

    def _shared_curl(self, human, rgbd, depth):
        segments = self.model.human[:-1, 2:]
        if depth.shape != (21,) or not np.all(np.isfinite(depth[segments]).any(axis=1)):
            return None
        # When individual labels disappear, the component common to every
        # permutation is still observable. Use the least flexion supported
        # by both estimates, only if all distal links turn back toward the palm.
        def angles(local):
            segments = np.diff(local[self.model.human[:-1]], axis=1)
            return np.unwrap(np.arctan2(segments[:, :, 0], segments[:, :, 2]), axis=1)
        measured = np.vstack((angles(human), angles(rgbd)))
        if (np.any(measured[:, -1] <= .5*np.pi) or np.any(measured[:, -1] >= 1.5*np.pi)
                or np.any(measured[:, 0] <= 0.)):
            return None
        return measured.min(axis=0)

    def _inputs(self, points, observation, stamp):
        model = self.model
        shared = exterior = None
        if self.uses_rgbd:
            human = points
            points, aperture, bounds, known = self._rgbd(observation)
            lo, hi = bounds.T
            hi = np.where(np.isnan(hi), np.inf, hi)
            gap = np.where(np.isfinite(aperture), aperture, np.clip(self.last, lo, hi))
            distal = self._pairs(observation.get("distal_surface_gaps_m")) if self.uses_mesh else gap
            if self.uses_mesh:
                if np.shape(human) != (21, 3) or not np.isfinite(human).all():
                    raise ValueError("指端网格与手部关节不匹配")
                human = self.palm.register(np.asarray(human))[0] @ self.basis
        else:
            # Earlier archives have no independent pixel/depth observations.
            gap = distal = self._legacy_opening(points, observation)
            known = np.ones(gap.shape, dtype=bool)
            lo = hi = gap
        palm = self.palm.register(points)[0] @ self.basis
        facing = np.ones_like(gap)
        if self.uses_rgbd and self.uses_mesh:
            facing = .5*(_facing(human[model.human])+_facing(palm[model.human]))
            if not known.any():
                depth = np.asarray(observation.get("surface_depths_m"), dtype=float)
                shared = self._shared_curl(human, palm, depth)
                # No label is needed to approach the union of backs of the
                # curled fingers. Reject disjoint thumb observations: each
                # centre has a support radius of half its calibrated last bone.
                thumb = model.human[-1]
                offset = _centre(human[thumb]) - _centre(palm[thumb])
                if (shared is not None and np.all(facing < 0.) and np.isfinite(depth[4])
                        and np.linalg.norm(offset) < 2.*self.band[-1]):
                    exterior = max(float(lo.min()), float(distal.min()))
        x = (palm @ self.robot_axes)[model.human]
        missing = ~known | ~np.isfinite(hi)
        if self.uses_rgbd:
            self.last = gap.copy()
            while self.hist and stamp-self.hist[0][0] > .20:
                self.hist.popleft()
            self.hist.append((stamp, x, gap, facing, distal))
            # Filter in palm coordinates. Rapid changes suppress old samples
            # independently for each digit, with a scale set by its distal bone.
            samples = np.array([v[1] for v in self.hist])
            distance = np.linalg.norm(samples-np.median(samples[-3:], axis=0), axis=3).max(axis=2)
            logw = -.5*(distance/self.band)**2
            weights = np.exp(logw-logw.max(axis=0))
            weights /= weights.sum(axis=0)
            x = (weights[:, :, None, None]*samples).sum(axis=0)
            recent = list(self.hist)[-3:]
            gap = np.median([v[2] for v in recent], axis=0)
            gap = np.clip(gap, np.minimum(distal, lo), np.maximum(distal, hi))
            # A newly visible slit cancels any contact travel this frame,
            # even if the mesh and both preceding samples still report zero.
            gap = np.where((lo > 0.) & (gap == 0.), lo, gap)
            facing = np.median([v[3] for v in recent], axis=0)
            distal = np.median([v[4] for v in recent], axis=0)
        # Select a single receiving surface. Averaging distances to two
        # distinct solids could require penetration to produce a zero gap.
        side = (facing < 0.) & (distal < self.radii) & ~missing
        gap = np.where(missing, lo, np.where(side, distal, gap))
        scale = self.gap_scale
        if self.uses_rgbd:
            # Unit local slope where possible, then smoothly recover the C span.
            t = np.minimum(1., gap/self.start)
            # Both curves are strictly increasing as a function of gap,
            # including a robot whose calibrated opening is smaller.
            scale = np.where(scale >= 1., 1.+(scale-1.)*t**2,
                             1./(1.+(1./scale-1.)*t))
        directions = unit(np.diff(x, axis=1))
        goal = (self.align @ directions[..., None])[..., 0]*self.lengths[..., None]
        thumb = _centre(x[-1])
        _, approach = _normalize(thumb-x[:-1, 2])
        target = gap*scale
        # When the only evidence is separation from every possible finger,
        # release toward C. Do not articulate an unlabelled digit beyond it.
        target[~known] = np.minimum(target[~known], self.open_gap[~known])
        unseen = ~np.r_[known, known.any() or exterior is not None]
        goal[unseen] = self.rest[unseen]
        return goal, target, 1.-side, missing, known, directions, approach, shared, exterior

    def _correction(self, feedback, target, tip, missing, dt):
        if feedback is not None and self.feedback is not None:
            cap, shell = feedback
            previous, blend = self.feedback
            error = blend*cap+(1.-blend)*shell-previous
            # A large tracking error in transit is not a steady servo deflection.
            gain = dt/(dt+.1)*np.exp(-.5*(error/self.limit)**2)
            self.bias = np.clip(self.bias+gain*error, -self.limit, self.limit)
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

    def step(self, points, observation, previous, dt, measured=None, restart=False, source_time=None):
        model = self.model
        if not np.isfinite(dt) or dt <= 0. or (source_time is not None and not np.isfinite(source_time)):
            raise ValueError("手指时间步无效")
        stamp = source_time if source_time is not None else (self.last_time or 0.)+dt
        if restart or (self.last_time is not None and not 0. < stamp-self.last_time <= .25):
            self.hist.clear()
            self.bias.fill(0.)
            self.feedback = None
            self.last = self.start.copy()
        goal, target, tip, missing, known, directions, approach, shared, exterior = self._inputs(points, observation, stamp)
        self.last_time = stamp
        fk = model.forward(previous, False)
        cap, shell = distances(model, fk)
        feedback = None if measured is None else distances(model, model.forward(measured, False))
        if exterior is not None:
            # A change of the closest link only changes the active face of
            # the same surface. No corresponding human digit is selected.
            nearest = np.argmin(shell)
            target[nearest], tip[nearest], missing[nearest] = exterior, 0., False
            direction = approach.mean(axis=0)
            across = self.robot_axes[1]
            # The transverse contact coordinate is unobservable.
            _, approach[nearest] = _normalize(direction-across*(across @ direction))
        correction = self._correction(feedback, target, tip, missing, dt)
        # A common lower bound can release an old pinch even if the roots
        # overlap. An unknown label alone can never select a new pinch.
        free = known | ((target > 0.) & (target > cap))
        movable = np.r_[free, free.any()][model.owner]
        if shared is not None:
            # Only close digits that have not already reached the common bend.
            axes = self.robot_axes
            pose = np.diff(np.concatenate([fk[0][:-1], fk[1][:-1, None]], axis=1), axis=1) @ axes.T
            current = np.unwrap(np.arctan2(pose[:, :, 0], pose[:, :, 2]), axis=1)
            bend = np.maximum(current, shared)
            folded = np.stack((np.sin(bend), np.zeros_like(bend), np.cos(bend)), axis=2)
            goal[:-1] = (folded @ axes)*self.lengths[:-1, :, None]
            movable = np.r_[current[:, -1] < shared[-1], exterior is not None][model.owner]
        travel = model.speed*dt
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
        if shared is not None:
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
                # While preserving a positive slit, leave enough braking
                # distance for the slower of the command and actual hand.
                actual = tip*feedback[0]+(1.-tip)*feedback[1]
                predicted = np.where(target > 0., np.maximum(predicted, actual), predicted)
            target = target+.20*np.clip(predicted-target, 0., r)
        transit = np.maximum(target, prior)
        # Reciprocal separation is most sensitive at close range.
        accuracy = (self.open_gap/r)**2*(r/(r+transit))**3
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
        align = (self.open_gap/r*(r/reach)**3*(~missing)
                 * np.maximum(0., 1.-target/self.open_gap))[:, None]
        facing_weight = align*tip[:, None]*(1.-hold)
        side_weight = align*((1.-tip)*ready)[:, None]
        centre = reach[:, None]*approach
        # The same pad locus can be reached by basal opposition or by
        # folding the last joint. Its relative rotation is directly observed.
        hinge = _hinge_angle(directions)
        thumb_goal = self.open_q[self.thumb_ip]+hinge-self.start_flexion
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
            shape = np.diff(np.concatenate([bones, pad[:, None]], axis=1), axis=1)-goal
            jshape = np.diff(np.concatenate([jb, jp[:, None]], axis=1), axis=1)
            sep = pad[-1]-pad[:-1]
            jsep = jp[-1]-jp[:-1]
            # Oppose the working faces at a fingertip approach.
            finger = sep-reach[:, None]*normal[:-1]
            thumb = sep+reach[:, None]*normal[-1]
            jf = jsep-reach[:, None, None]*jn[:-1]
            jt = jsep+reach[:, None, None]*jn[-1]
            side_error = pad[-1]-bones[:-1, 2]-centre
            side_jac = jp[-1]-jb[:-1, 2]
            clearance, slope = self.cover.evaluate(state)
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

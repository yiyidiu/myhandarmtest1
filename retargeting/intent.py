"""Human palm-local observations. No robot dimensions, axes, or feedback.

Finger IDs follow the camera contract [index, middle, ring, little]. An
archive containing only three measured apertures remains a three-pair input.
"""
from collections import deque
from typing import NamedTuple, Optional

import numpy as np

from hand_shape import PalmRegistration
from retarget import palm_basis, unit

LONG_TIPS = np.arange(8, 21, 4)


def _dot(x, y):
    return np.einsum("fi,fi->f", x, y)


def _normalize(v):
    length = np.linalg.norm(v, axis=-1)
    return length, v/np.maximum(length[..., None], 1.e-10)


def _centre(hand):
    return .75*hand[..., 3, :]+.25*hand[..., 2, :]


def _middle_angle(chain):
    proximal, middle = unit(np.diff(chain[:3], axis=0))
    return np.arccos(np.clip(proximal @ middle, -1., 1.))


def _group_return(reach):
    # In each registered reconstruction, locate the median long tip
    # relative to its roots. Fuse those signed lengths before taking a
    # decision. A near-zero crossing in one view is not a hand opening.
    return float(np.mean(np.median(reach, axis=1))) < 0.


def _facing(hand):
    """Signed axial position of the thumb pad along each distal phalanx.

    A pad near the fingertip can face sideways in an oblique pinch. Compare
    proximity to the two ends of the phalanx, independent of camera roll.
    """
    start, end = hand[:-1, 2], hand[:-1, 3]
    return _dot(_centre(hand[-1])-.5*(start+end), unit(end-start))


class _Sample(NamedTuple):
    stamp: float
    points: np.ndarray
    gap: np.ndarray
    facing: np.ndarray
    distal: np.ndarray
    poses: tuple
    projections: Optional[np.ndarray]  # Both tip tracks about the thumb (m).
    observed_zero: np.ndarray          # Direct two-sided reading before the temporal median.


class _Contact(NamedTuple):
    """Human contact, independently of the arrival of the robot pads."""
    digit: int
    thumb: np.ndarray  # Registered palm frame (m).
    observed: float    # Last supporting observation in capture time.
    middle: float      # Relative bend at the start of this pinch (rad).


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
    pad_pair: Optional[int] = None  # Index in the observed long-finger channels.


class _Fold(NamedTuple):
    """Shared curl and thumb location observed in two palm-aligned poses."""
    bend: Optional[np.ndarray]
    thumb: np.ndarray
    inside: Optional[bool]  # None when the observations disagree on which side.
    supported: bool
    gaps: np.ndarray


class Intent(NamedTuple):
    points: np.ndarray       # C-registered points, palm coordinates, metres
    gap: np.ndarray          # opposing work surfaces, metres
    tip: np.ndarray          # pad rather than side
    lower_only: np.ndarray   # no closing attraction without both bounds
    known: np.ndarray        # finger chain observed, even when gap unavailable
    fold: Optional[_Fold]    # thumb displacement from the MCP row, not a robot pose
    anchor: Optional[_Contact]


class HumanIntent:
    def __init__(self, reference, observation):
        count = len(observation.get("distal_surface_gaps_m", ()))
        if count not in (3, 4) or "rgbd_fingers" not in observation:
            raise ValueError("请使用同时保存指端表面与同帧彩色深度的录制")
        self.ids = np.arange(count)
        self.tips = np.r_[LONG_TIPS[:count], 4]
        self.human = self.tips[:, None]+np.arange(-3, 1)
        self.basis = palm_basis(reference)
        self.palm = PalmRegistration(reference)
        self.neutral = (reference @ self.basis)[self.human]
        long = reference[self.human[:-1]]
        self.to_tip = np.linalg.norm(np.diff(long[:, 1:], axis=1), axis=2).sum(axis=1)
        self.open_tips = self.neutral[:-1, -1]
        self.band = np.linalg.norm(reference[self.tips]-reference[self.tips-1], axis=1)/2.
        # Human distal geometry also sets the observation support in _overlap.
        self.span = self.band[:-1]+self.band[-1]
        _, self.start, _, known, _ = self._rgbd(observation)
        if not known.all() or not np.isfinite(self.start).all() or (self.start <= 1.e-5).any():
            raise ValueError("标定时张开手，需清晰观测各指")
        self.hist = deque(maxlen=5)
        self.grasp = None
        self.fold_time = -np.inf
        self.reset()

    def reset(self):
        self.hist.clear()
        self.last = self.start.copy()
        self.patch = self.swap = self.pixels = self.contact_anchor = self.depth_conflict = None
        self.supported_contact = np.zeros_like(self.ids, dtype=bool)
        self._clear_group()

    def _clear_group(self):
        self.group = np.zeros_like(self.ids, dtype=bool)
        self.joining = self.group.copy()
        self.last_opening = None
        self.last_witness = np.full(len(self.ids), -np.inf)

    def _pairs(self, value, *, missing=False):
        x = np.asarray(value, dtype=float)
        if (x.shape not in ((3,), (4,)) or len(x) != len(self.ids) or
                np.isinf(x).any() or (not missing and np.isnan(x).any()) or (x[np.isfinite(x)] < 0.).any()):
            raise ValueError("指端表面间隙无效")
        return x[self.ids]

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
            bounds = bounds[self.ids]
        else:
            bounds = np.column_stack((gaps, gaps))
        lo, hi = bounds.T
        observed = np.isfinite(gaps)
        finite = np.isfinite(hi)
        if (not np.isfinite(lo).all() or np.isinf(hi).any() or (lo < 0.).any() or
                (hi[finite] < lo[finite]).any() or (observed & ~finite).any() or
                (gaps[observed] < lo[observed]).any() or (gaps[observed] > hi[observed]).any()):
            raise ValueError("指端间隙范围无效")
        if np.any(slit[self.ids] & ~(lo > 0.)):
            raise ValueError("可见指缝缺少正开口")
        return points, gaps, bounds, known[self.ids], slit[self.ids]

    def _distal_opposition(self, poses, observed, gap, distal):
        """Distinguish a close tip pair beyond the knuckles from the back of a fist.

        A distal phalanx may turn past its proximal axis while the two pads
        are still approaching. This tests the sites, not a particular bend.
        It never changes the measured gap or creates a contact.
        """
        paired = observed & (np.maximum(gap, distal) < self.band[:-1])
        if not paired.any():
            return False
        for pose in poses:
            fingers, thumb = pose[:-1], pose[-1]
            distal_axis = thumb[3]-thumb[2]
            on_thumb = (_centre(fingers)-.5*(thumb[2]+thumb[3])) @ distal_axis
            paired &= ((fingers[:, 3, 2] > fingers[:, 0, 2])
                       & (_facing(pose) > 0.) & (on_thumb > 0.))
        return bool(paired.any())

    def _fold(self, pairs, depth, known, distal):
        """Infer the order of enclosure before the thumb can disappear."""
        if len(known) < 2:
            return None
        long, thumb = pairs[:, :-1], pairs[:, -1]
        base, pip, end = long[0, :, 0], long[:, :, 1], long[:, :, 3]
        reach = end[..., 2]-base[:, 2]
        # Bending at the knuckle alone can put the tips below the roots
        # during opposition. A wrapped digit also points back along its
        # own proximal axis. Veto a new fist if both reconstructions show
        # any long finger still pointing forward relative to its base.
        returning = np.sum((end-long[:, :, 2])*(pip-long[:, :, 0]), axis=2) <= 0.
        # Once the group has returned, release on the original fingertip
        # extension test. An isolated angle crossing 90 degrees cannot
        # reclassify the entire fist without an extending finger.
        wrapped = ((self.grasp is not None and self.grasp.bend is not None)
                   or np.all(np.any(returning, axis=0)))
        curled = (wrapped and np.all(end[..., 2] < pip[..., 2]) and _group_return(reach)
                  and np.all(pip[..., 0] > base[:, 0]))

        # Observe a thumb crossing the palm while the long fingers are clear.
        # The proximal phalanges bound the space that the fist can enclose.
        row, centre = base.mean(0), _centre(thumb)
        across = np.all((centre[:, 1] >= base[:, 1].min()) & (centre[:, 1] <= base[:, 1].max()))
        length = np.linalg.norm(pip[0]-base, axis=1).mean()
        pocket = (across and np.all(centre[:, 2] <= row[2]+self.band[-1])
                  and np.all(centre[:, 0] < row[0]+length+self.band[-1]))
        span = self.band[:-1]+self.band[-1]
        # At entry require the pad centre plus the last quarter of
        # the tip to fit under the knuckles. A thumb resting on the rim
        # can stay in ordinary opposition without repeatedly trying to
        # get under the fingers. Release uses the outer envelope above.
        edge = .5*self.band[-1]
        tucked = (pocket and np.all(centre[:, 0] + edge < row[0]+length+self.band[-1])
                  and np.all(distal > span))
        prior = self.grasp
        if len(self.hist) == 1 and not (curled or pocket):
            # After a gap retain the order only if this frame still
            # shows enclosure. One newly pinching digit is not enough.
            prior = None
        enclosing = prior is not None and prior.inside and (pocket or np.any(reach < span))
        if not (curled or tucked or enclosing):
            return None
        if not known.all() and not enclosing and (depth.shape != (21,) or
                not np.all(np.isfinite(depth[self.human[:-1, 2:]]).any(axis=1))):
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
        # Preserve the last unobscured thumb position while the fingers
        # surround it. An occluded tip cannot reverse the order of wrapping.
        centres = thumb[:, 3]-row
        if tucked:
            target = centre.mean(0)-row
        elif enclosing:
            target = prior.thumb.copy()
        elif same:
            target = np.clip(prior.thumb, centres.min(axis=0), centres.max(axis=0))
        else:
            target = centres.mean(axis=0)
        if inside is not None and not inside:
            distal = np.maximum(distal-.5*np.linalg.norm(centre[0]-centre[1]), 0.)

        # Thumb entry alone must never command a fist.
        bend = None
        if curled:
            seg = np.diff(long, axis=2)
            angles = np.unwrap(np.arctan2(seg[..., 0], seg[..., 2]), axis=2)
            bends = np.median(angles, axis=1)
            if same and prior.bend is not None:
                evidence = bends if known.all() and self.grasp is None else angles.reshape(-1, 3)
                bend = np.clip(prior.bend, evidence.min(axis=0), evidence.max(axis=0))
            else:
                bend = bends.min(axis=0)
        return _Fold(bend, target, inside, supported, distal)

    def _crossing(self, stamp, source, half, thumb, view):
        """Decide which fingertip approached during a two-track crossing.

        Coordinates are thumb-relative, in metres. Require a measured
        encounter, not just a label change or a drifting nearest tip.
        A short constant-velocity projection is used only to test order.
        """
        if len(self.hist) < 2 or self.hist[-2].projections is None or self.hist[-1].projections is None:
            return None
        first, last = self.hist[-2], self.hist[-1]
        channel = np.flatnonzero(self.ids == source)[0]
        if first.gap[channel] != 0.:
            return None
        dt = last.stamp-first.stamp
        if dt <= 0. or not 0. < stamp-last.stamp <= stamp-first.stamp <= .20:
            return None
        pos = np.stack((first.projections, last.projections, self.pixels))
        a = pos[:, :, source]
        radius = half+thumb
        length = np.linalg.norm(a, axis=2)
        if not (np.all(length[0] < radius[source]) and
                np.all(length[1]-length[0] > half[source])):
            return None
        matches = []
        for j in self.ids:
            if j == source:
                continue
            diff = a - pos[:, :, j]
            near = np.linalg.norm(diff[2], axis=1)
            eye = near.argmin()
            if near[eye] >= max(half[source], half[j]):
                continue
            z = (view.primary_z, view.colour_z)[eye]
            if not abs(z[LONG_TIPS[j]]-z[LONG_TIPS[source]]) < thumb:
                continue
            other = np.linalg.norm(pos[:, :, j], axis=2)
            future = diff[1]+(diff[1]-diff[0])*(stamp-last.stamp)/dt
            if (np.all(other[0] > radius[j]) and np.all(other[1] < other[0])
                    and future.mean(0) @ diff[2].mean(0) < 0.):
                matches.append(j)
        return matches[0] if len(matches) == 1 else None

    def _associate(self, view, xy, uv, half, thumb, source, prior, projection):
        """Associate displaced chains without changing the palm registration."""
        ids, tips = self.ids, LONG_TIPS
        if source not in ids:
            return view, xy, uv, source

        def exchange(a, b, reach):
            crossed = np.linalg.norm(a-b[::-1], axis=1)
            straight = np.linalg.norm(a-b, axis=1)
            return np.all(crossed < reach) and np.sum(crossed**2) < np.sum(straight**2)

        def order(a, b):
            points = np.arange(21)
            # Move the entire chain for differencing. Otherwise the
            # first segment spans two fingers and invents a knuckle bend.
            ends = tips[[a, b], None]+np.arange(-3, 1)
            points[ends] = ends[::-1]
            channels = np.arange(len(ids))
            pair = np.flatnonzero((ids == a) | (ids == b))
            channels[pair] = pair[::-1]
            return points, channels

        # Keep the anatomical finger through a continuous opposition.
        k = source
        if self.swap is not None and self.swap[0] == source:
            k = self.swap[1]
        elif prior is not None and prior.digit != source and prior.digit in ids:
            pair = [prior.source, source]
            if source == prior.source or exchange(prior.offsets[pair], xy[tips[pair]], half[pair]+thumb):
                k = prior.digit
        if k != source:
            p, q = order(k, source)
            view = view._replace(hand=view.hand[p], primary_z=view.primary_z[p],
                                 distal=view.distal[q])
            xy = xy[p]

        # The colour labels may exchange earlier or later. Move the depth,
        # interval and visible slit with their own observed image chain.
        j = np.linalg.norm(uv[tips]-uv[4], axis=1).argmin()
        if j in ids and j != k:
            pair = [k, j]
            channel = np.flatnonzero(ids == j)[0]
            a = xy[tips[pair]]
            b = uv[tips[pair]]-uv[4]
            matched = (view.named[channel]
                       and np.all(np.linalg.norm(a-b, axis=1) > half[pair])
                       and exchange(a, b, half[pair]))
            # In profile, roots may coincide in the image. The projected
            # palm gives their order along the viewing axis. Use it only
            # for an exchange confirmed by separated PIP depth returns
            # at both sets of pixels; an isolated nearest tip is ambiguous.
            ordered = False
            if (not view.named[channel] and source == k and prior is None
                    and exchange(a, b, half[pair]+thumb)):
                _, view_axis = _normalize(np.cross(projection[:, 0], projection[:, 1]))
                f, g = tips[pair]
                base = (view.hand[f-3]-view.hand[g-3]) @ view_axis
                middle = (view.hand[f-2]-view.hand[g-2]) @ view_axis
                incoming = view.primary_z[f-2]-view.primary_z[g-2]
                colour = view.colour_z[f-2]-view.colour_z[g-2]
                direction = np.sign(base)
                ordered = (abs(base) > max(half[pair]) and middle*direction > 0.
                           and -incoming*direction > half[pair].sum()
                           and colour*direction > half[pair].sum())
            # A labelled RGB-D contact may precede a usable 3-D mesh.
            # If both tips exchange projections while that same measured
            # contact persists, relabel the incoming mesh, not the contact.
            continuing = (matched and source == k and prior is None and self.hist
                          and self.last[channel] == view.measured[channel] == 0.
                          and not view.slit[channel] and np.count_nonzero(view.measured == 0.) == 1)
            if ordered or continuing:
                p, q = order(k, j)
                view = view._replace(hand=view.hand[p], primary_z=view.primary_z[p],
                                     distal=view.distal[q])
                xy, k = xy[p], j
            elif (source != k and j == source) or matched:
                p, q = order(k, j)
                uv = uv[p]
                view = view._replace(colour=view.colour[p], colour_z=view.colour_z[p],
                                     measured=view.measured[q], bounds=view.bounds[q],
                                     named=view.named[q], slit=view.slit[q])
        return view, xy, uv, k

    def _shared_opposition(self, view, primary, pitch, stamp):
        """Test each observed long finger before assigning a single contact patch.

        The colour and primary tracks share relative depths. Use the measured
        range difference on the same track as the projected displacement.
        """
        tips = self.tips[:-1]
        radius = self.band[:-1]
        projected = np.linalg.norm(self.pixels[:, self.ids], axis=2)
        z = np.array([view.primary_z, view.colour_z])
        dz = z[:, tips]-z[:, 4:5]
        # The registered depth sampler covers a 5 x 5 pixel neighbourhood.
        extent = np.maximum(0., projected-2.*pitch)
        distance = np.hypot(extent, np.where(np.isfinite(dz), dz, np.inf))
        witnessed = distance.min(axis=0) < self.span
        colour = np.linalg.norm(view.colour[tips]-view.colour[4], axis=1)

        # Without a visible slit, compare both observations at one
        # resolution. Both openings must exceed twice the larger
        # mesh/depth discrepancy. A moving aperture need not be constant.
        measured = np.nan_to_num(view.measured)
        width = np.minimum(pitch, np.minimum(view.distal, measured))
        error = np.abs(view.distal-measured)
        available = ~view.slit
        if self.last_opening is not None:
            last_width, last_error = self.last_opening
            tolerance = .5*np.minimum(width, last_width)
            available &= (tolerance <= 0.) | (np.maximum(error, last_error) > tolerance)
        self.last_opening = width, error
        close = available & witnessed & (colour < self.span) & (extent[1] < self.span)
        confirmed = close & (primary < self.span) & (view.distal < radius)
        near = close & confirmed.any()

        # At least one finger must be close in both reconstructions.
        # Require two observations for a new neighbour. After a history
        # break accept only independently corroborated pairs.
        present = near & self.joining if self.hist else confirmed
        self.joining = near
        # A tip hidden by its neighbours can shift by one distal radius.
        # No return can sustain a contact on its own beyond the history.
        same = available & (colour < self.span+radius) & (projected[1] < self.span+radius)
        matched = (primary < 2.*self.span) & (view.distal < self.span)
        seen = witnessed & (matched | confirmed.any())
        present |= self.group & same & (seen | (stamp-self.last_witness <= .20))
        if present.sum() < 2 or self.grasp is not None:
            self.group.fill(False)
        else:
            self.group = present
            self.last_witness[present & seen] = stamp
        return self.group

    def _overlap(self, view, observation, stamp):
        """Resolve shared contacts before single-pair identity or finger swaps."""
        prior, self.patch = self.patch, None
        swap, self.swap, self.pixels = self.swap, None, None
        ids = self.ids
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
        source = within[0] if unique else distance.argmin()
        # Weak-perspective scale from the whole hand stays usable edge-on.
        design = human-human.mean(axis=0)
        projection = np.linalg.lstsq(design, xy-xy.mean(axis=0), rcond=None)[0]
        scale = np.linalg.norm(projection)/np.sqrt(2.)
        if scale <= 0.:
            return view, empty, empty, empty
        xy, uv = (xy-xy[4])/scale, (uv-xy[4])/scale
        offsets = xy[tips]
        self.pixels = np.stack((offsets, uv[tips]-uv[4]))
        if "visible_slit" in observation["rgbd_fingers"]:
            group = self._shared_opposition(view, distance[ids], 1./scale, stamp)
            if group.any():
                self.contact_anchor = None
                return view, empty, empty, group
        else:
            self._clear_group()
        if not unique and prior is None and (len(within) or view.named.all()):
            return view, empty, empty, empty
        if (unique and source in ids and np.linalg.norm(offsets[source]) < span[source]
                and not view.slit[np.flatnonzero(ids == source)[0]]):
            if swap is not None and self.hist and swap[0] == source:
                self.swap = swap
            else:
                approaching = self._crossing(stamp, source, half, thumb, view)
                if approaching is not None:
                    self.swap = (source, approaching)
        k = source
        recent = prior is not None and prior.observed >= self.hist[0].stamp
        colour_span = np.linalg.norm(uv[tips]-uv[4], axis=1)
        continuing = (recent and len(within) <= 1 and source == prior.source
                      and (np.linalg.norm(offsets[source]) < 2.*thumb
                           or (colour_span.argmin() == prior.digit and colour_span.min() < span[source])))
        if continuing or (unique and np.linalg.norm(offsets[source]) < span[source]):
            view, xy, uv, k = self._associate(view, xy, uv, half, thumb, source, prior, projection)
        f = tips[k]
        j = tips[np.linalg.norm(uv[tips]-uv[4], axis=1).argmin()]
        extent = np.linalg.norm([xy[f], uv[j]-uv[4], uv[4], xy[f]-uv[j]], axis=1)
        primary, depth = view.primary_z, view.colour_z
        width = span[source]
        near = shared = empty
        # In profile the colour track can relabel a single visible patch
        # while the same anatomical chain is still the only one curling
        # to the thumb. Require fresh depth at the patch and its two
        # supporting joints. This branch may neither initiate a contact
        # nor transfer it to another finger.
        if (prior is not None and prior.digit == k and k in ids and j != f
                and "visible_slit" in observation["rgbd_fingers"]):
            channel = np.flatnonzero(ids == k)[0]
            if (self.last[channel] == 0. and not view.slit[channel]
                    and not np.any(view.slit & (tips[ids] == j))
                    and distance[source] < 2.*thumb and extent[0] < 2.*thumb
                    and np.all(np.delete(distance, source) > distance[source]+width)
                    and view.distal[channel] < thumb
                    and abs(primary[3]-primary[f-1]) < thumb
                    and abs(primary[4]-depth[4]) < thumb
                    and np.hypot(extent[1], depth[4]-depth[j]) < thumb):
                self.patch = _Patch(k, source, j, offsets, stamp)
                view = view._replace(named=view.named & (tips[ids] != j), pad_pair=channel)
                return view, empty, empty, ids == k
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
            # One keypoint may have no depth while its opposite view
            # samples the same pad. Require an isolated primary tip,
            # both image tracks on entry and actual surface depths.
            # Neither a projected crossing nor a missing range suffices.
            channel = candidate.argmax()
            if (not view.named[channel] and extent[2] < width
                    and "visible_slit" in observation["rgbd_fingers"]):
                cross = np.hypot(np.linalg.norm(xy[f]-uv[4]), primary[f]-depth[4])
                agreed = (j == f and np.hypot(extent[1], depth[f]-depth[4]) <
                          (width if k != source else thumb))
                tracked = continuing and prior.digit == k
                isolated = (extent[0] < half[source] and
                            np.all(np.linalg.norm(np.delete(offsets, source, axis=0), axis=1) > width))
                direct = (isolated and cross < thumb
                          and (agreed or (tracked and abs(primary[3]-primary[f-1]) < width)))
                # Bridge missing depth only within the original history
                # window. A prediction can never renew its own timestamp.
                partial = (tracked and self.last[channel] == 0.
                           and (cross < width or not np.isfinite(cross)))
                if direct or partial:
                    self.patch = _Patch(k, source, j if agreed else None, offsets,
                                        stamp if direct else prior.observed)
                    return view._replace(pad_pair=channel), empty, empty, candidate
            # Separate distal joints and agreement at the thumb must
            # corroborate the primary tip. One skin return is insufficient.
            supported = (extent[2] < thumb and np.linalg.norm(xy[3]-xy[f-1]) > width
                         and abs(primary[3]-primary[f-1]) < thumb)
            separation = np.hypot(extent[0], primary[4]-primary[f])
            seen = unique and abs(primary[4]-depth[4]) < thumb and separation < thumb
            partial = (prior is not None and prior.digit == k and prior.observed >= self.hist[0].stamp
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

    def _rolling_contact(self, view, a, b, depth_delta, stamp):
        """Can a bending finger still be touching despite a displaced tip landmark?"""
        anchor = self.contact_anchor
        k = anchor.digit
        if (not self.supported_contact[k] or view.slit[k] or not view.named[k]
                or self.swap is not None or np.any((self.ids != k) & (view.measured == 0.))):
            return False
        # The same pair must be isolated in both tracks. An approaching
        # neighbour can be a finger change, even on a four-finger robot.
        x, y = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
        near = np.minimum(x, y) < self.span
        if not near[k] or np.count_nonzero(near) != 1:
            return False
        radius, thumb = self.band[k], self.band[-1]
        angle = _middle_angle(view.hand[self.human[k]])
        sweep = 2.*self.to_tip[k]*abs(np.sin(.5*(angle-anchor.middle)))
        if sweep <= radius:
            return False
        # Project the shorter thumb-to-tip vector on the longer one. A
        # separation supported in both reconstructions ends the contact.
        common = (a[k] @ b[k])/max(x[k], y[k], 1.e-9)
        tip = self.tips[k]
        partial = not np.isfinite([view.primary_z[tip], view.colour_z[tip]]).all()
        if not np.isfinite(depth_delta[k]):
            return partial and stamp-anchor.observed <= .20
        if common >= thumb or depth_delta[k] >= self.span[k]:
            return False
        # With two depth tracks require a disagreement of at least one
        # distal half-length and corroboration at the tips, not the hinges.
        return partial or (np.linalg.norm(a[k]-b[k]) > radius and
                           depth_delta[k] < thumb and view.distal[k] < radius)

    def _aperture(self, view, observation, near, shared, depth_contact, stamp):
        human, photo, distal = view.hand, view.colour, view.distal
        measured, bounds, labelled, slit = view.measured, view.bounds, view.named, view.slit
        lo, upper = bounds.T
        hi = np.where(np.isnan(upper), np.inf, upper)
        tips = self.tips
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
        if (self.contact_anchor is not None and self.hist and "visible_slit" in observation["rgbd_fingers"]
                and view.primary_z.shape == view.colour_z.shape == (21,)):
            # A bent pad can move one projected tip to the far edge of
            # the silhouette. Only continue an established contact when
            # the two tip vectors disagree and measured depths still
            # support one surface. A slit always wins below.
            p, c = view.primary_z[tips], view.colour_z[tips]
            depth_delta = np.fmin(abs(p[:-1]-p[-1]), abs(c[:-1]-c[-1]))
            same_depth = np.where(np.isfinite(depth_delta), depth_delta, np.inf) < self.band[:-1]
            radius, thumb = self.band[:-1], self.band[-1]
            held = (np.arange(len(slit)) == self.contact_anchor.digit) & (self.last == 0.) & ~slit
            conflict = np.linalg.norm(a-b, axis=1) > radius
            merged |= (held & same_depth & (np.linalg.norm(a, axis=1) < thumb)
                       & (close < radius+thumb) & (distal < radius) & conflict)
            # A curling pair can expose the backs of the tips at different
            # ranges. Check both distal joints independently. Corroboration
            # here is for the already touching pair only. Neither a slit
            # nor a separate, consistently measured opening can be bridged.
            pj, cj = view.primary_z[tips-1], view.colour_z[tips-1]
            joints = np.maximum(abs(pj[:-1]-pj[-1]), abs(cj[:-1]-cj[-1]))
            footprint = ((np.linalg.norm(a, axis=1) < radius+thumb) &
                         (np.linalg.norm(b, axis=1) < 2.*thumb))
            if np.count_nonzero(footprint) == 1:
                supported = np.where(np.isfinite(joints), joints, np.inf) < radius
                depth_contact = depth_contact | (held & footprint & supported & (distal < radius) & conflict)
            if self._rolling_contact(view, a, b, depth_delta, stamp):
                depth_contact = depth_contact | held
            # A previously hidden tip can reappear next to the thumb in
            # colour while the mesh is still extended. Include zero in the
            # first uncertain interval. A second observation of a gap or
            # a visible slit retains the measured positive lower bound.
            prev = self.hist[-1].projections
            if prev is not None and self.pixels is not None:
                span = radius+thumb
                before = np.linalg.norm(prev[:, self.ids], axis=2).min(axis=0)
                now = np.linalg.norm(self.pixels[:, self.ids], axis=2)
                returning = (held & (before > 2.*span) & (now[0] > 2.*span)
                             & (now[1] < span) & (np.linalg.norm(b, axis=1) < span)
                             & (distal > span) & (lo > 0.) & (lo < radius))
                lo = np.where(returning, 0., lo)
                measured = np.where(returning, np.nan, measured)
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
        # A tracked contact can momentarily lose its second depth bound.
        # Require an isolated, stationary projected pair on the same track.
        # Use the same short conflict window as for a missing pad point.
        obscured = uncertain_opening = False
        if (self.pixels is not None and self.hist and self.hist[-1].projections is not None
                and self.swap is None and not self.group.any() and "visible_slit" in observation["rgbd_fingers"]):
            footprint = np.linalg.norm(self.pixels[1, self.ids], axis=1)
            j = self.contact_anchor.digit if self.contact_anchor is not None else footprint.argmin()
            shift = np.linalg.norm(self.pixels[1, j]-self.hist[-1].projections[1, j])
            isolated = np.all((self.ids == j) | (footprint-footprint[j] > self.band[:-1]))
            depth = view.colour_z[tips[j]]-view.colour_z[4]
            same = (labelled[j] and np.count_nonzero(footprint < self.span) == 1) or (
                isolated and np.isfinite(depth) and np.hypot(footprint[j], depth) < self.span[j])
            stable = (k is None or k == j) and same and shift < self.band[j]
            anchored = self.contact_anchor is not None and self.supported_contact[j]
            if (stable and labelled[j] and (anchored or self.hist[-1].observed_zero[j])
                    and isolated and not slit[j] and not np.any(measured == 0.)
                    and np.hypot(footprint[j], depth) < self.span[j]):
                # Check registered surface range on the same image ray.
                # A single isolated patch supports a previous direct zero
                # even when it has not passed the three-sample median yet.
                if lo[j] == 0. and not np.isfinite(hi[j]) and footprint[j] < self.band[-1]:
                    measured[j] = hi[j] = 0.
                elif anchored and 0. < measured[j] < self.band[j] and distal[j] > 2.*measured[j]:
                    lost_primary = not np.isfinite(view.primary_z[tips[j]]-view.primary_z[4])
                    angle = _middle_angle(view.hand[self.human[j]])
                    sweep = 2.*self.to_tip[j]*abs(np.sin(.5*(angle-self.contact_anchor.middle)))
                    if ((lost_primary and distal[j] > self.span[j])
                            or (near[j] and close[j] < self.span[j] and sweep > self.band[j])):
                        k, uncertain_opening = j, True
            if (stable and lo[j] == 0. and not np.isfinite(hi[j])
                    and footprint[j] < self.band[-1]):
                if self.contact_anchor is not None and self.supported_contact[j]:
                    k, obscured = j, True
                elif (0. < self.last[j] < self.band[j] and labelled[j] and isolated
                      and np.isfinite(depth) and np.hypot(footprint[j], depth) < self.span[j]
                      and distal[j] > self.span[j] and not np.any(measured == 0.)):
                    # An isolated open pair lost its upper bound. The same
                    # short conflict window may keep the previous *positive*
                    # gap, never turn a hidden opening into a contact.
                    start = prior[1] if prior is not None and prior[0] == j else stamp
                    self.depth_conflict = j, start
                    if start >= self.hist[0].stamp:
                        hi[j] = self.last[j]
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
            lost = ((obscured or (view.pad_pair == k and distal[k] == 0.))
                    and not np.isfinite(hi[k]) and lo[k] == 0.
                    and self.supported_contact[k]
                    and not np.any(measured == 0.))
            if ambiguous or lost or uncertain_opening:
                start = prior[1] if prior is not None and prior[0] == k else stamp
                self.depth_conflict = k, start
                # Missing data cannot renew this window or start a pinch.
                if start >= self.hist[0].stamp:
                    lo[k] = 0.
                    conflict[k] = True
                    if lost:
                        hi[k], labelled[k] = 0., True
        return np.where(conflict, np.nan, measured), lo, hi, labelled

    def _opposition(self, view, human, colour, known, gap, stamp):
        # Maintain an identified contact when its fingertip disappears
        # behind another digit. Never create contact from missing depth.
        anchor, self.contact_anchor = self.contact_anchor, None
        if self.pixels is None or not self.hist:
            return None
        ids = self.ids
        thumb = .5*(_centre(human[1:5])+_centre(colour[1:5]))
        # Establish human contact before the robot can arrive. The
        # latter independently decides when to start tracking bends.
        current = np.flatnonzero(known & (gap == 0.) & ~view.slit)
        if len(current) == 1 and self.last[current[0]] == 0.:
            k = current[0]
            same = anchor is not None and anchor.digit == k
            middle = anchor.middle if same else _middle_angle(view.hand[self.human[k]])
            # Inferred contact during depth loss cannot renew its own clock.
            tip = self.tips[k]
            seen = any(np.isfinite(z[tip]-z[4]) for z in (view.primary_z, view.colour_z))
            observed = stamp if seen or not same else anchor.observed
            self.contact_anchor = _Contact(k, thumb, observed, middle)
            return None
        if anchor is None or self.swap is not None or view.slit.any():
            return None
        k = anchor.digit
        tip = self.tips[k]
        if (self.last[k] != 0. or
                np.any(known & (gap == 0.) & (ids != ids[k]) & (view.distal < self.band[:-1]))):
            return None
        radius = self.band[k] + self.band[-1]
        p, c = view.primary_z, view.colour_z
        if not (abs(p[4]-c[4]) < self.band[-1] and
                np.linalg.norm(thumb-anchor.thumb) < radius):
            return None
        projected = np.linalg.norm(self.pixels[:, ids], axis=2)
        nearest = projected.min(axis=0)
        ambiguous = np.any((nearest < self.band[:-1]+self.band[-1]) & (ids != ids[k]))
        lost = not np.isfinite([p[tip], c[tip]]).all()
        outside = np.max(projected[:, k]) > radius
        # A well observed, consistently opening pair releases even
        # with the thumb at rest. An overlap needs live optical support.
        front = projected[:, k].min() < self.band[-1]
        others = self.tips[:-1]
        ref, reach = self.open_tips, self.to_tip
        moved = np.minimum(np.linalg.norm(human[others]-ref, axis=1),
                           np.linalg.norm(colour[others]-ref, axis=1))
        obstructed = np.any((moved > reach) & (ids != ids[k]))
        if not ((outside and lost and obstructed) or ((outside or front) and ambiguous)):
            return None
        # The visible middle joint needs to be able to reach the thumb
        # even when the distal chain itself has lost its depth.
        extent = reach[k] + radius
        rays = np.array([view.hand, view.colour])
        visible = np.isfinite([p[tip-2], c[tip-2]])
        supports = np.any(visible & (np.linalg.norm(rays[:, tip-2]-rays[:, 4], axis=1) < extent))
        if supports or nearest.min() < radius:
            anchor = anchor._replace(observed=stamp)
        elif stamp-anchor.observed > .20:
            return None
        self.contact_anchor = anchor
        return k

    def observe(self, points, observation, stamp):
        fold = None
        while self.hist and stamp-self.hist[0].stamp > .20:
            self.hist.popleft()
        human = np.asarray(points, dtype=float)
        points, aperture, bounds, known, slit = self._rgbd(observation)
        distal = self._pairs(observation.get("distal_surface_gaps_m"))
        if np.shape(human) != (21, 3) or not np.isfinite(human).all():
            raise ValueError("指端网格与手部关节不匹配")
        if not self.hist:
            self.patch = None
            self._clear_group()
        primary = np.asarray(observation.get("primary_surface_depths_m"), dtype=float)
        depth = np.asarray(observation.get("surface_depths_m"), dtype=float)
        # Colour rays and the hand model use the same relative
        # depths. Reject the direction of a thumb segment that
        # shrank below half its calibrated length in 3D.
        thumb_resolved = np.linalg.norm(points[4]-points[3]) >= self.band[-1]
        view = _View(human, points, primary, depth, distal, aperture, bounds, known, slit)
        primary_anchors, colour_anchors = human, points
        view, near, shared, depth_contact = self._overlap(view, observation, stamp)
        if self.pixels is None:
            self._clear_group()
        human, points, distal, slit = view.hand, view.colour, view.distal, view.slit
        primary, depth = view.primary_z, view.colour_z
        aperture, lo, hi, known = self._aperture(view, observation, near, shared, depth_contact, stamp)
        human = self.palm.register(human, primary_anchors)[0] @ self.basis
        gap = np.where(np.isfinite(aperture), aperture, np.clip(self.last, lo, hi))
        palm = self.palm.register(points, colour_anchors)[0] @ self.basis
        # A tip curled back into the palm can share the foreground with
        # a thumb that is still beyond the knuckles. Preserve its motion
        # and lower clearance bound, but do not steer the thumb toward it.
        z = np.stack((human[:, 2], palm[:, 2]))
        root, hinge, _, end = z[:, self.human[:-1]].transpose(2, 0, 1)
        row = root.mean(axis=1, keepdims=True)
        returned = (end < np.maximum(root, row)) & (end < hinge)
        ahead = z[:, 4:5] > np.maximum(row, end)
        tips = self.tips[:-1]
        apart = ((np.linalg.norm(view.hand[tips]-view.hand[4], axis=1) > self.span) &
                 (np.linalg.norm(view.colour[tips]-view.colour[4], axis=1) > self.span))
        free = (np.all(returned & ahead, axis=0) & (distal > 0.) & (gap < self.span)
                & ~slit & ~self.group & ~self.supported_contact & ((view.measured != 0.) | apart))
        hi[free] = np.inf
        if self.patch is not None and self.patch.digit in self.ids and free[self.patch.digit]:
            self.patch = None
        if self.contact_anchor is not None and free[self.contact_anchor.digit]:
            self.contact_anchor = None
        hidden = None
        if "visible_slit" in observation["rgbd_fingers"]:
            hidden = self._opposition(view, human, palm, known & ~free, gap, stamp)
        if hidden is not None:
            gap[hidden] = lo[hidden] = hi[hidden] = 0.
            known[hidden] = True
            view = view._replace(pad_pair=hidden)
        facing = _facing(human[self.human])
        if thumb_resolved:
            facing = np.where(depth_contact, facing, .5*(facing+_facing(palm[self.human])))
        x = human[self.human].copy()
        if hidden is not None:
            x[hidden] = self.hist[-1].points[hidden]
        elif self.pixels is not None:
            # Keep three segments from the same calibrated chain. Only
            # substitute for an extended mesh when the colour chain has
            # depth at both the middle joint and the contacting tip.
            fingers = self.tips[:-1]
            span = self.band[:-1]+self.band[-1]
            colour_distance = np.linalg.norm(view.colour[fingers]-view.colour[4], axis=1)
            primary_distance = np.linalg.norm(view.hand[fingers]-view.hand[4], axis=1)
            far = primary_distance > span
            # The colour hand shares its relative z with the primary
            # reconstruction. At a supported zero gap, check the measured
            # surface depth before switching back to an extended chain.
            ray = np.linalg.norm(self.pixels[1, self.ids], axis=1)
            measured = np.hypot(ray, depth[fingers]-depth[4])
            coherent = (np.isfinite(measured) & (np.nan_to_num(measured) < span)
                        & (colour_distance < 2.*span)
                        & (primary_distance-colour_distance > self.band[:-1]))
            front = (colour_distance < span) | coherent
            seen = np.isfinite(depth[fingers-2]) & np.isfinite(depth[fingers])
            replace = np.flatnonzero(front & far & seen & known & (gap == 0.) & ~slit & (distal > span))
            for k in replace:
                x[k] = palm[self.human[k]]
        missing = ~known | ~np.isfinite(hi)
        self.last = gap.copy()
        poses = (human[self.human], palm[self.human])
        self.hist.append(_Sample(stamp, x, gap, facing, distal, poses, self.pixels,
                                 view.named & (view.measured == 0.) & ~view.slit))
        # Measure history against the current pose per digit. Using a
        # lagged centre here rejects the leading frame of a fast bend.
        samples = np.array([v.points for v in self.hist])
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
        gap = np.median([v.gap for v in recent], axis=0)
        if self.supported_contact.any():
            # Preserve the median through one inconsistent depth return
            # inside a held, overlapping footprint. A visible slit, a
            # sustained opening or separated chains release immediately.
            uncertain = self.supported_contact & near & ~slit & (gap == 0.) & (distal < self.span)
            lo = np.where(uncertain, 0., lo)
        gap = np.clip(gap, np.minimum(distal, lo), np.maximum(distal, hi))
        # Respect the visible slit even if the median still contains
        # the preceding contact. Other positive bounds cancel closing travel.
        gap = np.where((lo > gap) & (slit | (gap == 0.)), lo, gap)
        facing = np.median([v.facing for v in recent], axis=0)
        distal = np.median([v.distal for v in recent], axis=0)
        tracks = np.median([v.poses for v in recent], axis=0)
        if len(recent) == 1:
            # A broken image track invalidates its angles. A thumb
            # already under fingers stays inside until the current
            # geometry shows an opening. Refit the bend from scratch.
            if self.grasp is not None and self.grasp.inside:
                self.grasp = self.grasp._replace(bend=None)
            else:
                self.grasp = None
        # Start to release as soon as the current tips clearly extend.
        current = np.asarray(poses)[:, :-1]
        extended = not _group_return(current[:, :, 3, 2]-current[:, :, 0, 2])
        outside = self.grasp is not None and self.grasp.inside is not None and not self.grasp.inside
        # One digit can extend before the median tip leaves the palm.
        # Only override the group history if BOTH current reconstructions
        # put that same tip a pad radius beyond its PIP and its root.
        beyond = current[:, :, 3, 2] - current[:, :, :2, 2].max(axis=2)
        straight = np.all(beyond > self.band[:-1], axis=0)
        if not (outside and (extended or straight.any())):
            # A tucked thumb can remain tucked on release. Re-evaluate the
            # actual pocket as soon as all long digits clearly extend.
            fresh = self.grasp is None or (self.grasp.bend is not None and straight.all())
            fold = self._fold(np.asarray(poses) if fresh else tracks, depth, known,
                              self.hist[-1].distal if fresh else distal)
        if fold is not None:
            self.fold_time = stamp
        elif outside and self.fold_time >= self.hist[0].stamp:
            # A tip can pass its base with the last joint still curled.
            # Bridge only a short disagreement in the existing window.
            if np.any(np.all(current[:, :, 3, 2] < current[:, :, 1, 2], axis=1)):
                fold = self.grasp
        if (fold is not None and fold.inside is not None and not fold.inside
                and self._distal_opposition(poses, known & ~missing, gap, distal)):
            # One thumb cannot wrap the knuckles and independently oppose a tip.
            # The other digits retain their individual curls, including a full curl.
            fold = None
        self.grasp = fold
        # Classify the observed work surface before selecting robot fingers.
        side = (facing < 0.) & (distal < self.span) & ~missing
        side &= ~slit & ~self.group
        if self.supported_contact.any():
            # Choose the face BEFORE reading its gap. A deflected normal
            # must not replace a held zero aperture by a shaft distance.
            side &= ~self.supported_contact
        gap = np.where(missing, lo, np.where(side, distal, gap))
        k = view.pad_pair
        if k is not None and not missing[k] and gap[k] < self.span[k]:
            # An observed zero upper bound still holds after choosing the
            # pad. An oblique mesh estimate must not reopen that pair.
            if side[k] and hi[k] == 0.:
                gap[k] = 0.
            side[k] = False
            if slit[k] or gap[k] == 0. or distal[k] == 0.:
                # The current pair has contact evidence or a visible slit.
                # A different digit outside the attraction span in both
                # reconstructions and the mesh can only repel the thumb.
                fingers, thumb = self.tips[:-1], self.tips[-1]
                primary_span = np.linalg.norm(view.hand[fingers]-view.hand[thumb], axis=1)
                colour_span = np.linalg.norm(view.colour[fingers]-view.colour[thumb], axis=1)
                apart = np.minimum(primary_span, colour_span)-self.band[:-1]-self.band[-1]
                missing |= ((self.ids != self.ids[k]) & (gap < self.span) & ~slit & (apart >= self.span)
                            & (distal >= self.span))
        if depth.shape == primary.shape == (21,):
            links = self.human[:-1, 1:]
            known = known | (np.isfinite(depth[links]).any(1) & np.isfinite(primary[links]).any(1))
        # Only evidence from the human stream may carry a previous facing
        # relation through occlusion. Robot contact is checked later, in IK.
        self.supported_contact = (gap == 0.) & ~missing & ~side & ~slit
        return Intent(x, gap, ~side, missing, known, fold, self.contact_anchor)

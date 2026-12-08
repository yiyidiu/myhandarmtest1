"""Identify an isolated pinch from measured fingertips on either side of the hand."""
from collections import deque
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment


ROOTS = np.array([5, 9, 13, 17])
TIPS = ROOTS + 3
PALM = [0, 5, 9, 13, 17]
VIEW_FIELDS = (('image_landmarks_px', 'surface_depths_m'),
               ('primary_image_landmarks_px', 'primary_surface_depths_m'))
PROFILE_FORMAT = 'left_pinch_palm_width_v1'


def load_pinch_profile(path):
    if not path:
        return None
    profile = json.loads(Path(path).expanduser().read_text())
    if not isinstance(profile, dict) or profile.get('format') != PROFILE_FORMAT:
        raise ValueError('左手捏合标定文件的格式不正确')
    references = np.asarray([profile.get(name) for name in ('index', 'middle', 'ring')], dtype=float)
    if references.shape != (3, 21, 3) or not np.isfinite(references).all():
        raise ValueError('标定文件需要三组完整的掌部局部坐标')
    widths = np.linalg.norm(references[:, 5]-references[:, 17], axis=1)
    if np.any(abs(widths-1.) > .05):
        raise ValueError('标定文件的坐标必须按掌宽归一化')
    return references


def visible_pair(observation, pixel_key, depth_key, tracking=False):
    xy = np.asarray(observation.get(pixel_key), dtype=float)
    depth = np.asarray(observation.get(depth_key), dtype=float)
    if xy.shape != (21, 2) or depth.shape != (21,) or not np.isfinite(xy).all():
        return None
    size = max(np.linalg.norm(xy[9]-xy[0]), np.linalg.norm(xy[5]-xy[17]), 1.)
    gap = np.linalg.norm(xy[TIPS]-xy[4], axis=1)/size
    first, second = np.argsort(gap)[:2]
    if tracking:
        # Only a previously identified contact may use this partial view.
        return (xy, depth, int(first)) if first < 3 and gap[first] < .60 else None
    if first == 3 or gap[first] >= .22 or gap[second]-gap[first] <= .15:
        return None
    # Exclude the thumb resting across a knuckle and tightly folded bystanders.
    root = ROOTS[first]
    knuckle = np.linalg.norm(xy[root+1:root+3]-xy[4], axis=1).min()/size
    if knuckle < .25 and knuckle+.06 < gap[first]:
        return None
    return xy, depth, int(first)


def contact_patch(view):
    """Palm-scaled image offsets, plus depth relative to the thumb and wrist."""
    if view is None:
        return None
    xy, depth, source = view
    scale = max(np.linalg.norm(xy[9]-xy[0]), np.linalg.norm(xy[5]-xy[17]), 1.)
    rays = np.column_stack(((xy-xy[4])/scale, depth-depth[4], depth-depth[0]))
    joints = ROOTS[:, None]+np.arange(1, 4)
    pair = rays[np.r_[0, 2, 3, ROOTS[source], joints[source]]]
    return pair, np.delete(rays[joints], source, axis=0)


def coherent_depth_motion(difference):
    # Missing samples provide no evidence of movement along the viewing ray.
    difference = np.where(np.isfinite(difference), difference, 0.)
    return (np.sum(difference > .018, axis=-1) >= 2) | (np.sum(difference < -.018, axis=-1) >= 2)


def tracked_contact(reference, current, recent):
    """Return (consistent contact shape, supported by current depth)."""
    delta = current-reference
    motion = np.linalg.norm(delta[:, :2], axis=1)
    dz = current[-1, 2]
    if (coherent_depth_motion(delta[:, 2]) or coherent_depth_motion(delta[1:, 3])
            or (np.isfinite(dz) and abs(dz) >= .018)):
        return False, False
    # MCP, PIP and DIP remain measurable even if the projected thumb tip
    # misses the skin. Compare them relative to an independently sampled wrist.
    by_wrist = np.nan_to_num(np.abs(delta[3:6, 3]), nan=np.inf) < .012
    by_thumb = np.nan_to_num(np.abs(delta[4:6, 2]), nan=np.inf) < .012
    tight = motion.max() <= .13
    proximal = motion[:3].max() <= .13 and motion[4] <= .18
    knuckles = by_thumb.all() or by_wrist.sum() >= 2
    supported = (tight and np.isfinite(dz)) or (proximal and knuckles and motion[-1] <= .30)
    bridge = (not np.isfinite(dz) and recent and proximal and
              (by_thumb.any() or by_wrist.any() or motion[4:6].max() <= .15))
    return supported or bridge, supported


def joint_row_depth(views, projected, width, fallback):
    """Compare PIP surface depths across the hand without an absolute palm anchor."""
    pip = ROOTS+1
    differences = []
    for _, depth, bent in views:
        free = np.delete(depth[pip], bent)
        visible = free[np.isfinite(free)]
        if len(visible) >= 2 and np.isfinite(depth[pip[bent]]):
            differences.append((np.median(visible)-depth[pip[bent]])/width)
    if not differences:
        return fallback
    expected = np.array([np.median(np.delete(pose[pip, 2], f))-pose[pip[f], 2]
                         for f, pose in enumerate(projected)])
    error = np.median(np.abs(np.asarray(differences)[:, None]-expected), axis=0)
    first, second = np.argsort(error)[:2]
    return error if error[second]-error[first] > .08 else fallback


class SidePinchIdentity:
    """Use the selected operator profile, or learn references from clear frontal pairs after C."""
    def __init__(self, references=None):
        self.samples = [deque(maxlen=32) for _ in range(3)]
        self.references = np.zeros((3, 21, 3)) if references is None else references.copy()
        self.ready = np.full(3, references is not None, dtype=bool)
        self.interrupt()

    def interrupt(self):
        self.partner = None
        self.unresolved = 0
        self.contact_pixel = None
        self.evaluating_single_pair = False
        self.radial_patch = None
        self.patch_time = None
        self.pending_partner = None
        self.contact_reference = None
        self.same_pair_shape = False
        self.same_free_shapes = False
        self.partial_view = False

    def match(self, points, rotation, observation, capture=None):
        self.partial_view = False
        rotation = np.asarray(rotation, dtype=float)
        if (rotation.size != 9 or not np.isfinite(rotation).all() or
                float(observation.get('confidence', 0.)) < .65):
            self.interrupt()
            return None
        cross = points[5]-points[17]
        width = np.linalg.norm(cross)
        if width < 1e-5:
            self.interrupt()
            return None
        cross /= width
        forward = points[9]-points[0]
        forward -= cross*(cross @ forward)
        length = np.linalg.norm(forward)
        if length < 1e-5:
            self.interrupt()
            return None
        forward /= length
        basis = np.column_stack((cross, forward, np.cross(cross, forward)))
        camera = rotation.reshape(3, 3) @ basis
        frontal = abs(camera[2, 0]) < .65 and abs(camera[2, 2]) > .65
        if not frontal and abs(camera[2, 0]) < .75:
            self.interrupt()
            return None
        local = (points-points[PALM].mean(axis=0)) @ basis / width
        if camera[2, 0] < -.75 and self.ready.all():
            self.contact_reference = None
            self.same_pair_shape = self.same_free_shapes = False
            return self.thumb_side(local, camera, width, observation, capture)
        if self.radial_patch is not None:
            self.interrupt()
        auxiliary, primary = (visible_pair(observation, *fields) for fields in VIEW_FIELDS)
        reference = self.contact_reference
        estimate = self._identify(local, camera, width, frontal, auxiliary, primary)
        self.same_pair_shape = self.same_free_shapes = False
        if frontal or not self.ready.all():
            return estimate
        patches = tuple(contact_patch(view) for view in (auxiliary, primary))
        # Keep a measured contact through a label swap only while the visible
        # bent chain and thumb still occupy the original palm-relative position.
        if reference is not None:
            pair, old_patches, last_depth = reference
            free_depth_motion = False
            depth_supported = False
            for old, new, fields in zip(old_patches, patches, VIEW_FIELDS):
                if old is None:
                    continue
                if new is None:
                    new = contact_patch(visible_pair(observation, *fields, tracking=True))
                if new is None:
                    continue
                shape, free = new
                recent = capture is not None and last_depth is not None and 0 <= capture-last_depth <= .12
                consistent, supported = tracked_contact(old[0], shape, recent)
                if not consistent:
                    continue
                self.same_pair_shape = True
                cost = np.linalg.norm(free[:, None, :, :2]-old[1][None, :, :, :2], axis=3).max(axis=2)
                i, j = linear_sum_assignment(cost)
                if cost[i, j].max() <= .15:
                    self.same_free_shapes = True
                    depth_delta = free[i, :, 2:]-old[1][j, :, 2:]
                    thumb_relative, wrist_relative = depth_delta[:, :, 0], depth_delta[:, :, 1]
                    observed = np.where(np.isfinite(thumb_relative), thumb_relative, wrist_relative)
                    free_depth_motion |= bool(coherent_depth_motion(observed).any())
                if supported:
                    depth_supported = True
                    last_depth = capture
            new_partner = estimate is not None and estimate[1] != pair[1]
            if self.same_pair_shape and (depth_supported or not new_partner):
                self.partial_view = not depth_supported
                # The two estimators do not lose the same patches at the
                # same time. Fill a missing depth once from a matching view.
                for i, new in enumerate(patches):
                    if new is None:
                        continue
                    gap = new[0][-1, 2]
                    if np.isfinite(gap) and abs(gap) >= .018:
                        continue
                    old = old_patches[i]
                    if old is None:
                        if np.isfinite(gap):
                            old_patches[i] = new
                    elif np.max(np.linalg.norm(new[0][:, :2]-old[0][:, :2], axis=1)) <= .13:
                        depths = old[0][:, 2:]
                        np.copyto(depths, new[0][:, 2:], where=~np.isfinite(depths))
                self.same_free_shapes &= not free_depth_motion
                self.partner = pair[1]
                self.evaluating_single_pair = True
                self.contact_reference = (pair, old_patches, last_depth)
                return (estimate[0], pair[1]) if estimate is not None else pair
            self.same_pair_shape = self.same_free_shapes = False
        self.contact_reference = None
        if estimate is not None and any(p is not None and abs(p[0][-1, 2]) < .018 for p in patches):
            self.contact_reference = (estimate, list(patches), capture)
        elif (reference is not None and capture is not None and reference[2] is not None
              and capture-reference[2] > .12):
            self.interrupt()
            return None
        return estimate

    def _identify(self, local, camera, width, frontal, auxiliary, primary):
        views = [view for view in (auxiliary, primary) if view is not None]
        if not views:
            self.interrupt()
            return None
        measured = [(xy, d, s) for xy, d, s in views if np.isfinite(d[[4, TIPS[s]]]).all()
                    and abs(d[4]-d[TIPS[s]]) < .018]
        gaps = np.linalg.norm(local[TIPS]-local[4], axis=1)
        source, next_digit = np.argsort(gaps)[:2]
        if source == 3 or (not frontal and np.count_nonzero(gaps < .67) > 1):
            self.interrupt()
            return None
        if frontal:
            self.interrupt()
            # The auxiliary image and the 3-D fit are independent. Older
            # packets do not also contain the primary mesh's 2-D projection.
            if (auxiliary is not None and measured and all(s == source for _, _, s in views)
                    and gaps[source] < .40 and gaps[next_digit]-gaps[source] > .25):
                self.samples[source].append(local)
                if len(self.samples[source]) >= 3:
                    self.references[source] = np.median(self.samples[source], axis=0)
                    self.ready[source] = True
            return None
        if not self.ready.all():
            self.interrupt()
            return None
        self.evaluating_single_pair = True
        centers = [(.5*(xy[4]+xy[TIPS[s]])-xy[0])/max(np.linalg.norm(xy[9]-xy[0]), 1.)
                   for xy, _, s in (measured or views)]
        if len(centers) == 2 and np.linalg.norm(centers[0]-centers[1]) > .25:
            self.interrupt()
            self.evaluating_single_pair = True
            return None
        center = np.mean(centers, axis=0)
        continuous = self.contact_pixel is not None and np.linalg.norm(center-self.contact_pixel) < .18
        if not measured:
            # An isolated missing depth patch may preserve a visible pair for
            # one frame. A measured depth separation or an open image releases it.
            missing = all(not np.isfinite(d[[4, TIPS[s]]]).all() for _, d, s in views)
            if continuous and missing and self.unresolved == 0 and self.partner is not None:
                self.unresolved = 1
                return int(source), self.partner
            self.interrupt()
            self.evaluating_single_pair = True
            return None
        projected = self.references @ camera.T
        palm = (local @ camera.T)[PALM, :2]
        view_costs = [self.view_errors(xy, depth, digit, width, palm, projected) for xy, depth, digit in views]
        usable = [error for error in view_costs if error is not None]
        if not usable:
            self.interrupt()
            self.evaluating_single_pair = True
            return None
        free_error, depth_error = np.median(usable, axis=0).T
        # An edge-on MCP pixel often samples the nearer side of the palm.
        # Compare bones at the same joint level: their depth difference does
        # not depend on the translation estimated from those occluded roots.
        depth_error = joint_row_depth(views, projected, width, depth_error)
        thumb_error = np.linalg.norm(self.references[:, 4]-local[4], axis=1)
        # Silhouette of the remaining fingers, measured skin depths, and the
        # thumb's palm-local position each compare all three possible identities.
        errors = np.column_stack((free_error, depth_error, thumb_error))
        order = np.argsort(errors, axis=0)
        columns = np.arange(3)
        clear = errors[order[1], columns]-errors[order[0], columns] > .06
        votes = np.bincount(order[0, clear], minlength=3)
        # Both views project into the same RGB frame. When they disagree on
        # names, averaging their relabeled digit costs can cancel a measured
        # primary pair. Confirm its native geometry across consecutive frames.
        corroborated = False
        if primary is not None and primary[2] == source and gaps[source] < .60:
            xy, d, native = primary
            if np.isfinite(d[[4, TIPS[native]]]).all() and abs(d[4]-d[TIPS[native]]) < .018:
                native_errors = view_costs[-1]
                if native_errors is not None:
                    cues = (native_errors[:, 0].argmin(), native_errors[:, 1].argmin(), thumb_error.argmin())
                    corroborated = cues.count(source) >= 2
        repeated = corroborated and self.pending_partner == source
        self.pending_partner = int(source) if corroborated else None
        if votes.max() >= 2:
            self.partner = int(np.argmax(votes))
            self.unresolved = 0
        elif repeated:
            self.partner = int(source)
            self.unresolved = 0
        elif (self.partner is None and clear[2] and order[0, 2] == source and
              gaps[source] < .32 and all(s == source for _, _, s in views)):
            # At some angles the free fingers overlap. A tight native pair
            # that also matches this operator's thumb position can still start.
            self.partner = int(source)
            self.unresolved = 0
        elif continuous and self.partner is not None and votes[self.partner] and votes.max() <= 1:
            self.unresolved = 0
        else:
            self.unresolved += 1
            if self.unresolved > 2:
                self.interrupt()
                self.evaluating_single_pair = True
        if self.partner is not None:
            self.contact_pixel = center
        return (int(source), self.partner) if self.partner is not None else None

    def thumb_side(self, local, camera, width, observation, capture):
        """Acquire on an isolated RGB-D pair. Recheck its moving joints through tip occlusion."""
        xy = np.asarray(observation.get('primary_image_landmarks_px'), dtype=float)
        depth = np.asarray(observation.get('primary_surface_depths_m'), dtype=float)
        if (xy.shape != (21, 2) or depth.shape != (21,) or not np.isfinite(xy).all()
                or not np.isfinite(depth[4])):
            self.interrupt()
            return None
        gap = np.linalg.norm(local[TIPS]-local[4], axis=1)
        digit, next_digit = np.argsort(gap)[:2]
        size = max(np.linalg.norm(xy[9]-xy[0]), np.linalg.norm(xy[5]-xy[17]), 1.)
        pixel_rays = (xy-xy[4])/size
        image = np.linalg.norm(pixel_rays[TIPS], axis=1)
        dz = depth-depth[4]
        center = (xy[4]-xy[0])/size
        knuckles = np.linalg.norm(pixel_rays[ROOTS[digit]+np.array([1, 2])], axis=1)
        is_tip = knuckles.min() >= .25 or knuckles.min()+.06 >= image[digit]
        acquire = (digit < 3 and is_tip and gap[digit] < .60 and gap[next_digit]-gap[digit] > .20
                   and image[digit] < .32 and np.min(np.delete(image, digit))-image[digit] > .10
                   and np.isfinite(dz[TIPS[digit]]) and abs(dz[TIPS[digit]]) < .016)
        if acquire:
            projected = self.references @ camera.T
            palm = (local @ camera.T)[PALM, :2]
            errors = self.view_errors(xy, depth, digit, width, palm, projected)
            if errors is not None:
                thumb = np.linalg.norm(self.references[:, 4]-local[4], axis=1)
                cues = (errors[:, 0].argmin(), errors[:, 1].argmin(), thumb.argmin())
                if cues.count(digit) >= 2:
                    joints = ROOTS[digit]+np.array([1, 2])
                    self.radial_patch = (pixel_rays[joints].copy(), dz[joints].copy(), center.copy())
                    self.partner, self.patch_time = int(digit), capture
                    self.evaluating_single_pair = True
                    return self.partner, self.partner
        # A knuckle becoming the closest point in the reconstruction does not
        # release a measured pair. Compare the same knuckles, at the same
        # measured depths, to their positions when that pair was established.
        if self.radial_patch is not None and self.partner is not None:
            partner = self.partner
            joints = ROOTS[partner]+np.array([1, 2])
            tip = TIPS[partner]
            old_rays, old_dz, old_center = self.radial_patch
            bone = np.linalg.norm(local[tip]-local[tip-1])
            depth_change = np.nan_to_num(np.abs(dz[joints]-old_dz), nan=np.inf)
            matches = ((np.linalg.norm(pixel_rays[joints]-old_rays, axis=1) < bone)
                       & (depth_change < .010))
            same_thumb = np.linalg.norm(center-old_center) < .15
            still_close = (image[partner] < 2*bone and gap[partner] < 1.10 and
                           (not np.isfinite(dz[tip]) or abs(dz[tip]) < .020))
            if same_thumb and still_close:
                if matches.all():
                    self.patch_time = capture
                    return partner, partner
                if (matches.any() and capture is not None and self.patch_time is not None
                        and 0 <= capture-self.patch_time <= .20):
                    return partner, partner
        self.interrupt()
        return None

    @staticmethod
    def view_errors(xy, depth, bent, width, palm, projected):
        centered = xy-xy[PALM].mean(axis=0)
        scale = (centered[PALM]*palm).sum()/max((palm*palm).sum(), 1e-9)
        if scale <= 12. or np.isfinite(depth[ROOTS]).sum() < 2:
            return None
        observed = centered/scale
        joints = ROOTS[bent]+np.arange(1, 4)
        patch = np.r_[4, joints]
        valid = np.isfinite(depth[patch])
        if valid.sum() < 2:
            return None
        measured = depth/width
        free = np.delete(TIPS, bent)
        errors = []
        for digit, pose in enumerate(projected):
            # Free tips may themselves have exchanged names. Compare them as
            # an unordered set and never assign two fingers to the same tip.
            candidates = np.delete(TIPS, digit)
            distance = np.linalg.norm(pose[candidates, None, :2]-observed[free][None, :, :], axis=2)
            i, j = linear_sum_assignment(distance)
            # Occlusion can put a nearer surface at a projected knuckle. The
            # farthest supported translation is the least occluded palm anchor.
            offset = np.nanmax(measured[ROOTS]-pose[ROOTS, 2])
            expected = pose[np.r_[4, ROOTS[digit]+np.arange(1, 4)], 2]+offset
            depth_error = np.median(np.abs(measured[patch][valid]-expected[valid]))
            errors.append((distance[i, j].mean(), depth_error))
        return np.asarray(errors)

"""Identify an isolated pinch viewed from the little-finger side of a calibrated left hand."""
from collections import deque
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment


ROOTS = np.array([5, 9, 13, 17])
TIPS = ROOTS + 3
PALM = [0, 5, 9, 13, 17]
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


def visible_pair(observation, pixel_key, depth_key):
    xy = np.asarray(observation.get(pixel_key), dtype=float)
    depth = np.asarray(observation.get(depth_key), dtype=float)
    if xy.shape != (21, 2) or depth.shape != (21,) or not np.isfinite(xy).all():
        return None
    size = max(np.linalg.norm(xy[9]-xy[0]), np.linalg.norm(xy[5]-xy[17]), 1.)
    gap = np.linalg.norm(xy[TIPS]-xy[4], axis=1)/size
    first, second = np.argsort(gap)[:2]
    if first == 3 or gap[first] >= .22 or gap[second]-gap[first] <= .15:
        return None
    # Exclude the thumb resting across a knuckle and tightly folded bystanders.
    root = ROOTS[first]
    knuckle = np.linalg.norm(xy[root+1:root+3]-xy[4], axis=1).min()/size
    if knuckle < .25 and knuckle+.06 < gap[first]:
        return None
    return xy, depth, int(first)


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

    def match(self, points, rotation, observation):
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
        if not frontal and camera[2, 0] < .75:
            self.interrupt()
            return None
        auxiliary = visible_pair(observation, 'image_landmarks_px', 'surface_depths_m')
        primary = visible_pair(observation, 'primary_image_landmarks_px', 'primary_surface_depths_m')
        views = [view for view in (auxiliary, primary) if view is not None]
        if not views:
            self.interrupt()
            return None
        measured = [(xy, d, s) for xy, d, s in views if np.isfinite(d[[4, TIPS[s]]]).all()
                    and abs(d[4]-d[TIPS[s]]) < .018]
        local = (points-points[PALM].mean(axis=0)) @ basis / width
        gaps = np.linalg.norm(local[TIPS]-local[4], axis=1)
        source, next_digit = np.argsort(gaps)[:2]
        if source == 3 or np.count_nonzero(gaps < .67) > 1:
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
        errors = [self.view_errors(xy, depth, digit, width, palm, projected) for xy, depth, digit in views]
        usable = [error for error in errors if error is not None]
        if not usable:
            self.interrupt()
            self.evaluating_single_pair = True
            return None
        free_error, depth_error = np.median(usable, axis=0).T
        thumb_error = np.linalg.norm(self.references[:, 4]-local[4], axis=1)
        # Silhouette of the remaining fingers, measured skin depths, and the
        # thumb's palm-local position each compare all three possible identities.
        errors = np.column_stack((free_error, depth_error, thumb_error))
        order = np.argsort(errors, axis=0)
        columns = np.arange(3)
        clear = errors[order[1], columns]-errors[order[0], columns] > .06
        votes = np.bincount(order[0, clear], minlength=3)
        if votes.max() >= 2:
            self.partner = int(np.argmax(votes))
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

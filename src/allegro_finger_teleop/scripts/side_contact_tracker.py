"""Recheck the identity of a visible side-on contact using skin depths and free fingers."""
from collections import deque
from dataclasses import dataclass

import numpy as np

from side_pinch import PALM, ROOTS, TIPS, VIEW_FIELDS, SidePinchIdentity, joint_row_depth


def _median(values):
    return np.ma.median(np.ma.masked_invalid(np.asarray(values, dtype=float)), axis=0).filled(np.nan)


def _free_tips(pixels, digit):
    forward = pixels[9] - pixels[0]
    scale = max(np.linalg.norm(forward), np.linalg.norm(pixels[5] - pixels[17]), 1e-6)
    forward = forward / max(np.linalg.norm(forward), 1e-6)
    across = np.array([-forward[1], forward[0]])
    free = np.delete((pixels[TIPS] - pixels[4])/scale, digit, axis=0)
    return np.stack((np.sort(np.linalg.norm(free, axis=1)), np.sort(free @ across), np.sort(free @ forward)))


def _incompatible_ring_depth(views, poses, width):
    # At both measured index projections check the depth ordering of the
    # same row of finger joints. A translation of the wrist cancels out.
    pip = ROOTS + 1
    row = [(np.median(np.delete(pose[pip, 2], i))-pose[pip[i], 2])*width for i, pose in enumerate(poses)]
    expected = row[2]
    depth_floor = .40*abs(row[2]-row[1])
    measured_tip = False
    if len(views) != 2 or abs(expected) < .008:
        return False
    for xy, d, bent in views:
        size = max(np.linalg.norm(xy[9]-xy[0]), np.linalg.norm(xy[5]-xy[17]), 1.)
        if (bent != 0 or np.linalg.norm(xy[8]-xy[4]) > .25*size
                or not np.isfinite(d[6])):
            return False
        if np.isfinite(d[[4, 8]]).all():
            if abs(d[4]-d[8]) >= .018:
                return False
            measured_tip = True
        neighbors = d[pip[1:]]
        good = neighbors[np.isfinite(neighbors)]
        if len(good) < 2 or (np.median(good)-d[6])*np.sign(expected) > -depth_floor:
            return False
    return measured_tip


@dataclass
class ContactSample:
    camera: np.ndarray
    depth: np.ndarray
    free: np.ndarray
    time: float
    palm_depth: np.ndarray = None

    def same_view(self, camera, time):
        return 0 <= time-self.time < 18 and np.trace(self.camera.T @ camera) > 2.82


class SideContactTracker:
    def __init__(self, profile):
        self.landmarks = SidePinchIdentity(profile)
        self.profile = profile
        self.references = [None]*3
        self.index_anchor = None
        self.index_image = None
        self.last_contact = None
        self.last_local_thumb = None
        self.measured_patch = self.patch_partner = None
        self._release()
        self.partner = None
        self.same_pair_shape = self.same_free_shapes = self.partial_view = False
        self.evaluating_single_pair = False

    def _release(self):
        self.active = self.proposed = None
        self.start = self.last_seen = None
        self.votes = 0
        self.confirmed = False
        self.onset_locked = False
        self.initial_shape = self.initial_depth = None
        self.seated_sample = None
        self.open_image_time = None
        self.depths = deque(maxlen=5)
        self.samples = deque(maxlen=9)

    def interrupt(self, same_hand=False):
        self.landmarks.interrupt()
        self._release()
        self.partner = None
        self.measured_patch = self.patch_partner = None
        if not same_hand:
            self.references = [None]*3
            self.index_anchor = None
            self.index_image = self.last_contact = None

    def match(self, points, rotation, observation, capture=None):
        original = self.landmarks.match(points, rotation, observation, capture)
        raw = original[1] if original is not None else None
        self.partner = raw
        self.same_pair_shape = self.landmarks.same_pair_shape
        self.same_free_shapes = self.landmarks.same_free_shapes
        self.partial_view = self.landmarks.partial_view
        self.evaluating_single_pair = self.landmarks.evaluating_single_pair
        opening = observation.get('side_contact_loop')
        if self.profile is None and self.landmarks.ready.all():
            self.profile = self.landmarks.references.copy()
        if capture is None or self.profile is None:
            return original
        R = np.asarray(rotation, dtype=float)
        across = points[5] - points[17]
        width = np.linalg.norm(across)
        if R.size != 9 or not np.isfinite(R).all() or width < 1e-5:
            return original
        across = across / width
        forward = points[9] - points[0]
        forward -= across*(forward @ across)
        length = np.linalg.norm(forward)
        if length < 1e-5:
            return original
        forward /= length
        basis = np.column_stack((across, forward, np.cross(across, forward)))
        camera = R.reshape(3, 3) @ basis
        local_thumb = (points[4]-points[0]) @ basis / width
        side = camera[2, 0]
        if abs(side) < .56 or float(observation.get('confidence', 0.)) < .35 or opening is None:
            self._release()
            self.last_contact = None
            return original

        gaps = np.linalg.norm(points[TIPS[:3]] - points[4], axis=1)/width
        source = int(gaps.argmin())
        signatures = np.asarray(observation.get('shape_signatures'), dtype=float)
        if (signatures.shape == (2, 5, 4) and np.all(signatures[:, :3, 0] < .70)
                and np.all(signatures[:, :3, 1] < 1.10)):
            self._release()
            self.last_contact = None
            return original
        free = np.sort(gaps)[1:]
        depth_samples, centers, tip_images, projected_gaps, views = [], [], [], [], []
        primary_gap = None
        for pixels_key, depth_key in VIEW_FIELDS:
            xy = np.asarray(observation.get(pixels_key), dtype=float)
            d = np.asarray(observation.get(depth_key), dtype=float)
            if xy.shape != (21, 2) or not np.isfinite(xy).all():
                continue
            scale = max(np.linalg.norm(xy[9]-xy[0]), np.linalg.norm(xy[5]-xy[17]), 1.)
            image_gaps = np.linalg.norm(xy[TIPS]-xy[4], axis=1)/scale
            digit = int(image_gaps[:3].argmin())
            if pixels_key == "primary_image_landmarks_px":
                primary_gap = image_gaps[digit]
            projected_gaps.append(image_gaps)
            centers.append((xy[4]-xy[0])/scale)
            tip_images.append(_free_tips(xy, digit))
            if d.shape == (21,):
                views.append((xy, d, digit))
                if np.isfinite(d[4]):
                    depth_samples.append(d[4]-d[[0, 1]])
        # Relative depth to the finger bases cancels wrist translation. The
        # middle base is compared to the line between the two outer bases.
        base_samples = []
        fraction = float(np.clip(((points[9]-points[5]) @ (points[17]-points[5]))/width**2, 0., 1.))
        for _, d, _ in views:
            if np.isfinite(d[[4, 5, 9, 13, 17]]).all():
                surface = d[ROOTS]
                base_samples.append([d[4]-np.median(surface),
                                     (1-fraction)*surface[0]+fraction*surface[3]-surface[1]])
        palm_depth = np.median(base_samples, axis=0) if base_samples else None
        depth = _median(depth_samples) if depth_samples else np.full(2, np.nan)
        center = np.median(centers, axis=0) if centers else None
        image = np.median(tip_images, axis=0) if tip_images else None
        # The rays in this list belong to one physically tracked contact. A
        # fresh acquisition creates a new list, even if the tracker reused
        # the same finger name. Do not relabel a stationary measured contact.
        reference = self.landmarks.contact_reference
        patch = reference[1] if reference is not None else None
        if patch is not self.measured_patch:
            self.measured_patch, self.patch_partner = patch, None
        retained = (patch is not None and original is not None and self.patch_partner == raw
                    and self.landmarks.same_pair_shape)
        if self.last_contact is not None and np.trace(self.last_contact[1].T @ camera) < 2.65:
            self._release()
            self.last_contact = None
        if not opening:
            self.open_image_time = capture
            # Both projected outlines and the fitted hand now show open pads.
            # A stationary thumb by itself cannot preserve their old contact.
            separated = (self.initial_shape is not None and self.initial_shape[0] < .70
                         and np.min(gaps) > .70 and len(projected_gaps) == 2
                         and all(np.min(g[:3]) > .45 for g in projected_gaps))
            if separated:
                self._release()
                self.last_contact = self.measured_patch = self.patch_partner = self.partner = None
                self.landmarks.interrupt()
                self.same_pair_shape = self.same_free_shapes = self.partial_view = False
                self.evaluating_single_pair = False
                return None
            if retained:
                self.active = self.partner = raw
                self.last_seen = capture
                self.evaluating_single_pair = True
                return original
            still_opposed = False
            if self.last_contact is not None and center is not None:
                digit, old_camera, old_center, _, old_depth, old_time = self.last_contact
                still_opposed = (self.active == digit and 0 <= capture-old_time < .16
                                 and np.trace(camera.T @ old_camera) > 2.88
                                 and np.linalg.norm(center-old_center) < .12
                                 and np.isfinite(depth-old_depth).all() and max(abs(depth-old_depth)) < .008)
            if (self.active is not None and self.votes >= 2 and capture-self.last_seen < .20
                    and (raw is not None or gaps[source] < .70 or still_opposed)):
                result = self._use(source, self.active, raw, partial=raw != self.active)
                self.partial_view |= still_opposed
                return result
            # This frame is already returning an unconfirmed contact. A visible
            # opening in both the image and the fitted hand must also end the
            # old depth history before the next pinch is acquired.
            open_pads = (raw is None and gaps[source] > .70 and primary_gap is not None and primary_gap > .45
                         and all(g[:3].min() > .35 for g in projected_gaps))
            if open_pads or self.last_seen is None or capture-self.last_seen >= .20 or gaps[source] > 1:
                self._release()
            return original

        self.last_seen = capture
        if self.start is None:
            self.start = capture
        self.depths.append(depth)
        measured = _median(self.depths)
        index, middle, ring = (r if r is not None and r.same_view(camera, capture) else None for r in self.references)
        anchor = self.index_anchor
        if anchor is not None and (not anchor.same_view(camera, capture) or capture-anchor.time > 9):
            self.index_anchor = anchor = None
        native_pair = any(g[source] < .53 and g[:3].argmin() == source for g in projected_gaps)
        opposed = gaps[source] < .70 and np.min(np.delete(gaps, source))-gaps[source] > .30
        shape = np.sort(gaps)
        # Reacquire a previously observed contact only after checking the current image.
        # This allows a slow camera to miss a frame without commanding a stale hand pose.
        if self.active is None and self.last_contact is not None:
            old_digit, old_camera, old_center, old_shape, old_depth, old_time = self.last_contact
            # The contour is visibly closed in this frame. When its landmark
            # projections drop out, compare the fitted thumb and the two free
            # fingertips against the most recent measured contact.
            same_region = (np.linalg.norm(center-old_center) < .14 if center is not None else
                           self.last_local_thumb is not None and np.linalg.norm(local_thumb-self.last_local_thumb) < .08
                           and np.max(abs(shape[1:]-old_shape[1:])) < .15)
            depth_change = np.abs(measured-old_depth)
            if (0 <= capture-old_time <= .43 and np.trace(camera.T @ old_camera) > 2.88
                    and same_region
                    and np.median(abs(shape-old_shape)) < .19
                    and not np.any(depth_change[np.isfinite(depth_change)] > .015)):
                self.active = self.proposed = old_digit
                self.votes = 2
                self.confirmed = self.onset_locked = True
                self.initial_shape, self.initial_depth = old_shape.copy(), old_depth.copy()

        if (side > 0 and self.active is None and raw is None and not projected_gaps
                and self.last_contact is not None):
            old_digit, old_camera, _, old_shape, _, old_time = self.last_contact
            if (source == old_digit and 0 <= capture-old_time < 1.5
                    and np.trace(camera.T @ old_camera) > 2.88
                    and np.median(abs(shape-old_shape)) > .28):
                # The visible contour closed again, but the other fingertips
                # no longer occupy their positions in the last measured grip.
                self.evaluating_single_pair = True
                return None
        independent = raw in (1, 2) and raw != source
        measured_match = False
        choice = raw
        if side < 0:
            if raw is None and self.active is None and gaps[source] > 1.39 and not any(g[:3].min() < .40 for g in projected_gaps):
                return original
            choice = source if raw is None else raw
            if (raw is None and self.confirmed and self.initial_shape is not None
                    and np.median(abs(shape-self.initial_shape)) < .22
                    and gaps[choice]+.18 >= gaps[self.active]):
                choice = self.active
        elif not independent:
            if source != 0 and native_pair and gaps[source]+.10 < np.min(np.delete(gaps, source)):
                choice = source
            elif anchor is not None and np.isfinite(measured-anchor.depth).any():
                # Register the projected opposition distances to this operator's
                # last measured pinch at a comparable wrist angle.
                templates = (self.profile+self.landmarks.references)*.5
                shift = (templates[:, 4]-templates[0, 4]) @ anchor.camera[2]*width
                delta = float(np.nanmedian(measured-anchor.depth))
                choice = int(np.argmin(abs(delta-shift)))
            elif choice is None and (gaps[source] < 1.20 or any(g[:3].min() < .40 for g in projected_gaps)):
                choice = source
            if np.isfinite(measured).all() and (raw is None or raw == source == 0):
                choice, measured_match = self._check_contacts(choice, (index, middle, ring), free, measured, width)
                if index is not None and image is not None and self.index_image is not None:
                    best = self._check_free_fingers(image, views, camera, width, gaps, raw, choice)
                    if best is not None:
                        choice, measured_match = best, True
                if choice == 2 and raw == source == 0:
                    projected = self.landmarks.references @ camera.T
                    row = joint_row_depth(views, projected, width, np.full(3, np.nan))
                    seated = (self._same_seated_pair(choice, camera, center, measured)
                              and np.max(abs(shape-self.seated_sample[3])) < .12)
                    if ((gaps[0] < .30 and np.isfinite(row).all() and row.argmin() == 0 and row[2]-row[0] > .48)
                            or (not seated and _incompatible_ring_depth(views, projected, width))):
                        choice, measured_match = 0, True
                        if patch is not None and self.landmarks.same_pair_shape:
                            self.patch_partner = raw
        if (side > 0 and choice in (None, 0, 1) and not retained and raw in (0, None)
                and source == 0 and index is not None and middle is not None
                and len(base_samples) == 2 and index.palm_depth is not None and middle.palm_depth is not None):
            palm_index, palm_middle = index.palm_depth, middle.palm_depth
            # Test the current surface at multiple palm anchors against both
            # recent identified grips at the same wrist angle.
            predicted = self.landmarks.references @ camera.T
            relative = predicted[:, 4, 2]-np.median(predicted[:, ROOTS, 2],axis=1)
            if (relative[2] < relative[1]-.07 and np.mean(free-middle.free) > .12
                    and palm_depth[0] < min(palm_index[0],palm_middle[0])-.10*width
                    and palm_depth[1] < min(-.045*width,palm_middle[1]-.075*width)):
                choice, measured_match = 2, True
        if (side > 0 and choice in (None, 0, 1) and source == 0 and raw is None
                and primary_gap is None and len(base_samples) == 1
                and index is None and middle is not None and middle.palm_depth is not None
                and np.isfinite(depth).all()):
            # Older captures can lose the primary projection while the depth
            # camera still measures the thumb, wrist, thumb base and finger bases.
            # Compare motion from a measured middle grip, in the opposing
            # directions predicted for the index and ring at this wrist angle.
            projected = self.landmarks.references @ camera.T
            thumb_height = projected[:, 4, 2]-np.median(projected[:, ROOTS, 2],axis=1)
            from_middle = depth-middle.depth
            palm_change = palm_depth[0]-middle.palm_depth[0]
            if (thumb_height[0] > thumb_height[1]+.07 and thumb_height[2] < thumb_height[1]-.07
                    and np.max(from_middle) < -.055*width
                    and palm_change < 0 and np.median(np.r_[from_middle, palm_change]) < -.07*width
                    and np.mean(free-middle.free) > .16):
                choice, measured_match = 2, True
        if self.open_image_time is not None:
            previous = self.last_contact
            was_open = self.open_image_time
            self.open_image_time = None
            if (previous is not None and self.active == previous[0] and previous[5] <= was_open
                    and 0 <= capture-was_open < .25 and np.trace(camera.T @ previous[1]) > 2.88
                    and len(base_samples) == 2 and max(abs(free-previous[3][1:])) > .35):
                # An aperture has re-formed with different free fingers. One
                # measured pose must explain their shape and the current palm
                # depths before overriding the old tip label.
                refs = (index, middle, ring)
                errors = np.array([max(abs(free-r.free)) if r is not None else np.inf for r in refs])
                first, second = np.argsort(errors)[:2]
                r = refs[first]
                if (first != self.active and r is not None and r.palm_depth is not None
                        and errors[first] < .18 and np.isfinite(errors[second]) and errors[second]-errors[first] > .25
                        and np.max(abs(palm_depth-r.palm_depth)) < .14*width):
                    retained = False
                    self.patch_partner = None
                    choice, measured_match = int(first), True
                    self.proposed, self.votes = choice, 1
        if retained:
            choice, measured_match = raw, True
        if choice is None:
            choice = self.active
        if choice is None:
            return original
        self.votes = self.votes+1 if self.proposed == choice else 1
        self.proposed = choice
        depth_ref = index.depth if self.active == 0 and index is not None else self.initial_depth
        change = measured-depth_ref if depth_ref is not None else np.full(2, np.nan)
        moved = np.isfinite(change).all() and abs(np.median(change)) > .11*width and np.prod(change) > 0
        opened = self.initial_shape is not None and np.median(abs(shape-self.initial_shape)) > .28
        revisable = not self.onset_locked and (not self.confirmed or capture-self.start < .36)
        if self.active is None or self.votes >= 2 and (revisable or independent or moved or measured_match or side < 0 and opened):
            if self.active != choice:
                self.initial_depth, self.initial_shape = measured.copy(), shape.copy()
                self.samples.clear()
            self.active = choice
        if self.initial_depth is None or not np.isfinite(self.initial_depth).all():
            self.initial_depth = measured.copy()
        if side < 0 and opposed and self.active == source:
            self.onset_locked = True
        if self.onset_locked or self.votes >= 2 and capture-self.start >= .12:
            self.confirmed = True
        if self.confirmed and center is not None:
            self.last_contact = (self.active, camera.copy(), center.copy(), shape.copy(), measured.copy(), capture)
            self.last_local_thumb = local_thumb
        if self.confirmed and self.active == raw and independent:
            self.index_anchor = None
        if (side > 0 and self.confirmed and self.votes >= 2 and choice == self.active
                and capture-self.start > .13 and np.isfinite(measured).all()
                and (choice == raw or choice == source or choice == 1 and index is not None
                     and np.median(index.free-free) > .16)
                and (choice != 0 or raw == source == 0 and gaps[0] < .40 and np.min(gaps[1:])-gaps[0] > .30)):
            self.samples.append((choice, measured.copy(), free.copy(), image, palm_depth))
            good = [s for s in self.samples if s[0] == choice]
            if len(good) >= 2:
                measured_bases = [sample[4] for sample in good if sample[4] is not None]
                self.references[choice] = ContactSample(
                    camera.copy(), np.median([sample[1] for sample in good], axis=0),
                    np.median([sample[2] for sample in good], axis=0), capture,
                    np.median(measured_bases, axis=0) if measured_bases else None)
                if choice == 0 and raw == source == 0 and all(s[3] is not None for s in good):
                    self.index_anchor = self.references[0]
                    templates = (self.profile+self.landmarks.references)*.5
                    projected = np.stack([_free_tips((pose @ camera.T)[:, :2], i) for i, pose in enumerate(templates)])
                    self.index_image = np.median([s[3] for s in good], axis=0), projected
        answer = self._use(source, self.active, raw)
        if (patch is not None and self.confirmed and self.votes >= 3 and self.active == choice == raw
                and capture-self.start >= .16 and not self.landmarks.partial_view
                and np.isfinite(measured).any()):
            self.patch_partner = self.active
        stable = self._same_seated_pair(self.active, camera, center, measured)
        if stable:
            self.same_pair_shape = True
            self.same_free_shapes |= np.max(abs(shape-self.seated_sample[3])) < .12
        if self.confirmed and not stable:
            self.seated_sample = self.last_contact
        return answer

    def _same_seated_pair(self, digit, camera, center, measured):
        previous = self.seated_sample
        if not self.confirmed or previous is None or previous[0] != digit or center is None:
            return False
        return (np.trace(camera.T @ previous[1]) > 2.88 and np.linalg.norm(center-previous[2]) < .08
                and np.isfinite(measured-previous[4]).all() and np.max(abs(measured-previous[4])) < .006)

    def _use(self, source, partner, raw, partial=False):
        if partner != raw:
            self.same_pair_shape = self.same_free_shapes = False
            self.partial_view = partial
        self.partner = partner
        self.evaluating_single_pair = True
        return source, partner

    @staticmethod
    def _check_contacts(choice, refs, free, depth, width):
        d_error, f_error = np.full(3, np.inf), np.full(3, np.inf)
        for digit, sample in enumerate(refs):
            if sample is not None:
                d_error[digit] = np.median(abs(depth-sample.depth))
                f_error[digit] = np.max(abs(free-sample.free))
        fits = np.flatnonzero((d_error < .072*width) & (f_error < .21))
        if len(fits) == 1:
            return int(fits[0]), True
        index, middle, _ = refs
        if index is not None and middle is not None and choice in (0, 1):
            dm, di = depth-middle.depth, depth-index.depth
            if (max(dm) < -.085*width and max(di) < -.085*width and np.mean(free-middle.free) > .16
                    and f_error[0]+.06 < f_error[1]):
                return 2, True
            if min(dm) > .055*width and f_error[0]+.09 < f_error[1] and d_error[0] < .14*width:
                return 0, True
        return choice, False

    def _check_free_fingers(self, image, views, camera, width, gaps, raw, choice):
        observed, expected = self.index_image
        residual = abs((image-observed) - (expected-expected[0]))
        cost = np.median(np.mean(residual, axis=2), axis=1)
        win, second = np.argsort(cost)[:2]
        depth = joint_row_depth(views, self.landmarks.references @ camera.T, width, np.full(3, np.nan))
        if np.isfinite(depth).all():
            if win == 1 and cost[second]-cost[1] > .065 and depth[1]+.06 < depth[0]:
                return 1
            if win != 1 and choice == 1 and depth.argmin() == 2 and depth[0]-depth[2] > .22 and cost[1]-cost[2] > .045:
                return 2
            if raw == 0 and choice == 2 and depth.argmin() == 0 and depth[2]-depth[0] > .48 and gaps[0] < .30:
                return 0
        return None

"""Continuous wrist-local hand IK. No gesture states or contact commands."""
from collections import deque

import numpy as np
from scipy.optimize import least_squares

from hand_shape import PalmRegistration
from retarget import HUMAN, PROXIMAL, ROWS, anatomical_angles, direction_alignment, human_features, palm_basis, unit


def surface_gaps(observation):
    """Missing on older recordings. Invalid supplied measurements must not command a grasp."""
    if "distal_surface_gaps_m" not in observation:
        return None
    gaps = np.asarray(observation["distal_surface_gaps_m"], dtype=float)
    if gaps.shape != (3,) or not np.isfinite(gaps).all() or np.any(gaps < 0):
        raise ValueError("指端表面距离无效")
    return gaps


class ContinuousHand:
    def __init__(self, model, open_q, reference, observation, housing_guard=None):
        self.model = model
        self.housing_guard = housing_guard
        self.uses_rgbd = "rgbd_fingers" in observation
        self.samples = deque(maxlen=5)
        self.last_source = None
        self.last_depth_at = np.full(3, -np.inf)
        if self.uses_rgbd:
            reference, opening = self.rgbd(observation)
            visible = np.asarray(observation["rgbd_fingers"].get("traceable"), dtype=bool)
            if visible.shape != (3,) or not visible.all() or not np.isfinite(opening).all():
                raise ValueError("张手标定需要四个指端的彩色与深度观测")
        else:
            opening = surface_gaps(observation)
        self.palm = PalmRegistration(reference)
        self.basis = palm_basis(reference)
        ref = reference @ self.basis
        self.open_q = np.asarray(open_q, dtype=float).copy()
        self.open_bones = unit(np.diff(ref[HUMAN], axis=1))
        self.human_open, directions = human_features(ref)
        links, robot_dirs, _, _ = model.kinematics(open_q, thumb_metacarpal=self.uses_rgbd)
        if self.uses_rgbd:
            directions[3, 0] = unit(ref[2]-ref[1])
            self.spatial_band = .5*np.linalg.norm(ref[HUMAN[:, -1]]-ref[HUMAN[:, -2]], axis=1)
            self.flex_axes = unit(np.cross(directions[:3, 0], [1., 0., 0.]))
            self.angle_features = np.array([1, 2, 4, 5, 7, 8, 9, 10, 11, 12])
            self.angle_joints = np.array([2, 3, 6, 7, 10, 11, 12, 13, 14, 15])
            self.angle_zero = anatomical_angles(ref, self.flex_axes)[self.angle_features]
            fingers, joints = np.divmod(self.angle_joints, 4)
            self.angle_levers = np.linalg.norm(links[fingers, 4]-links[fingers, joints], axis=1)
            self.joint_levers = np.linalg.norm(links[:, 4:5]-links[:, :4], axis=2).ravel()
        self.previous_start = None
        self.previous_dt = None
        self.robot_open = links[:, 4]
        self.rotation = direction_alignment(directions, robot_dirs)
        lengths = np.linalg.norm(np.diff(links[:, 1:], axis=1), axis=2).sum(axis=1)
        lengths[3] = np.linalg.norm(links[3, 2]-links[3, 0]) + np.linalg.norm(
            np.diff(links[3, 2:], axis=0), axis=1).sum()
        self.scale = lengths / np.linalg.norm(np.diff(ref[HUMAN], axis=1), axis=2).sum(axis=1)
        self.levers = np.stack((np.linalg.norm(links[ROWS, PROXIMAL+1]-links[ROWS, PROXIMAL], axis=1),
                                np.linalg.norm(links[:, 4]-links[:, 3], axis=1)), axis=1)
        self.radii = model.pad_radii[:3] + model.pad_radii[3]
        self.servo_bias = np.zeros(3)
        self.bias_limit = (.2 if self.uses_rgbd else .1)*np.minimum(model.pad_radii[:3], model.pad_radii[3])
        self.last_span = None
        self.open_span = np.linalg.norm(self.robot_open[:3]-self.robot_open[3], axis=1)
        self.uses_mesh = not self.uses_rgbd and opening is not None
        if opening is None:
            opening = np.linalg.norm(self.human_open[:3]-self.human_open[3], axis=1)
        if np.any(opening < 1.e-5):
            raise ValueError("C 帧的拇指与长指须保持张开")
        self.gap_scale = (self.open_span-self.radii)/opening
        self.last_opening = opening.copy()
        self.status = "continuous_rgbd" if self.uses_rgbd else (
            "continuous_surface" if self.uses_mesh else "continuous_landmarks")

    @staticmethod
    def rgbd(observation):
        data = observation.get("rgbd_fingers")
        if not isinstance(data, dict):
            raise ValueError("等待同帧彩色指节与深度")
        points = np.asarray(data.get("points"), dtype=float)
        gaps = np.asarray(data.get("gaps_m"), dtype=float)
        if (points.shape != (21, 3) or not np.isfinite(points).all() or gaps.shape != (3,)
                or np.isinf(gaps).any() or np.any(gaps[np.isfinite(gaps)] < 0)):
            raise ValueError("指端彩色或深度观测无效")
        return points, gaps

    def _filter_observation(self, local, gaps, observation, traceable, previous, dt, source_time):
        if source_time is None:
            source_time = (self.last_source or 0.) + dt
        if self.last_source is not None and (
                source_time <= self.last_source or source_time-self.last_source > .25):
            self.samples.clear()
            self.last_depth_at.fill(-np.inf)
            self.servo_bias.fill(0.)
            self.previous_start = None
            self.last_span = None
            pads = self.model.kinematics(previous)[0][:, 4]
            self.last_opening[:] = np.maximum(0., np.linalg.norm(pads[:3]-pads[3], axis=1)-self.radii)/self.gap_scale
        self.last_source = source_time
        while self.samples and source_time-self.samples[0][0] > .20:
            self.samples.popleft()
        valid = np.isfinite(gaps)
        bounds = np.asarray(observation["rgbd_fingers"].get("bounds_m", np.column_stack((gaps, gaps))), dtype=float)
        if bounds.shape != (3, 2) or np.any(~np.isfinite(bounds[:, 0])) or np.any(bounds[:, 0] < 0):
            raise ValueError("指端间隙观测范围无效")
        upper = np.where(np.isnan(bounds[:, 1]), np.inf, bounds[:, 1])
        if np.any(upper < bounds[:, 0]):
            raise ValueError("指端间隙上下界无效")
        gaps = np.where(valid, gaps, np.clip(self.last_opening, bounds[:, 0], upper))
        self.last_opening[:] = gaps
        self.last_depth_at[valid] = source_time
        self.samples.append((source_time, local.copy(), gaps.copy()))
        # Average only nearby hand shapes in palm coordinates. A rapid real
        # movement drops geometrically distant samples from its own finger.
        past = np.asarray([x[1][HUMAN] for x in self.samples])
        centre = np.median(past[-3:], axis=0)
        travel = np.linalg.norm(past-centre, axis=3).max(axis=2)
        log_weights = -.5*(travel/self.spatial_band)**2
        weights = np.exp(log_weights-log_weights.max(axis=0))
        weights /= weights.sum(axis=0)
        local[HUMAN] = (weights[:, :, None, None]*past).sum(axis=0)
        gaps = np.median([x[2] for x in list(self.samples)[-3:]], axis=0)
        # If independent observations agree on a movement, their current
        # range excludes the outdated estimate and it can advance this frame.
        model_gap = surface_gaps(observation)
        if model_gap is not None:
            gaps = np.clip(gaps, np.minimum(model_gap, bounds[:, 0]), np.maximum(model_gap, upper))
        # Entirely hidden finger pairs have only a lower bound. Never pull an
        # unobserved pair together. New depth evidence restores two-sided control.
        lower_only = ~traceable | (~np.isfinite(upper) & ((source_time-self.last_depth_at) > .25))
        gaps[lower_only] = bounds[lower_only, 0]
        return local, gaps, lower_only

    def _update_servo_bias(self, measured, previous, restart, span, lower_only):
        if measured is None or (restart and not self.uses_rgbd):
            self.servo_bias.fill(0.)
        elif not restart:
            # Common output feedback for opening and closing, for all three
            # apertures. Use the actual measured pad distance and previous target.
            commanded_pads = self.model.kinematics(previous)[0][:, 4]
            measured_pads = self.model.kinematics(measured)[0][:, 4]
            deflection = (np.linalg.norm(measured_pads[:3]-measured_pads[3], axis=1)
                          - np.linalg.norm(commanded_pads[:3]-commanded_pads[3], axis=1))
            # The limit is a fraction of the physical pad radius, for either sign.
            # Old mesh-only packets retain the original tracking law.
            if self.uses_rgbd and self.last_span is not None:
                # Integrate measured aperture error in locally reachable configurations.
                # During a speed-limited move, compensate the plant deflection alone.
                predicted = np.linalg.norm(commanded_pads[:3]-commanded_pads[3], axis=1)+self.servo_bias
                residual = np.where(np.isfinite(self.last_span), predicted-self.last_span, 0.)
                deflection += residual*np.exp(-.5*(residual/self.bias_limit)**2)
            bounded = np.clip(deflection, -self.bias_limit, self.bias_limit)
            # The servo traverses the last command over one camera interval.
            # Correct its load estimate over successive feedback updates. Applying
            # all of a moving servo's lag at once made a stationary gap oscillate.
            self.servo_bias += .5*(bounded-self.servo_bias)
        self.last_span = np.where(lower_only, np.nan, span)

    def step(self, points, observation, previous, dt, measured=None, restart=False, source_time=None):
        if self.uses_rgbd:
            points, gaps = self.rgbd(observation)
            traceable = np.asarray(observation["rgbd_fingers"].get("traceable"), dtype=bool)
            if traceable.shape != (3,):
                raise ValueError("缺少指根的可见性观测")
        registered, _ = self.palm.register(points)
        local = registered @ self.basis
        if self.uses_rgbd:
            local, gaps, lower_only = self._filter_observation(
                local, gaps, observation, traceable, previous, dt, source_time)
        tips, directions = human_features(local)
        if self.uses_rgbd:
            directions[3, 0] = unit(local[2]-local[1])
            angles = anatomical_angles(local, self.flex_axes)[self.angle_features]
            bends = angles-self.angle_zero
            angle_targets = self.open_q[self.angle_joints] + np.arctan2(np.sin(bends), np.cos(bends))
            # The two thumb hinge observations are unsigned. Calibrate both the
            # straight hinge and C, so a straighter thumb cannot become negative flexion.
            for j in (-2, -1):
                if 0 <= angles[j] < self.angle_zero[j]:
                    angle_targets[j] = self.open_q[self.angle_joints[j]]*angles[j]/self.angle_zero[j]
            angle_levers = self.angle_levers.copy()
            # A basal sweep is observable in proportion to its in-plane projection.
            angle_levers[-4] *= np.linalg.norm(directions[3, 0, 1:])
        elif self.uses_mesh:
            gaps = surface_gaps(observation)
            if gaps is None:
                raise ValueError("本次标定使用指端表面，等待同类观测")
        else:
            # Legacy packet tips are surface landmarks, not measured pad centres.
            # Their distance can overestimate the true opening; never subtract
            # an assumed finger thickness to turn a positive gap into contact.
            gaps = np.linalg.norm(tips[:3]-tips[3], axis=1)
        if not self.uses_rgbd:
            lower_only = np.zeros(3, dtype=bool)
        span = self.radii+self.gap_scale*gaps
        self._update_servo_bias(measured, previous, restart, span, lower_only)
        wrist_targets = self.robot_open+self.scale[:, None]*(tips-self.human_open)
        if self.uses_rgbd:
            wrist_targets[3] = self.robot_open[3] + self.scale[3]*(self.rotation[3, 0] @ (tips[3]-self.human_open[3]))
        direction_targets = (self.rotation @ directions[..., None])[..., 0]
        # Local sensitivity of reciprocal span, normalized to one at C.
        # A positive observed gap always maps to a positive target at both
        # approach and release; all three pairs are evaluated on every frame.
        precision = (self.open_span/span)**2
        if self.uses_rgbd:
            # The pad's angular size falls as the aperture grows. At long range
            # use fingertip pose; at tangency retain full geometric precision.
            precision *= self.radii/span
        prior = previous
        step_levers = .002
        if self.uses_rgbd:
            step_levers = self.joint_levers
            if not restart and self.previous_start is not None:
                speed = np.clip((previous-self.previous_start)/self.previous_dt, -self.model.speed, self.model.speed)
                prior = previous + .5*speed*dt
            self.previous_start, self.previous_dt = previous.copy(), dt
        identity = np.eye(4)
        starting_clearance = (self.housing_guard.housing_residual(previous)
                              if self.housing_guard is not None else None)
        last_x = residual = jacobian = None

        def evaluate(q):
            nonlocal last_x, residual, jacobian
            if last_x is not None and np.array_equal(q, last_x):
                return residual, jacobian
            links, dirs, pad_jac, dir_jac = self.model.kinematics(q, thumb_metacarpal=self.uses_rgbd)
            pads = links[:, 4]
            delta = pads[:3]-pads[3]
            distances = np.linalg.norm(delta, axis=1)
            normals = delta/np.maximum(distances[:, None], 1.e-9)
            pad_full = np.einsum("fij,fg->figj", pad_jac, identity).reshape(4, 3, 16)
            dir_full = np.einsum("fsij,fg->fsigj", dir_jac, identity).reshape(4, 2, 3, 16)
            gap_jac = np.einsum("fi,fij->fj", normals, pad_full[:3]-pad_full[3])
            posture = self.levers[..., None]*(dirs-direction_targets)
            posture_jac = self.levers[..., None, None]*dir_full
            if self.uses_rgbd:
                # A metacarpal direction and relative joint angles distinguish
                # thumb opposition from curling the last joint to move the tip.
                posture = np.r_[posture[:, 0].ravel(), angle_levers*(q[self.angle_joints]-angle_targets)]
                posture_jac = np.vstack((posture_jac[:, 0].reshape(12, 16),
                                         angle_levers[:, None]*np.eye(16)[self.angle_joints]))
            aperture_error = distances+self.servo_bias-span
            weight = np.where(lower_only & (aperture_error >= 0), 0., precision)
            residual = np.concatenate((weight*aperture_error, (pads-wrist_targets).ravel(),
                                       posture.ravel(), step_levers*(q-prior)))
            jacobian = np.vstack((weight[:, None]*gap_jac, pad_full.reshape(12, 16),
                                  posture_jac.reshape(-1, 16), step_levers*np.eye(16)))
            if starting_clearance is not None:
                clearance, slope = self.housing_guard.housing_residual(q)
                # A safe endpoint can sit across a housing. Near the guard also
                # check the initial tangent of this step, before the exact swept test.
                start_error, start_slope = starting_clearance
                linear_error = start_error + start_slope @ (q-previous)
                if linear_error > clearance:
                    clearance, slope = linear_error, start_slope
                residual = np.r_[residual, 20.*clearance]
                jacobian = np.vstack((jacobian, 20.*slope))
            last_x = q.copy()
            return residual, jacobian

        travel = self.model.speed*dt
        # A neighbouring finger's distance constraint must not articulate a digit
        # held at its C posture. Its observed bone rotations give a continuous,
        # per-digit angular excursion in radians, independent of wrist rotation.
        bones = unit(np.diff(local[HUMAN], axis=1))
        excursion = np.sum(np.arctan2(np.linalg.norm(np.cross(self.open_bones, bones), axis=2),
                                      (self.open_bones*bones).sum(axis=2)), axis=1)
        # During release the last safe digit configuration must remain feasible.
        # Its joints can then move around a housing before returning to C.
        existing = np.abs(previous-self.open_q).reshape(4, 4).max(axis=1)
        budget = np.repeat(np.maximum(excursion, existing), 4)
        lowest = np.maximum(self.model.lower, previous-travel)
        if self.uses_rgbd:
            # An unsigned measured hinge cannot justify hyperextension. From a
            # legacy/reset posture below zero, allow a rate-bounded return.
            lowest[14:] = np.maximum(lowest[14:], np.minimum(0., previous[14:]+travel[14:]))
        highest = np.minimum(self.model.upper, previous+travel)
        lower = np.clip(self.open_q-budget, lowest, highest)
        upper = np.clip(self.open_q+budget, lowest, highest)
        if self.uses_rgbd:
            # Unknown digit identity cannot introduce motion. If all three roots
            # overlap, hold the shared thumb as well; independently observed wrist motion continues.
            fixed = np.repeat(~np.r_[traceable, traceable.any()], 4)
            lower[fixed] = upper[fixed] = previous[fixed]
        active = upper-lower > 1.e-9
        q = np.clip(previous, lower, upper)
        if active.any():
            def objective(x):
                q[active] = x
                return evaluate(q)
            solved = least_squares(lambda x: objective(x)[0], q[active],
                                   jac=lambda x: objective(x)[1][:, active],
                                   bounds=(lower[active], upper[active]), max_nfev=16, gtol=1.e-9)
            q[active] = solved.x
        return q

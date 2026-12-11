"""Continuous wrist-local hand IK. No gesture states or contact commands."""
import numpy as np
from scipy.optimize import least_squares

from hand_shape import PalmRegistration
from retarget import HUMAN, PROXIMAL, ROWS, direction_alignment, human_features, palm_basis, unit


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
        self.palm = PalmRegistration(reference)
        self.basis = palm_basis(reference)
        ref = reference @ self.basis
        self.open_q = np.asarray(open_q, dtype=float).copy()
        self.open_bones = unit(np.diff(ref[HUMAN], axis=1))
        self.human_open, directions = human_features(ref)
        links, robot_dirs, _, _ = model.kinematics(open_q)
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
        self.bias_limit = .1*np.minimum(model.pad_radii[:3], model.pad_radii[3])
        self.open_span = np.linalg.norm(self.robot_open[:3]-self.robot_open[3], axis=1)
        opening = surface_gaps(observation)
        self.uses_mesh = opening is not None
        if not self.uses_mesh:
            opening = np.linalg.norm(self.human_open[:3]-self.human_open[3], axis=1)
        if np.any(opening < 1.e-5):
            raise ValueError("C 帧的拇指与长指须保持张开")
        self.gap_scale = (self.open_span-self.radii)/opening
        self.status = "continuous_surface" if self.uses_mesh else "continuous_landmarks"

    def step(self, points, observation, previous, dt, measured=None, restart=False):
        registered, _ = self.palm.register(points)
        local = registered @ self.basis
        tips, directions = human_features(local)
        if self.uses_mesh:
            gaps = surface_gaps(observation)
            if gaps is None:
                raise ValueError("本次标定使用指端表面，等待同类观测")
        else:
            # Legacy packet tips are surface landmarks, not measured pad centres.
            # Their distance can overestimate the true opening; never subtract
            # an assumed finger thickness to turn a positive gap into contact.
            gaps = np.linalg.norm(tips[:3]-tips[3], axis=1)
        span = self.radii+self.gap_scale*gaps
        if measured is None or restart:
            self.servo_bias.fill(0.)
        else:
            # Common output feedback for opening and closing, for all three
            # apertures. Account only for observed servo deflection; a perfect
            # plant gets zero correction, including when the surfaces touch.
            commanded_pads = self.model.kinematics(previous)[0][:, 4]
            measured_pads = self.model.kinematics(measured)[0][:, 4]
            deflection = (np.linalg.norm(measured_pads[:3]-measured_pads[3], axis=1)
                          - np.linalg.norm(commanded_pads[:3]-commanded_pads[3], axis=1))
            # The uncompensated plant missed tangent commands by up to 0.92 mm.
            # Bound the disturbance estimate to a tenth of the smaller robot pad radius.
            bounded = np.clip(deflection, -self.bias_limit, self.bias_limit)
            # The servo traverses the last command over one camera interval.
            # Correct its load estimate over successive feedback updates. Applying
            # all of a moving servo's lag at once made a stationary gap oscillate.
            self.servo_bias += .5*(bounded-self.servo_bias)
        wrist_targets = self.robot_open+self.scale[:, None]*(tips-self.human_open)
        direction_targets = (self.rotation @ directions[..., None])[..., 0]
        # Local sensitivity of reciprocal span, normalized to one at C.
        # A positive observed gap always maps to a positive target at both
        # approach and release; all three pairs are evaluated on every frame.
        precision = (self.open_span/span)**2
        identity = np.eye(4)
        starting_clearance = (self.housing_guard.housing_residual(previous)
                              if self.housing_guard is not None else None)
        last_x = residual = jacobian = None

        def evaluate(q):
            nonlocal last_x, residual, jacobian
            if last_x is not None and np.array_equal(q, last_x):
                return residual, jacobian
            links, dirs, pad_jac, dir_jac = self.model.kinematics(q)
            pads = links[:, 4]
            delta = pads[:3]-pads[3]
            distances = np.linalg.norm(delta, axis=1)
            normals = delta/np.maximum(distances[:, None], 1.e-9)
            pad_full = np.einsum("fij,fg->figj", pad_jac, identity).reshape(4, 3, 16)
            dir_full = np.einsum("fsij,fg->fsigj", dir_jac, identity).reshape(4, 2, 3, 16)
            gap_jac = np.einsum("fi,fij->fj", normals, pad_full[:3]-pad_full[3])
            joint_regularizer = .002  # metres per radian, selects nearby equivalent IK solutions
            residual = np.concatenate((precision*(distances+self.servo_bias-span), (pads-wrist_targets).ravel(),
                                       (self.levers[..., None]*(dirs-direction_targets)).ravel(),
                                       joint_regularizer*(q-previous)))
            jacobian = np.vstack((precision[:, None]*gap_jac, pad_full.reshape(12, 16),
                                  (self.levers[..., None, None]*dir_full).reshape(24, 16),
                                  joint_regularizer*np.eye(16)))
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
        highest = np.minimum(self.model.upper, previous+travel)
        lower = np.clip(self.open_q-budget, lowest, highest)
        upper = np.clip(self.open_q+budget, lowest, highest)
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

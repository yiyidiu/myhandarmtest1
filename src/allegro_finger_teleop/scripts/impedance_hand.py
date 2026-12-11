"""The explicitly selected contact-assisted object impedance scene."""
import numpy as np

from hand_shape import HandShape
from retarget import HUMAN, Retargeter, ThumbFilter, unit
from side_contact_tracker import SideContactTracker


class ImpedanceHand:
    def __init__(self, model, open_q, reference, ref, middle_weights, object_pinch, pinch_references, guard):
        self.model = model
        self.object_pinch = object_pinch
        self.housing_guard = guard
        self.retargeter = Retargeter(model, open_q, reference, middle_weights)
        self.basis = self.retargeter.basis
        self.shape = HandShape(reference, ref["hand_landmarks"], ref.get("measured_wrist_rotation_row_major"))
        self.side_pinch = SideContactTracker(pinch_references)
        self.thumb_filter = ThumbFilter(reference)
        self.last_hand_goal = self.side_pose = self.last_side_shape = None
        self.goal_velocity = np.zeros((4, 4))

    @property
    def status(self):
        unresolved = (self.side_pinch.partner is None and
                      (self.side_pinch.evaluating_single_pair or
                       (self.shape.edge_on and self.shape.hidden_partners.any())))
        return "pinch_unresolved" if unresolved and not self.retargeter.contacts else self.retargeter.gesture

    def interrupt(self, same_hand, restart=False):
        self.shape.interrupt()
        self.side_pinch.interrupt(same_hand=same_hand)
        if restart:
            self.side_pose = self.last_side_shape = None
            self.retargeter.settled_thumb = self.retargeter.fist_thumb_target = None

    def filter_finger_goals(self, goal, previous, prior_goal, dt, restart):
        """Give each digit more bandwidth during sustained angular motion."""
        if restart:
            self.goal_velocity.fill(0.)
        rate = ((goal-prior_goal)/dt).reshape(4, 4)
        self.goal_velocity += (rate-self.goal_velocity)*dt/(dt+1./(2*np.pi*2.))
        cutoff = np.minimum(18., 1.5+3.*np.max(np.abs(self.goal_velocity), axis=1))
        gain = np.repeat(dt/(dt+1./(2*np.pi*cutoff)), 4)
        return previous + gain*(goal-previous)

    def step(self, points, observation, rotation, capture, previous, dt, measured, sim_time, resuming, reasons):
        previous_partner = self.side_pinch.partner
        pair = self.side_pinch.match(points, rotation, observation, capture)
        if pair is not None and pair[1] != previous_partner:
            self.side_pose = self.last_side_shape = None
        shape = self.shape.update(points, observation, rotation,
                                  released_partner=previous_partner if pair is None else None)
        observed, separated, only = self.shape.observed_tip, self.shape.separated_tip, self.shape.edge_on
        if pair is not None:
            source, partner = pair
            # Rebind the currently measured bend to its own knuckle. Do
            # not drive the other finger from the mislabeled, bent chain.
            current, _ = self.shape.register(points)
            exchange = ((source, partner), (partner, source)) if source != partner else ((source, source),)
            for dest, src in exchange:
                chain = HUMAN[dest]
                bones = unit(np.diff(current[HUMAN[src]], axis=0))
                shape[chain[1:]] = current[chain[0]] + np.cumsum(bones*self.shape.lengths[dest, :, None], axis=0)
            shape[HUMAN[3]] = current[HUMAN[3]]
            if self.side_pinch.partial_view and self.last_side_shape is not None:
                # A short loss of the pads can preserve their identity but
                # cannot establish a new articulation of a bystander.
                shape = self.last_side_shape.copy()
            elif self.side_pinch.same_pair_shape and self.side_pose is not None:
                digits = [0, 1, 2, 3] if self.side_pinch.same_free_shapes else [partner, 3]
                shape[HUMAN[digits]] = self.side_pose[HUMAN[digits]]
            else:
                self.side_pose = shape.copy()
            if self.last_side_shape is not None and self.side_pinch.confirmed:
                # A relabelled bend measures the selected finger. Corroborate
                # each free digit independently before changing its posture.
                supported = self.shape.image_motion.copy()
                if source != partner:
                    supported[source] &= self.shape.image_motion[partner]
                keep = (np.arange(3) != partner) & ~supported
                held = HUMAN[:3][keep]
                shape[held] = self.last_side_shape[held]
            observed = np.arange(3) == partner
            separated, only = ~observed, True
        elif self.side_pinch.evaluating_single_pair or (previous_partner is not None and self.shape.edge_on):
            # An unresolved silhouette is not a new index contact. Keep the
            # continuous shape tasks, including opening, active meanwhile.
            observed, only = np.zeros(3, dtype=bool), True
        self.last_side_shape = shape.copy() if pair is not None else None
        direct_thumb = self.shape.fist_thumb and pair is None and not observed.any()
        filtered = self.thumb_filter.update(shape, dt, direct=direct_thumb)
        # Gazebo effort feedback can overshoot a stop by a few microradians.
        # Do not seed the smoothing state outside the URDF command bounds:
        # it would converge from outside and reject every whole-hand frame.
        prior_goal = previous if resuming or self.last_hand_goal is None else self.last_hand_goal
        goal = self.retargeter.step(filtered, prior_goal, dt, measured=measured,
                                    observed_tip=observed, separated_tip=separated, retained_only=only,
                                    approach_digit=None,
                                    stationary_pair=self.side_pinch.same_pair_shape,
                                    fist_thumb=False)
        if resuming or self.last_hand_goal is None:
            self.object_pinch.partners = ()
        goal = self.object_pinch.approach(goal, previous, self.retargeter.contacts, dt)
        goal = self.object_pinch.apply(goal, measured, shape, self.retargeter.contacts, sim_time)
        if self.shape.edge_on and self.shape.hidden_partners.any():
            # HandShape already holds unobserved human joints. Continue
            # reaching their last accepted target instead of stranding a
            # partially executed robot trajectory when a knuckle is hidden.
            reasons.append("侧视下部分指位待确认，继续跟随已确认手形")
        averaged = goal
        if self.shape.image_required:
            averaged = self.filter_finger_goals(goal, previous, prior_goal, dt,
                                                resuming or self.last_hand_goal is None)
            if pair is not None:
                # The identified pads already have a speed-bounded IK goal.
                # Filtering that limited step again slowed short changes of partner.
                participants = np.unique([source, partner, 3])
                averaged.reshape(4, 4)[participants] = goal.reshape(4, 4)[participants]
            elif direct_thumb:
                averaged[12:] = goal[12:]
        limit = self.model.speed*dt
        command = np.clip(averaged, np.maximum(self.model.lower, previous-limit),
                         np.minimum(self.model.upper, previous+limit))
        if self.housing_guard is not None:
            safe = self.housing_guard.limit_hand(previous, command)
            limited = np.abs(safe - command) > 1e-8
            goal[limited] = safe[limited]
            self.goal_velocity.reshape(-1)[limited] = 0.
            command = safe
        self.last_hand_goal = goal
        return command

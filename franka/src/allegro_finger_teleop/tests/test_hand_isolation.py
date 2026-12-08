"""Wrist-only motion, simultaneous digit articulation and thumb contact selection."""
import unittest
import numpy as np

from test_retarget import HUMAN, OPEN, PACKAGE, Retargeter, human_hand, load_robot, matrices, Rotation, settle
from test_wrist_hand import PALM_TO_CAMERA, READY, arm_model
from hand_shape import HandShape
from wrist_arm import WristArm
from perception_hamer.src.finger_observation import visible_calibration_palm


def project(hand, rotation, position):
    camera = hand @ rotation.T + position
    return 606*camera[:,:2]/camera[:,2:3] + [319.,249.]

def image_observation(hand, rotation, position):
    return dict(image_landmarks_px=project(hand, rotation, position),
                surface_depths_m=(hand @ rotation.T + position)[:, 2])


class HandIsolation(unittest.TestCase):
    def test_thumb_cap_can_hit_the_side_before_the_two_fingertips_meet(self):
        robot = load_robot()
        solver = Retargeter(robot, np.array(OPEN), human_hand())
        finger = 1
        positions = np.zeros((4, 5, 3))
        positions[finger, 3, 2] = -.027
        span = robot.pad_radii[finger] + robot.pad_radii[3]
        for axial, expected in ((-.0043, True), (.0043, False)):
            positions[3, 4] = [span, 0., axial]
            positions[3, 3] = positions[3, 4]+[.042, 0., 0.]
            self.assertEqual(solver.tip_against_side(positions, finger), expected)

    def test_observed_frontal_middle_pinch_can_have_a_partially_flexed_index(self):
        from side_pinch import SidePinchIdentity
        tracker = SidePinchIdentity()
        local = np.zeros((21, 3))
        local[[8, 12, 16, 20], 0] = [.58, .16, .90, 1.15]
        pixels = np.zeros((21, 2))
        depth = np.full(21, .70)
        view = pixels, depth, 1
        for _ in range(3):
            tracker._identify(local, np.eye(3), .07, True, view, view)
        self.assertTrue(tracker.ready[1])

    def setUp(self):
        self.model = load_robot()
        self.open = human_hand()
        self.position = np.array([0., 0., .65])

    def test_confident_complete_fist_and_reopen_without_auxiliary_frame(self):
        from test_fingertip_graph import folded_fist
        from test_wrist_hand import long_hand
        shape = HandShape(self.open, image_observation(self.open, PALM_TO_CAMERA, self.position), PALM_TO_CAMERA)
        obs = dict(image_landmarks_px=None, confidence=.95)
        fist = folded_fist()
        for pose in (fist, self.open, fist):
            for _ in range(2):
                accepted = shape.update(pose, obs, PALM_TO_CAMERA)
            np.testing.assert_allclose(accepted[HUMAN[:3]], pose[HUMAN[:3]], atol=1e-8)
        # With no valid primary observation, disappearance must still hold.
        np.testing.assert_allclose(shape.update(self.open, {'image_landmarks_px':None}, PALM_TO_CAMERA), accepted)
        # Straighten the fingers while their MCPs still point toward the palm.
        # Reopening does not require returning to the exact C-calibration pose.
        extended = self.open.copy()
        for f in range(3):
            extended[HUMAN[f]] = long_hand(f, [1.,0.,0.])[HUMAN[f]]
        for _ in range(2):
            accepted = shape.update(extended, obs, PALM_TO_CAMERA)
        np.testing.assert_allclose(accepted[HUMAN[:3]], extended[HUMAN[:3]], atol=1e-8)

    def test_side_contact_identity_uses_resolvable_primary_projection(self):
        from perception_hamer.src.finger_observation import normalized_thumb_tip_gaps
        shape = HandShape(self.open)
        middle = human_hand([0,.85,0,0], pinch=1)
        rotation = matrices(Rotation.from_euler('y', 70, degrees=True)) @ PALM_TO_CAMERA
        xy = (middle @ rotation.T)[:, :2]*1000+[320,240]
        order = np.arange(21)
        order[np.r_[6:9,10:13]] = np.r_[10:13,6:9]
        gaps = normalized_thumb_tip_gaps(middle)[[1,0,2]]
        obs = dict(image_landmarks_px=xy[order], surface_depths_m=np.full(21,.8), independent_tip_gaps=gaps)
        corrected = shape.contact_observation(middle, rotation, obs)
        np.testing.assert_allclose(corrected['image_landmarks_px'][12], xy[12])
        shape.edge_on = True
        shape.opposition_support(middle, corrected)
        np.testing.assert_array_equal(shape.observed_tip, [False, True, False])

    def test_side_contact_reassociation_accepts_the_contact_gates_depth_bias(self):
        shape = HandShape(self.open)
        middle = human_hand([0, .85, 0, 0], pinch=1)
        rotation = matrices(Rotation.from_euler('y', 70, degrees=True)) @ PALM_TO_CAMERA
        # A primary depth bias must not veto an independently visible contact
        # whose projected position and partner remain uniquely identifiable.
        biased = middle.copy()
        biased[4] = middle[12] + rotation.T @ np.array([0., 0., .5*shape.width])
        xy = (biased @ rotation.T)[:, :2]*1000+[320, 240]
        order = np.arange(21)
        order[np.r_[6:9, 10:13]] = np.r_[10:13, 6:9]
        obs = dict(image_landmarks_px=xy[order], surface_depths_m=np.full(21, .8),
                   independent_tip_gaps=np.array([.12, 1.5, 1.8]))
        corrected = shape.contact_observation(biased, rotation, obs)
        np.testing.assert_allclose(corrected['image_landmarks_px'][12], xy[12])
        shape.edge_on = True
        shape.opposition_support(biased, corrected)
        np.testing.assert_array_equal(shape.observed_tip, [False, True, False])

    def test_native_projection_requires_measured_depth_to_recover_a_missed_curl(self):
        middle = human_hand([0, .85, 0, 0], pinch=1)
        side = matrices(Rotation.from_euler('y', 70, degrees=True)) @ PALM_TO_CAMERA
        auxiliary = image_observation(self.open, side, self.position)
        actual = image_observation(middle, side, self.position)
        obs = dict(auxiliary, confidence=.95,
                   primary_image_landmarks_px=actual['image_landmarks_px'],
                   primary_surface_depths_m=actual['surface_depths_m'])
        shape = HandShape(self.open)
        # Do not substitute a model prediction for missing physical depth.
        missing = dict(obs, primary_surface_depths_m=None)
        self.assertIsNone(shape.projected_sensor_contact(middle, missing))
        different_depth = np.asarray(actual['surface_depths_m']).copy()
        different_depth[12] = different_depth[4]+.08
        self.assertIsNone(shape.projected_sensor_contact(
            middle, dict(obs, primary_surface_depths_m=different_depth)))
        # This must also work when the auxiliary view label is wrong.
        for edge in (False, True):
            shape = HandShape(self.open)
            shape.edge_on = edge
            corrected = shape.contact_observation(middle, side, obs)
            shape.opposition_support(middle, corrected)
            np.testing.assert_array_equal(shape.observed_tip, [False, True, False])

    def test_new_side_pinch_clears_previous_frontal_separation(self):
        from perception_hamer.src.finger_observation import normalized_thumb_tip_gaps
        shape = HandShape(self.open)
        retarget = Retargeter(self.model, OPEN, self.open)
        front = image_observation(self.open, PALM_TO_CAMERA, self.position)
        front['independent_tip_gaps'] = normalized_thumb_tip_gaps(self.open)
        for _ in range(3):
            shape.opposition_support(self.open, front)
        self.assertTrue(shape.separated_tip[0])
        index = human_hand([.85, 0, 0, 0], pinch=0)
        side = matrices(Rotation.from_euler('y', 70, degrees=True)) @ PALM_TO_CAMERA
        obs = image_observation(index, side, self.position)
        obs['independent_tip_gaps'] = normalized_thumb_tip_gaps(index)
        shape.edge_on = True
        shape.opposition_support(index, obs)
        self.assertTrue(shape.observed_tip[0])
        self.assertFalse(shape.separated_tip[0])
        _, _, pinch, span, _ = retarget.targets(index, .04, shape.observed_tip, shape.separated_tip, True)
        self.assertEqual(pinch[0], 1.)
        self.assertAlmostEqual(span[0], sum(self.model.pad_radii[[0, 3]]))

    def test_little_side_recovers_a_permuted_finger_without_predicting_the_sequence(self):
        from side_pinch import SidePinchIdentity
        from unittest.mock import patch
        tracker = SidePinchIdentity()
        across = self.open[5]-self.open[17]
        across /= np.linalg.norm(across)
        along = self.open[9]-self.open[0]
        along -= across*(across @ along)
        along /= np.linalg.norm(along)
        front = np.array([across, along, np.cross(across, along)])
        side = np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]]) @ front

        def observation(points, rotation):
            camera = points @ rotation.T
            pixels = 900*camera[:, :2] + [320, 240]
            depth = .8 + camera[:, 2]
            return dict(confidence=.9, image_landmarks_px=pixels, surface_depths_m=depth,
                        primary_image_landmarks_px=pixels, primary_surface_depths_m=depth)

        poses = [human_hand(np.eye(4)[f]*.85, pinch=f, spread=.12) for f in range(3)]
        for f in (2, 0, 1):
            for _ in range(3):
                tracker.match(poses[f], front, observation(poses[f], front))
        for f in (2, 1, 2, 0):
            # Both estimators name the visible bent chain 'index'. Palm anchors
            # and the measured depths at the finger pixels stay on the same hand.
            order = np.arange(21)
            order[HUMAN[[0, f], 1:].ravel()] = HUMAN[[f, 0], 1:].ravel()
            mislabeled = poses[f][order]
            obs = observation(mislabeled, side)
            unknown = dict(obs, surface_depths_m=[None]*21, primary_surface_depths_m=[None]*21)
            self.assertIsNone(tracker.match(mislabeled, side, unknown))
            self.assertEqual(tracker.match(mislabeled, side, obs, 1.), (0, f))
            # A different template label alone must not move a contact that
            # is still visible at the same position and at the same depths.
            with patch.object(tracker, '_identify', return_value=(0, (f+1) % 3)):
                self.assertEqual(tracker.match(mislabeled, side, obs, 1.02), (0, f))
            # A second bent finger inferred in 3-D must not undo the same
            # visible contact. A free finger may still move towards the lens.
            ambiguous = mislabeled.copy()
            width = np.linalg.norm(ambiguous[5]-ambiguous[17])
            ambiguous[12] = ambiguous[4]+[.4*width, 0., 0.]
            self.assertEqual(tracker.match(ambiguous, side, obs, 1.04), (0, f))
            self.assertTrue(tracker.same_pair_shape and tracker.same_free_shapes)
            shifted_depth = np.array(obs['surface_depths_m'])
            shifted_depth[10:13] += .035
            moving = dict(obs, surface_depths_m=shifted_depth, primary_surface_depths_m=shifted_depth)
            self.assertEqual(tracker.match(ambiguous, side, moving, 1.08), (0, f))
            self.assertTrue(tracker.same_pair_shape)
            self.assertFalse(tracker.same_free_shapes)
            self.assertEqual(tracker.match(ambiguous, side, unknown, 1.14), (0, f))
            self.assertIsNone(tracker.match(ambiguous, side, unknown, 1.24))
            self.assertEqual(tracker.match(mislabeled, side, obs, 1.28), (0, f))
            # The fingertip and the thumb can both lose depth while their
            # proximal joints are still observable relative to the wrist.
            wrist_depth = np.array(obs['surface_depths_m'])+.03
            wrist_depth[[4, 8]] = np.nan
            occluded = dict(obs, image_landmarks_px=None, surface_depths_m=None,
                            primary_surface_depths_m=wrist_depth)
            self.assertEqual(tracker.match(ambiguous, side, occluded, 1.45), (0, f))
            self.assertFalse(tracker.partial_view)
            free_moved = wrist_depth.copy()
            free_moved[10:13] += .035
            self.assertEqual(tracker.match(ambiguous, side, dict(occluded, primary_surface_depths_m=free_moved), 1.50), (0, f))
            self.assertFalse(tracker.same_free_shapes)
            self.assertIsNone(tracker.match(self.open, side, observation(self.open, side)))
            self.assertIsNone(tracker.partner)

        # A genuine switch can project to the same place on screen. The
        # measured move from index to ring in depth must end the old hold.
        for i, f in enumerate((0, 2, 1, 0)):
            self.assertEqual(tracker.match(poses[f], side, observation(poses[f], side), 2.+.05*i), (f, f))
        tracker.interrupt()

        # On the other side only the native projection may distinguish the
        # bent finger. Missing tip depth may retain but never acquire a pair.
        thumb_side = np.diag([-1., 1., -1.]) @ side
        for f in (1, 2, 0):
            pose = poses[f]
            obs = observation(pose, thumb_side)
            partial = dict(obs, image_landmarks_px=None, surface_depths_m=None)
            depth = np.array(partial['primary_surface_depths_m'])
            depth[HUMAN[f, -1]] = np.nan
            missing_tip = dict(partial, primary_surface_depths_m=depth)
            self.assertIsNone(tracker.match(pose, thumb_side, missing_tip, 1.))
            self.assertEqual(tracker.match(pose, thumb_side, partial, 1.1), (f, f))
            self.assertEqual(tracker.match(pose, thumb_side, missing_tip, 1.2), (f, f))
            self.assertIsNone(tracker.match(self.open, thumb_side, observation(self.open, thumb_side), 1.3))

    def test_relative_pip_depth_distinguishes_a_visible_bend_with_occluded_roots(self):
        from side_pinch import ROOTS, joint_row_depth
        pip = ROOTS+1
        projected = np.zeros((3,21,3))
        for k in range(3):
            projected[k,pip[k],2] = (.64, .28, -.22)[k]
        # The image names the bent chain index, but its measured relation to
        # the free PIPs matches the calibrated middle finger. Translation and
        # the surface visible at the MCP pixels are irrelevant to this cue.
        width = .070
        fallback = np.array([0., 1., 2.])
        for distance in (.55, .86):
            d = np.full(21, np.nan)
            d[ROOTS] = distance-.045
            d[pip] = distance+width*np.array([.28, 0., 0., 0.])
            self.assertEqual(joint_row_depth([(None, d, 0)], projected, width, fallback).argmin(), 1)
            d[pip[2:]] = np.nan
            np.testing.assert_array_equal(joint_row_depth([(None, d, 0)], projected, width, fallback), fallback)

    def test_fist_survives_view_deformation_but_can_open_a_digit_while_turning(self):
        from test_fingertip_graph import folded_fist
        from test_wrist_hand import long_hand
        from perception_hamer.src.finger_observation import finger_shape_signature
        def observe(hand, rotation):
            obs = image_observation(hand, rotation, self.position)
            obs.update(confidence=.95, shape_signatures=np.repeat(finger_shape_signature(hand)[None],2,axis=0))
            return obs
        face = PALM_TO_CAMERA
        shape = HandShape(self.open, observe(self.open, face), face)
        closed = folded_fist()
        for _ in range(3):
            accepted = shape.update(closed, observe(closed, face), face)
        wrong = closed.copy()
        wrong[HUMAN[0]] = long_hand(0, [.4,1.8,1.5])[HUMAN[0]]
        for angle in (15,30,45,60):
            rot = matrices(Rotation.from_euler('y',angle,degrees=True)) @ face
            np.testing.assert_allclose(shape.update(wrong, observe(wrong,rot),rot)[HUMAN[:3]],
                                       accepted[HUMAN[:3]], atol=1e-8)
        extended = closed.copy()
        extended[HUMAN[0]] = self.open[HUMAN[0]]
        for angle in (75,90):
            rot = matrices(Rotation.from_euler('y',angle,degrees=True)) @ face
            out = shape.update(extended, observe(extended,rot),rot)
        np.testing.assert_allclose(out[HUMAN[:3]], extended[HUMAN[:3]], atol=1e-8)

    def test_releasing_a_side_pinch_only_reopens_confirmed_bystanders(self):
        from test_fingertip_graph import folded_fist
        from test_wrist_hand import long_hand
        from perception_hamer.src.finger_observation import finger_shape_signature

        face = PALM_TO_CAMERA
        side = matrices(Rotation.from_euler('y', 80, degrees=True)) @ face

        def observe(hand, rotation):
            obs = image_observation(hand, rotation, self.position)
            obs.update(confidence=.63, shape_signatures=np.stack([finger_shape_signature(hand)]*2))
            return obs

        def release(hand, foreshortened=False):
            shape = HandShape(self.open, observe(self.open, face), face)
            for digit in range(3):
                shape.held[HUMAN[digit]] = long_hand(digit, [.3,.55,.35])[HUMAN[digit]]
            obs = observe(hand, side)
            shape.signature_reference[:] = finger_shape_signature(shape.held)
            if foreshortened:
                obs['shape_signatures'][1, 0, 0] -= .08
            return shape.update(hand, obs, side, released_partner=1)

        bystanders = HUMAN[[0, 2]]
        np.testing.assert_allclose(release(self.open)[bystanders], self.open[bystanders], atol=1e-8)
        np.testing.assert_allclose(release(self.open, foreshortened=True)[bystanders], self.open[bystanders], atol=1e-8)
        # Losing the partner label while the pads are close is not an observed opening.
        pinching = human_hand([0, .85, 0, 0], pinch=1)
        self.assertTrue(np.all(np.linalg.norm((release(pinching)-self.open)[bystanders[:, -1]], axis=1) > .03))
        fist = folded_fist()
        np.testing.assert_allclose(release(fist)[HUMAN[:3]], fist[HUMAN[:3]], atol=1e-8)

    def test_edge_on_identity_requires_visible_pair_evidence_and_release(self):
        from perception_hamer.src.finger_observation import normalized_thumb_tip_gaps
        face = PALM_TO_CAMERA
        side = matrices(Rotation.from_euler("y", 89, degrees=True)) @ face
        shape = HandShape(self.open, image_observation(self.open, face, self.position), face)
        retarget = Retargeter(self.model, OPEN, self.open)
        def observe(mano, image_hand, rotation, count=6, with_depth=True):
            for _ in range(count):
                obs = image_observation(image_hand, rotation, self.position)
                if not with_depth:
                    obs.pop("surface_depths_m")
                obs["independent_tip_gaps"] = normalized_thumb_tip_gaps(image_hand)
                held = shape.update(mano, obs, rotation)
                retarget.targets(held, .04, shape.observed_tip, shape.separated_tip, shape.edge_on)
        index, middle, ring = [human_hand(np.eye(4)[f] * .85, pinch=f) for f in range(3)]
        observe(middle, index, side)
        self.assertTrue(shape.edge_on)
        self.assertFalse(retarget.contacts)
        self.assertTrue(shape.held_digits[3])
        observe(index, index, side, with_depth=False)
        self.assertFalse(retarget.contacts)
        observe(index, index, side)
        self.assertEqual(retarget.contacts, ((0, 3),))
        self.assertFalse(shape.held_digits[3])
        observe(ring, ring, face)
        self.assertFalse(shape.edge_on)
        self.assertEqual(retarget.contacts, ((2, 3),))
        observe(index, ring, side)
        self.assertEqual(retarget.contacts, ((2, 3),))
        observe(self.open, self.open, side)
        self.assertFalse(retarget.contacts)
        self.assertFalse(shape.hidden_partners.any())
        observe(middle, middle, face)
        self.assertEqual(retarget.contacts, ((1, 3),))

    def test_fixed_shape_and_simultaneous_real_articulation(self):
        shape = HandShape(self.open, image_observation(self.open, PALM_TO_CAMERA, self.position), PALM_TO_CAMERA)
        rng = np.random.RandomState(362)
        for deg in [5,20,35,55,75,95,120,80,40,15,0]:
            rot = matrices(Rotation.from_euler('y',deg,degrees=True)) @ PALM_TO_CAMERA
            pos = self.position + [.06*np.sin(np.deg2rad(deg)), .015, .07]
            false_curl = human_hand([.20,.15,.10,.18])
            noisy = false_curl*1.08+[.006,-.001,.018]+rng.normal(0,.00025,(21,3))
            # Independent image retains a rigid, open hand despite the model's false curl.
            clean = shape.update(noisy, image_observation(self.open,rot,pos), rot)
            np.testing.assert_allclose(clean,self.open,atol=1e-8)
        rot = matrices(Rotation.from_euler('y',32,degrees=True)) @ PALM_TO_CAMERA
        pinched = human_hand([0,1,0,0],pinch=1)
        for _ in range(2):
            current = shape.update(pinched,dict(image_landmarks_px=project(pinched,rot,self.position)),rot)
        mapped = Retargeter(self.model,OPEN,self.open)
        q = settle(mapped,current)
        self.assertEqual(mapped.gesture,'thumb_middle_tip')
        self.assertGreater(np.max(np.abs(q[4:8]-OPEN[4:8])),.5)
        np.testing.assert_allclose(current[HUMAN[[0,2]]],self.open[HUMAN[[0,2]]],atol=1e-8)
        # On losing the image, hold the already bent pose, including when the model predicts opening.
        np.testing.assert_equal(shape.update(self.open,dict(image_landmarks_px=None),rot),current)
        np.testing.assert_equal(shape.update(self.open,{},rot),current)
        for deg in [45,60,80,30]:
            rot = matrices(Rotation.from_euler('y',deg,degrees=True)) @ PALM_TO_CAMERA
            recovered = shape.update(pinched,dict(image_landmarks_px=project(pinched,rot,self.position)),rot)
            np.testing.assert_allclose(recovered,current,atol=1e-8)
        fist = human_hand([1,1,1,1])
        for _ in range(2):
            fitted = shape.update(fist,dict(image_landmarks_px=project(fist,rot,self.position)),rot)
        q = settle(mapped,fitted)
        self.assertEqual(mapped.gesture,'power_grasp')
        self.assertGreater(np.min(np.mean(q[:12].reshape(3,4)[:,1:],axis=1)),.55)

    def test_gradual_depth_flexion_during_wrist_translation(self):
        rot = PALM_TO_CAMERA
        filt = HandShape(self.open, image_observation(self.open, rot, self.position), rot)
        first, path = None, []
        for fraction in np.linspace(0, 1, 61):
            hand = human_hand([0, fraction, 0, 0])
            pos = self.position + [.04*fraction, -.02*fraction, .09*fraction]
            current = filt.update(hand, image_observation(hand, rot, pos), rot)
            tip_change = np.linalg.norm(current[12]-self.open[12])
            if first is None and tip_change > .008:
                first = fraction
            path.append(tip_change)
            np.testing.assert_allclose(current[HUMAN[[0,2,3]]],self.open[HUMAN[[0,2,3]]],atol=1e-8)
        self.assertIsNotNone(first)
        self.assertLess(first,.24)
        self.assertLess(np.linalg.norm(current[12]-hand[12]),.011)
        self.assertGreater(max(path),.07)

    def test_depth_reference_recovers_after_changing_view(self):
        rot = matrices(Rotation.from_euler('y', 24, degrees=True)) @ PALM_TO_CAMERA
        filt = HandShape(self.open, image_observation(self.open, PALM_TO_CAMERA, self.position), PALM_TO_CAMERA)
        for _ in range(5):
            resting = filt.update(self.open, image_observation(self.open, rot, self.position), rot)
            np.testing.assert_allclose(resting, self.open, atol=1e-8)
        for fraction in np.linspace(0, .18, 18):
            bent = human_hand([0, fraction, 0, 0])
            result = filt.update(bent, image_observation(bent, rot, self.position), rot)
        self.assertGreater(np.linalg.norm(result[12]-self.open[12]), .014)
        np.testing.assert_allclose(result[HUMAN[[0,2]]], self.open[HUMAN[[0,2]]], atol=1e-8)

    def test_fist_transitions_and_individual_knuckles(self):
        m=Retargeter(self.model,OPEN,self.open)
        for f in range(3):
            for site in range(4):
                targeted=human_hand(np.eye(4)[f]*.74,pinch=f,pinch_site=site)
                m.targets(targeted)
                self.assertEqual(m.contact_site,(f,site))
                for t in (.65,.8,1.):
                    m.targets(human_hand([t]*4))
                    self.assertIsNone(m.contact_site)
                    self.assertEqual(m.gesture,'power_grasp')
        # Check each target-point Jacobian against FK, independent of the thumb solver.
        q=np.linspace(.1,.8,16)
        for f in range(3):
            for site in range(4):
                kin=self.model.kinematics(q,(f,site))
                for j in range(4):
                    dq=q.copy()
                    dq[4*f+j]+=1e-7
                    actual=(self.model.kinematics(dq)[0][f,site+1]-kin[0][f,site+1])/1e-7
                    np.testing.assert_allclose(actual,kin[4][:,j],atol=1e-7)

    def test_recorded_wrist_turn_with_open_fingers(self):
        with np.load(PACKAGE/'data/recorded_left_hand.npz') as a:
            ci=int(a['calibration_index'])
            points,xy,raw=(a[k] for k in ('points','image_landmarks_px','measured_wrist_rotation_row_major'))
            self.assertFalse(visible_calibration_palm(dict(points=points[0],image_landmarks_px=xy[0]),raw[0]))
            self.assertTrue(visible_calibration_palm(dict(points=points[ci],image_landmarks_px=xy[ci]),raw[ci]))
            depths = a['surface_depths_m']
            signatures = a['shape_signatures']
            def observation(i):
                return dict(image_landmarks_px=xy[i], surface_depths_m=depths[i], shape_signatures=signatures[i])
            filt = HandShape(points[ci], observation(ci), raw[ci])
            for i in range(ci,len(points)):
                np.testing.assert_allclose(filt.update(points[i], observation(i), raw[i]), points[ci], atol=.002)
            relative=np.einsum('ji,njk->nik',raw[ci].reshape(3,3),raw.reshape(-1,3,3)[ci:])
            angles=np.arccos(np.clip((np.trace(relative,axis1=1,axis2=2)-1)/2,-1,1))
            self.assertGreater(max(angles),np.deg2rad(60))

    def test_pivot_moves_about_selected_reference(self):
        m=arm_model()
        hrot=PALM_TO_CAMERA
        ref=dict(wrist_position_m=self.position,palm_rotation_row_major=hrot)
        mapper=WristArm(m,ref,Retargeter(self.model,OPEN,self.open).basis,READY)
        # A change of pivot only transports the rigid offset. Joint and angular conventions coincide.
        h1=matrices(Rotation.from_euler('y',.40))@hrot
        pc,rc=mapper.target(self.position,hrot)
        pp,rp=mapper.target(self.position,h1)
        m.control_point='wrist'
        pw,rw=mapper.target(self.position,h1)
        np.testing.assert_allclose(pp,pc,atol=1e-10)
        np.testing.assert_allclose(rp,rw,atol=1e-10)
        np.testing.assert_allclose(pw-rw@m.wrist_to_palm,pc-rc@m.wrist_to_palm,atol=1e-10)


if __name__ == '__main__':
    unittest.main()

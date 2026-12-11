"""Free motion regressions for aperture tracking, fingertip identity and release."""
import unittest

import numpy as np
from test_retarget import OPEN, PROJECT, ROBOT, human_hand, load_robot
from perception_hamer.src.mano_surface_gaps import ManoSurfaceGaps
from test_fingertip_graph import aim_finger, opposition
from test_wrist_hand import long_hand
from arm_reference import SelfClearance
from continuous_hand import ContinuousHand
from retarget import HUMAN, unit


def surface_observation(points):
    # Only this synthetic hand uses four ball centres of known 5 mm radius as its markers.
    span = np.linalg.norm(points[[8, 12, 16]] - points[4], axis=1)
    return {"distal_surface_gaps_m": np.maximum(span - .010, 0.)}


class ContinuousGeometryTests(unittest.TestCase):
    def setUp(self):
        self.model = load_robot()
        self.reference = human_hand()
        self.open_observation = surface_observation(self.reference)
        self.mapping = ContinuousHand(self.model, OPEN, self.reference, self.open_observation)

    def test_mesh_face_distance_including_intersection(self):
        # Nearest points can lie inside faces or on intersecting edges, away from the vertices.
        triangle = np.array([[0., 0., 0.], [.01, 0., 0.], [0., .01, 0.]])
        crossing = [[.002, .002, -.004], [.002, .002, .004], [.004, .002, .001]]
        vertices = np.vstack((triangle + [.001, .001, .005], triangle + [.002, .001, .010],
                              crossing, triangle))
        meter = ManoSurfaceGaps(PROJECT / ".build/devel/lib/libfr3_arm_clearance.so",
                                np.arange(12).reshape(4, 3), np.repeat(np.eye(4), 3, axis=0), range(4))
        np.testing.assert_allclose(meter.distances(vertices), [.005, .010, 0.], atol=1.e-7)

    def test_positive_aperture_reversal_and_anatomical_identity(self):
        q = np.array(OPEN)
        for digit in range(3):
            results = []
            for gap in (.020, .005, .020, 0., .005):
                hand = opposition((digit,))
                tip = hand[HUMAN[digit, -1]]
                aim_finger(hand, HUMAN[3], tip + unit(hand[4] - tip) * (.010 + gap))
                observation = surface_observation(hand)
                # Old contact/gesture fields cannot change continuous free motion.
                observation.update(side_contact_loop={"visible": True}, independent_tip_gaps=[0., 0., 0.])
                for _ in range(26):
                    previous = q
                    q = self.mapping.step(hand, observation, previous, .05, measured=previous)
                    self.assertLessEqual(np.max(np.abs(q - previous) - self.model.speed * .05), 1.e-8)
                pads = self.model.kinematics(q)[0][:, 4]
                actual = np.linalg.norm(pads[digit] - pads[3]) - self.mapping.radii[digit]
                self.assertAlmostEqual(actual, self.mapping.gap_scale[digit] * gap, delta=.0015)
                results.append(actual)
            self.assertLess(abs(results[0] - results[2]), .0005)
            for _ in range(25):
                q = self.mapping.step(self.reference, self.open_observation, q, .05)

    def test_release_around_thumb_housing(self):
        # Command and measured servo bias from the formerly blocked release after middle-finger opposition.
        q = np.array([-.090833, .060833, .050833, .050833, .5698499, .0573197, -.0028996, .0503045,
                      .1047277, .0652723, .0552723, .0552723, .6438054, .9039884, .7664658, .9274517])
        bias = np.array([.0019131, .0049908, .0023810, .0005110, -.0029132, .0038668, .0025149, .0004701,
                         -.0001046, .0037013, .0015381, .0003958, .0006758, -.0001238, .0002893, -.0007853])
        description = (ROBOT / "urdf/fr3_allegro_left.urdf").read_text()
        joints = ["fr3_joint%d" % i for i in range(1, 8)] + self.model.names
        guard = SelfClearance(description, joints)
        self.addCleanup(guard.close)
        mapper = ContinuousHand(self.model, OPEN, self.reference, self.open_observation, guard)
        for _ in range(25):
            target = mapper.step(self.reference, self.open_observation, q, .05, measured=q + bias)
            q = guard.limit_hand(q, target)
        pads = self.model.kinematics(q)[0][:, 4]
        np.testing.assert_allclose(np.linalg.norm(pads[:3] - pads[3], axis=1), mapper.open_span, atol=.002)

    def test_same_articulation_under_a_rigid_quarter_turn(self):
        hand = opposition((1,))
        q = np.array(OPEN)
        for _ in range(8):
            q = self.mapping.step(hand, surface_observation(hand), q, .05)
        expected = self.mapping.step(hand, surface_observation(hand), q, .05)
        for sine in (-1., 1.):
            rotation = np.array([[0., 0., sine], [0., 1., 0.], [-sine, 0., 0.]])
            turned = hand @ rotation.T + [.02, -.03, .04]
            actual = self.mapping.step(turned, surface_observation(turned), q, .05)
            np.testing.assert_allclose(actual, expected, atol=1.e-6)

    def test_metacarpal_direction_derivative_and_occluded_hand(self):
        q = np.array(OPEN)
        q[12:] += [.17, .12, .2, .1]
        _, _, _, derivatives = self.model.kinematics(q, thumb_metacarpal=True)
        for j in range(4):
            delta = np.eye(16)[12+j]*1.e-6
            plus = self.model.kinematics(q+delta, thumb_metacarpal=True)[1][3, 0]
            minus = self.model.kinematics(q-delta, thumb_metacarpal=True)[1][3, 0]
            np.testing.assert_allclose((plus-minus)/2.e-6, derivatives[3, 0, :, j], atol=1.e-7)
        opened = self.open_observation['distal_surface_gaps_m']
        reference = dict(rgbd_fingers=dict(points=self.reference, gaps_m=opened, traceable=[True]*3))
        mapper = ContinuousHand(self.model, OPEN, self.reference, reference)
        uncertain = dict(points=opposition((1,)), gaps_m=[None]*3, bounds_m=[[0., None]]*3,
                         traceable=[False]*3)
        for stamp in (.05, .10, .50):
            target = mapper.step(uncertain['points'], dict(rgbd_fingers=uncertain), q, .05,
                                 measured=q, source_time=stamp)
            np.testing.assert_array_equal(target, q)

    def test_single_middle_finger_and_missing_surface(self):
        q = np.array(OPEN)
        hand = long_hand(1, [.65, .75, .6])
        for _ in range(20):
            q = self.mapping.step(hand, surface_observation(hand), q, .05)
        untouched = np.r_[0:4, 8:16]
        np.testing.assert_allclose(q[untouched], np.array(OPEN)[untouched], atol=1.e-7)
        self.assertGreater(np.linalg.norm(q[4:8] - np.array(OPEN)[4:8]), .4)
        with self.assertRaises(ValueError):
            self.mapping.step(hand, {}, q, .05)
        with self.assertRaises(ValueError):
            self.mapping.step(hand, {"distal_surface_gaps_m": [0., np.nan, .02]}, q, .05)
        legacy = ContinuousHand(self.model, OPEN, self.reference, {})
        self.assertEqual(legacy.status, "continuous_landmarks")
        np.testing.assert_allclose(legacy.step(self.reference, {}, np.array(OPEN), .05), OPEN, atol=1.e-8)


if __name__ == "__main__":
    unittest.main()

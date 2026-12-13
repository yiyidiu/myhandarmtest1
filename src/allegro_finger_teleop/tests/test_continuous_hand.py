"""Free motion regressions for aperture tracking, fingertip identity and release."""
import unittest

import numpy as np
from test_retarget import OPEN, PROJECT, ROBOT, human_hand, load_robot
from perception_hamer.src.mano_surface_gaps import ManoSurfaceGaps
from test_fingertip_graph import aim_finger, opposition
from test_wrist_hand import long_hand
from arm_reference import SelfClearance
from continuous_hand import ContinuousHand, _convex_gap, _cylinder_gap, _shell, distances, segment_duration
from surface_model import SurfaceModel
from retarget import HUMAN, unit


def surface_observation(points):
    # Only this synthetic hand uses four ball centres of known 5 mm radius as its markers.
    span = np.linalg.norm(points[[8, 12, 16]] - points[4], axis=1)
    return {"distal_surface_gaps_m": np.maximum(span - .010, 0.)}


def observed(points, gaps=None):
    if gaps is None:
        gaps = surface_observation(points)["distal_surface_gaps_m"]
    return dict(distal_surface_gaps_m=gaps, rgbd_fingers=dict(
        points=points, gaps_m=np.array(gaps), traceable=[True]*3))


def closed_hand(thumb):
    hand = human_hand()
    for k in range(3):
        hand[HUMAN[k]] = long_hand(k, [1.1, 1.4, 1.3])[HUMAN[k]]
    aim_finger(hand, HUMAN[3], thumb)
    return hand


class ObliquePinchTests(unittest.TestCase):
    def setUp(self):
        ref = human_hand()
        self.mapping = ContinuousHand(load_robot(), OPEN, ref, observed(ref), contact_travel=.0024)

    @staticmethod
    def _oblique_pinch(along):
        hand = long_hand(0, np.radians([60., 63., 20.]))
        axis = hand[8]-hand[7]
        normal = unit(np.cross(axis, [0., -1., 0.]))
        aim_finger(hand, HUMAN[3], hand[7]+along*axis+.009*normal)
        sample = observed(hand)
        sample["distal_surface_gaps_m"][0] = 0.
        sample["rgbd_fingers"]["gaps_m"][0] = 0.
        sample["rgbd_fingers"]["visible_slit"] = [False]*3
        sample.update(primary_image_landmarks_px=hand[:, 1:]*750.,
                      image_landmarks_px=hand[:, 1:]*750.,
                      primary_surface_depths_m=[.75]*21, surface_depths_m=[.75]*21)
        return hand, sample

    def test_contact_moves_from_pad_to_side_only_at_the_joint_end(self):
        q = np.array(OPEN)
        for along in (.6, .15):
            hand, sample = self._oblique_pinch(along)
            for _ in range(24):
                q = self.mapping.step(hand, sample, q, .05, measured=q)
            model = self.mapping.model
            caps, shafts = distances(model, model.forward(q, False))
            if along == .6:
                self.assertLessEqual(caps[0], 0.)
                self.assertGreater(shafts[0], 0.)
            else:
                self.assertGreater(caps[0], 0.)
                self.assertLessEqual(shafts[0], 0.)

    def test_opening_keeps_the_gap_on_the_same_two_pads(self):
        q = np.array(OPEN)
        hand, sample = self._oblique_pinch(.6)
        sample["distal_surface_gaps_m"][0] = .0005
        for _ in range(24):
            q = self.mapping.step(hand, sample, q, .05, measured=q)
        model = self.mapping.model
        self.assertLessEqual(distances(model, model.forward(q, False))[0][0], 0.)
        hand, sample = self._oblique_pinch(.15)
        sample["distal_surface_gaps_m"][0] = .013
        sample["rgbd_fingers"]["gaps_m"][0] = .013
        for _ in range(12):
            q = self.mapping.step(hand, sample, q, .05, measured=q)
        gap = distances(model, model.forward(q, False))[0][0]
        self.assertAlmostEqual(gap, .013, delta=.0005)

    def test_distant_false_return_cannot_pull_thumb_or_erase_a_slit(self):
        hand, sample = self._oblique_pinch(.6)
        d = sample["rgbd_fingers"]
        d["gaps_m"][2] = .001
        _, gaps, tip, missing, known, *_ = self.mapping._inputs(hand, sample, .05)
        self.assertTrue(tip[0])
        self.assertTrue(missing[2] and known[2])  # Still articulate, only repel the thumb.
        self.assertEqual(gaps[2], .001)
        d["gaps_m"][0] = .001
        d["visible_slit"][0] = True
        _, gaps, _, missing, *_ = self.mapping._inputs(hand, sample, .10)
        self.assertGreaterEqual(gaps[0], .001)
        self.assertTrue(missing[2])
        # A new pose without a supported pair must drop this exclusion.
        opened = human_hand()
        _, _, _, missing, *_ = self.mapping._inputs(opened, observed(opened), .15)
        self.assertFalse(missing[2])

    def test_oblique_pinch_may_bridge_only_a_short_loss_of_depth(self):
        hand, sample = self._oblique_pinch(.6)
        q = np.array(OPEN)
        for _ in range(24):
            q = self.mapping.step(hand, sample, q, .05, measured=q)
        image = sample["rgbd_fingers"]
        image["points"] = hand.copy()
        image["points"][8, 1] += .08
        sample["image_landmarks_px"][8, 0] += 70.
        sample["surface_depths_m"] = sample["primary_surface_depths_m"] = [None]*21
        image["traceable"][0] = False
        image["gaps_m"][0] = np.nan
        image["bounds_m"] = [[0., None]]+[[x, x] for x in image["gaps_m"][1:]]
        model = self.mapping.model
        q = self.mapping.step(hand, sample, q, .05, measured=q)
        self.assertLessEqual(distances(model, model.forward(q, False))[0][0], 0.)
        for _ in range(7):
            q = self.mapping.step(hand, sample, q, .05, measured=q)
        self.assertGreater(distances(model, model.forward(q, False))[0][0], 0.)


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

    def test_fifth_patch_is_a_fourth_distance_not_the_thumb(self):
        face = np.array([[0., 0., 0.], [.01, 0., 0.], [0., .01, 0.]])
        triangles = [face + [0., 0., z] for z in (.001, .003, .008, .015, .0)]
        meter = ManoSurfaceGaps(PROJECT / ".build/devel/lib/libfr3_arm_clearance.so",
                                np.arange(15).reshape(5, 3), np.repeat(np.eye(5), 3, axis=0), range(5))
        np.testing.assert_allclose(meter.distances(np.vstack(triangles)), [.001, .003, .008, .015])

    def test_rolling_contact_preserves_joint_motion_and_returns(self):
        mapping = ContinuousHand(self.model, OPEN, self.reference, observed(self.reference),
                                 contact_travel=.0024)
        q = np.array(OPEN)
        shapes = []
        for amount in (.8, 0., 1., 0.):
            # Bend both joints while keeping the opposition on the same pads.
            hand = long_hand(0, np.radians([65.-30.*amount, 35.+50.*amount, 8.+28.*amount]))
            aim_finger(hand, HUMAN[3], hand[8]-[0., 0., .008])
            sample = observed(hand)
            for _ in range(24):
                q = mapping.step(hand, sample, q, .05, measured=q)
            gaps = distances(mapping.model, mapping.model.forward(q, False))[0]
            self.assertLessEqual(gaps[0], 0.)
            self.assertTrue(np.all(gaps[1:] > 0.))
            shapes.append(q[2:4])
        relaxed, bent, returned = shapes[1:]
        self.assertGreater(bent[0]-relaxed[0], np.radians(35.))
        self.assertGreater(bent[1], relaxed[1])
        np.testing.assert_allclose(returned, relaxed, atol=.02)

    def test_depth_disagreement_cannot_latch_or_override_visible_slit(self):
        mapping = ContinuousHand(self.model, OPEN, self.reference, observed(self.reference))
        hand = opposition((0,))
        hand[8, 1] += .012
        sample = observed(hand)
        sample.update(primary_image_landmarks_px=hand[:, 1:]*750.,
                      image_landmarks_px=hand[:, 1:]*750.,
                      primary_surface_depths_m=[.75]*21, surface_depths_m=[.75]*21)
        sample["surface_depths_m"][8] += .024

        stamp = 0.

        def target(gap, slit=False):
            nonlocal stamp
            stamp += .055
            data = sample["rgbd_fingers"]
            data["gaps_m"][0] = gap
            data["visible_slit"] = [slit, False, False]
            return mapping._inputs(hand, sample, stamp)[1][0]

        self.assertGreater(target(.004), 0.)
        target(0.)
        self.assertEqual(target(0.), 0.)
        self.assertEqual(target(.004), 0.)
        self.assertGreaterEqual(target(.001, slit=True), .001)
        self.assertEqual(target(0.), 0.)
        for _ in range(7):
            settled = target(.004)
        self.assertAlmostEqual(settled, .004)

    def test_measured_slit_releases_contact_even_with_closed_mesh_and_rotated_wrist(self):
        def observation(hand, gap=None):
            mesh = surface_observation(hand)["distal_surface_gaps_m"]
            aperture = mesh.copy()
            if gap is not None:
                aperture[0] = gap
            return dict(distal_surface_gaps_m=mesh, rgbd_fingers=dict(
                points=hand, gaps_m=aperture, traceable=[True]*3))

        mapping = ContinuousHand(self.model, OPEN, self.reference, observation(self.reference),
                                 contact_travel=.0024)
        hand = opposition((0,))
        hand[4] = hand[8]+unit(hand[4]-hand[8])*.007
        q = np.array(OPEN)
        for _ in range(20):
            q = mapping.step(hand, observation(hand, 0.), q, .05, measured=q)
        gap = lambda x: distances(mapping.model, mapping.model.forward(x, False))[0][0]
        self.assertLessEqual(gap(q), 0.)
        turned = hand @ np.array([[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]]) + [.02, -.03, .05]
        q = mapping.step(turned, observation(turned, .001), q, .05, measured=q)
        self.assertGreater(gap(q), 0.)
        # Release without selecting any one of several occluded fingers.
        hidden = dict(rgbd_fingers=dict(points=turned, traceable=[False]*3,
                                         gaps_m=[None]*3, bounds_m=[[.04, None]]*3),
                      distal_surface_gaps_m=[.04]*3)
        start = q.copy()
        for _ in range(8):
            q = mapping.step(turned, hidden, q, .05, measured=q)
            self.assertTrue(np.all(abs(q-OPEN) <= abs(start-OPEN)+1.e-10))
        self.assertGreater(gap(q), gap(start))

    def test_opposed_depth_projections_neither_invent_nor_break_contact(self):
        hand = opposition((2,))
        mapping = ContinuousHand(self.model, OPEN, self.reference, observed(self.reference),
                                 contact_travel=.0024)
        inconsistent = observed(hand)
        colour = hand.copy()
        colour[4] = hand[16]+2.*(hand[16]-hand[4])
        inconsistent["rgbd_fingers"].update(points=colour, visible_slit=[False]*3)
        inconsistent["rgbd_fingers"]["gaps_m"][2] = .009
        q = np.array(OPEN)
        for obs, touching in [(inconsistent, False), (observed(hand), True), (inconsistent, True)]:
            for _ in range(25):
                q = mapping.step(hand.tolist(), obs, q, .05, measured=q)
            gap = distances(mapping.model, mapping.model.forward(q, False))[0][2]
            self.assertEqual(gap <= 0., touching)
        inconsistent["rgbd_fingers"]["visible_slit"][2] = True
        q = mapping.step(hand, inconsistent, q, .05, measured=q)
        self.assertGreater(distances(mapping.model, mapping.model.forward(q, False))[0][2], 0.)

    def test_distant_depth_changes_do_not_pull_open_fingers(self):
        # The palm and bones move rigidly. Only the colour endpoints and
        # measured skin distances vary, as in an open hand crossing the camera.
        ref = observed(self.reference)
        mapping = ContinuousHand(self.model, OPEN, self.reference, ref)
        q = np.array(OPEN)
        rotation = np.array([[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]])
        moved = self.reference @ rotation + [.03, .12, -.01]
        for sign in (1., -1., 1.):
            image = moved.copy()
            image[8::4, 1] += .003*sign
            sample = observed(image, ref["distal_surface_gaps_m"]-.01*sign)
            for _ in range(4):
                q = mapping.step(moved, sample, q, .05, measured=q)
            np.testing.assert_allclose(q, OPEN, atol=.001)

    def test_thumb_crosses_open_palm_before_it_is_hidden(self):
        mapping = ContinuousHand(self.model, OPEN, self.reference, observed(self.reference))
        tucked = self.reference.copy()
        aim_finger(tucked, HUMAN[3], [.035, .006, .073])
        outside = closed_hand([.075, -.012, .072])
        q = np.array(OPEN)
        for _ in range(25):
            q = mapping.step(tucked, observed(tucked), q, .05, measured=q)
        bones, pads = mapping.model.forward(q, False)[:2]
        self.assertTrue(np.all((pads[:-1]-bones[:-1, 0]) @ mapping.robot_axes[2] > 0.))
        # Occlusion makes the final thumb estimates look identical. The
        # preceding entry and actual release distinguish the two closures.
        for inside in (True, False):
            for _ in range(45):
                q = mapping.step(outside, observed(outside, [0., .002, .018]), q, .05, measured=q)
            bones, pads = mapping.model.forward(q, False)[:2]
            side = (bones[:-1, 1]-pads[-1]) @ mapping.robot_axes[0]
            self.assertTrue(np.all(side > 0.) if inside else np.all(side < 0.))
            self.assertTrue(np.all((pads[:-1]-bones[:-1, 0]) @ mapping.robot_axes[2] < 0.))
            for _ in range(35):
                q = mapping.step(self.reference, observed(self.reference), q, .05, measured=q)

    def test_contact_follows_the_same_pair_through_a_label_exchange(self):
        hand = opposition((1,))
        swap = np.arange(21)
        swap[6:9], swap[10:13] = np.arange(10, 13), np.arange(6, 9)
        mapping = ContinuousHand(self.model, OPEN, self.reference, observed(self.reference),
                                 contact_travel=.0024)

        def frame(primary, colour):
            sample = observed(primary)
            sample["rgbd_fingers"] = observed(colour)["rgbd_fingers"]
            sample.update(primary_image_landmarks_px=primary[:, 1:]*750.,
                          image_landmarks_px=colour[:, 1:]*750.,
                          primary_surface_depths_m=[.75]*21, surface_depths_m=[.75]*21)
            return sample

        q = np.array(OPEN)
        for primary, colour, count in [(hand, hand, 25), (hand[swap], hand, 1),
                                        (hand[swap], hand[swap], 14)]:
            sample = frame(primary, colour)
            for _ in range(count):
                q = mapping.step(primary, sample, q, .05, measured=q)
            gaps = distances(mapping.model, mapping.model.forward(q, False))[0]
            self.assertLessEqual(gaps[1], 0.)
            self.assertTrue(np.all(gaps[[0, 2]] > 0.))
        # A real release followed by a different pinch must allow a new owner.
        for shape in (self.reference, opposition((0,))):
            sample = frame(shape, shape)
            for _ in range(25):
                q = mapping.step(shape, sample, q, .05, measured=q)
        gaps = distances(mapping.model, mapping.model.forward(q, False))[0]
        self.assertLessEqual(gaps[0], 0.)
        self.assertGreater(gaps[1], 0.)

    def test_lost_colour_track_needs_depth_and_releases_on_a_slit(self):
        hand = opposition((2,))
        colour = self.reference.copy()
        colour[:5] = hand[:5]
        sample = observed(hand)
        sample.update(primary_image_landmarks_px=hand[:, 1:]*750.,
                      image_landmarks_px=colour[:, 1:]*750.,
                      primary_surface_depths_m=[.75]*21, surface_depths_m=[.75]*21)
        data = sample["rgbd_fingers"]
        data.update(points=colour, gaps_m=[None]*3, traceable=[False]*3,
                    bounds_m=[[.010, None]]*3, visible_slit=[False]*3)
        mapping = ContinuousHand(self.model, OPEN, self.reference, observed(self.reference),
                                 contact_travel=.0024)

        def move(q, n):
            for _ in range(n):
                q = mapping.step(hand, sample, q, .05, measured=q)
            gaps = distances(mapping.model, mapping.model.forward(q, False))[0]
            self.assertTrue(np.all(gaps[:2] > 0.))
            return q, gaps[2]

        sample["primary_surface_depths_m"][15] = None
        q, gap = move(np.array(OPEN), 20)
        self.assertGreater(gap, 0.)
        sample["primary_surface_depths_m"][15] = .75
        q, gap = move(q, 20)
        self.assertLessEqual(gap, 0.)
        sample["primary_surface_depths_m"][16] = None
        q, gap = move(q, 1)
        self.assertLessEqual(gap, 0.)
        q, gap = move(q, 10)
        self.assertGreater(gap, 0.)
        sample["primary_surface_depths_m"][16] = .75
        q, gap = move(q, 15)
        self.assertLessEqual(gap, 0.)
        data.update(gaps_m=[None, None, .001], traceable=[False, False, True],
                    bounds_m=[[.010, None], [.010, None], [.001, .001]],
                    visible_slit=[False, False, True])
        q, gap = move(q, 2)
        self.assertGreater(gap, 0.)

    def test_outer_fist_disagreement_is_bounded_and_opening_wins(self):
        reference = observed(self.reference)
        hand = closed_hand([.075, -.012, .072])
        fist = observed(hand, [0., .002, .018])
        mapping = ContinuousHand(self.model, OPEN, self.reference, reference, contact_travel=.0024)
        q = np.array(OPEN)
        for _ in range(32):
            q = mapping.step(hand, fist, q, .05, measured=q)
        self.assertEqual(mapping.held, "outside")
        # Only the primary reconstruction momentarily straightens the hand.
        q = mapping.step(self.reference, fist, q, .05, measured=q)
        self.assertIsNotNone(mapping.grasp)
        for _ in range(6):
            q = mapping.step(self.reference, fist, q, .05, measured=q)
        self.assertIsNone(mapping.grasp)
        for _ in range(30):
            q = mapping.step(hand, fist, q, .05, measured=q)
        mapping.step(self.reference, reference, q, .05, measured=q)
        self.assertIsNone(mapping.grasp)

    def test_tiny_positive_rate_cannot_double_catch_up_speed(self):
        # Replacement waypoint with 0.08 rad of tracking lag.
        def duration(rate):
            return segment_duration(np.array([.08]), rate, np.array([.1]),
                                    np.zeros(1), rate, np.array([4.]), .01)
        self.assertAlmostEqual(duration(0.), duration(1.e-7), places=6)

    def test_one_overlapping_patch_cannot_close_two_fingers(self):
        hand = opposition((1,))
        sample = observed(hand)
        xy = hand[:, 1:]*750. + [260., 150.]
        swapped = xy.copy()
        swapped[6:9], swapped[10:13] = xy[10:13], xy[6:9]
        sample.update(primary_image_landmarks_px=xy, image_landmarks_px=swapped,
                      primary_surface_depths_m=[.75]*21, surface_depths_m=[.75]*21)
        sample["rgbd_fingers"].update(traceable=[False]*3, visible_slit=[False]*3,
                                      gaps_m=[None]*3, bounds_m=[[0., None]]*3)
        mapping = ContinuousHand(self.model, OPEN, self.reference, observed(self.reference),
                                 contact_travel=.0024)
        q = np.array(OPEN)
        for _ in range(30):
            q = mapping.step(hand, sample, q, .05, measured=q)
        gaps = distances(mapping.model, mapping.model.forward(q, False))[0]
        self.assertLessEqual(gaps[1], 0.)
        self.assertTrue(np.all(gaps[[0, 2]] > 0.))

        # A clear slit ends the inferred contact even if the skeletal
        # projections have not moved yet.
        sample["rgbd_fingers"].update(traceable=[False, True, False], visible_slit=[False, True, False],
                                      gaps_m=[None, .003, None],
                                      bounds_m=[[0., None], [.003, .003], [0., None]])
        q = mapping.step(hand, sample, q, .05, measured=q)
        self.assertGreater(distances(mapping.model, mapping.model.forward(q, False))[0][1], 0.)

    def test_collapsed_thumb_projection_needs_depth_support(self):
        # The second tracker jumps off the thumb and its fitted last bone
        # collapses. Confirm the named pair from the remaining depth rays.
        hand = opposition((0,))
        hand[4] = hand[8]+unit(hand[4]-hand[8])*.004
        projected = hand.copy()
        projected[4] = projected[3]+unit(projected[4]-projected[3])*.003
        image = projected[:, 1:]*900.
        image[4] += [100., 0.]
        sample = observed(hand)
        sample.update(primary_image_landmarks_px=hand[:, 1:]*900., image_landmarks_px=image,
                      primary_surface_depths_m=[.7]*21, surface_depths_m=[.7]*21)
        sample["rgbd_fingers"].update(points=projected, traceable=[False]*3, visible_slit=[False]*3,
                                       gaps_m=[None]*3, bounds_m=[[0., None]]*3)
        for z, touching in ((.7, True), (.76, False)):
            sample["primary_surface_depths_m"][8] = z
            mapper = ContinuousHand(self.model, OPEN, self.reference, observed(self.reference),
                                    contact_travel=.0024)
            q = np.array(OPEN)
            for _ in range(21):
                q = mapper.step(hand, sample, q, .05, measured=q)
            gaps = distances(mapper.model, mapper.model.forward(q, False))[0]
            self.assertEqual(gaps[0] <= 0., touching)
            self.assertTrue(np.all(gaps[1:] > 0.))

    def test_inside_thumb_stays_in_place_until_fingers_begin_to_open(self):
        ref = observed(self.reference)
        hand = closed_hand([.035, .006, .073])
        fist = observed(hand, [0.]*3)
        mapper = ContinuousHand(self.model, OPEN, self.reference, ref, contact_travel=.0024)
        q = np.array(OPEN)
        for _ in range(45):
            q = mapper.step(hand, fist, q, .05, measured=q)
        bones, pad = mapper.model.forward(q, False)[:2]
        self.assertGreater(np.min((bones[:-1, 1]-pad[-1]) @ mapper.robot_axes[0]), 0.)
        self.assertTrue(np.all((pad[:-1]-bones[:-1, 0]) @ mapper.robot_axes[2] < 0.))
        for _ in range(3):
            prev = q
            q = mapper.step(self.reference, ref, q, .05, measured=q)
        np.testing.assert_allclose(q[-4:], prev[-4:])
        self.assertLess(q[:12].reshape(3, 4)[:, 1:].sum(), prev[:12].reshape(3, 4)[:, 1:].sum())
        for _ in range(20):
            q = mapper.step(self.reference, ref, q, .05, measured=q)
        self.assertLess(np.linalg.norm(q[-4:]-OPEN[-4:]), np.linalg.norm(prev[-4:]-OPEN[-4:]))

    def test_outer_fist_frees_a_pinching_digit_while_other_fingers_move(self):
        mapper = ContinuousHand(self.model, OPEN, self.reference, observed(self.reference),
                                contact_travel=.0024)
        pinch = opposition((0,))
        q = np.array(OPEN)
        for _ in range(25):
            q = mapper.step(pinch, observed(pinch), q, .05, measured=q)
        self.assertLessEqual(distances(mapper.model, mapper.model.forward(q, False))[0][0], 0.)
        hand = closed_hand([.075, -.012, .072])
        fist = observed(hand, [0., .002, .018])
        # The thumb is still in the index finger's path after tracking resumes.
        first = mapper.step(hand, fist, q, .05, measured=q, restart=True)
        np.testing.assert_allclose(first[:4], q[:4])
        self.assertGreater(first[5], q[5])
        self.assertGreater(distances(mapper.model, mapper.model.forward(first, False))[0][0], 0.)
        q = first
        for _ in range(24):
            q = mapper.step(hand, fist, q, .05, measured=q)
        self.assertTrue((q[:12].reshape(3, 4)[:, 1:].sum(axis=1) > np.pi).all())

    def test_outer_thumb_waits_for_feedback_even_beside_the_whole_row(self):
        mapper = ContinuousHand(self.model, OPEN, self.reference, observed(self.reference))
        # The long fingers can curl with the thumb still extended.
        extended = closed_hand([.04, -.07, .08])
        q = np.array(OPEN)
        for _ in range(16):
            q = mapper.step(extended, observed(extended, [.02, .04, .05]), q, .06, measured=q)
        bones, pads = mapper.model.forward(q, False)[:2]
        self.assertLess((pads[-1]-bones[0, 0]) @ mapper.robot_axes[1], -mapper.radii[0])
        self.assertTrue(np.all((pads[:-1]-bones[:-1, 0]) @ mapper.robot_axes[2] < 0.))
        mapper = ContinuousHand(self.model, OPEN, self.reference, observed(self.reference))
        # At the start of an outer fist, the observed thumb can be entirely
        # beyond the finger roots, with the skin estimates already touching.
        hand = closed_hand([.075, -.048, .072])
        sample = observed(hand, [0., .02, .035])
        q = np.array(OPEN)
        frozen = q.copy()
        for _ in range(7):
            q = mapper.step(hand, sample, q, .06, measured=frozen)
            bones, pads = mapper.model.forward(q, False)[:2]
            self.assertLess((pads[-1]-bones[0, 0]) @ mapper.robot_axes[1], -mapper.radii[0])
        # The contact must become possible after the finger clears the path.
        for _ in range(18):
            q = mapper.step(hand, sample, q, .06, measured=q)
        gap = distances(mapper.model, mapper.model.forward(q, False))[1]
        self.assertLess(abs(gap[0]), .001)

    def test_positive_gap_does_not_wind_up_when_the_servo_lags(self):
        def observation(points, gap=None):
            data = surface_observation(points)
            apertures = data["distal_surface_gaps_m"].copy()
            if gap is not None:
                apertures[2] = gap
            data["rgbd_fingers"] = dict(points=points, gaps_m=apertures, traceable=[True]*3)
            return data

        mapper = ContinuousHand(self.model, OPEN, self.reference, observation(self.reference),
                                contact_travel=.0024)
        hand = opposition((2,))
        q = np.array(OPEN)
        for _ in range(25):
            q = mapper.step(hand, observation(hand, .0027), q, .05, measured=q)
        # Hold the larger measured aperture while the reference approaches.
        # Previously the stored correction drove the commanded surfaces through
        # one another even though every measurement requested a positive gap.
        delayed = q.copy()
        for _ in range(12):
            q = mapper.step(hand, observation(hand, .00115), q, .05, measured=delayed)
            pad_gap = distances(mapper.model, mapper.model.forward(q, False))[0][2]
            self.assertGreater(pad_gap, 0.)

    def test_shared_curl_without_selecting_an_occluded_partner(self):
        ref = dict(self.open_observation, rgbd_fingers=dict(
            points=self.reference, gaps_m=self.open_observation["distal_surface_gaps_m"],
            traceable=[True]*3))
        mapper = ContinuousHand(self.model, OPEN, self.reference, ref)
        hand = self.reference.copy()
        for k in range(3):
            hand[HUMAN[k]] = long_hand(k, [1., 1.25, 1.])[HUMAN[k]]
        hidden = dict(rgbd_fingers=dict(points=hand, traceable=[False]*3, gaps_m=[None]*3,
                                        bounds_m=[[0., None]]*3),
                      distal_surface_gaps_m=[0.]*3, surface_depths_m=[.75]*21)
        q = np.array(OPEN)
        # Opposing measurements cannot initiate a shared motion.
        np.testing.assert_array_equal(mapper.step(self.reference, hidden, q, .05), q)
        for _ in range(25):
            q = mapper.step(hand, hidden, q, .05)
        self.assertTrue((q[:12].reshape(3, 4)[:, 1:].sum(axis=1) > np.pi/2).all())
        np.testing.assert_allclose(q[-4:], OPEN[-4:])
        self.assertTrue((distances(mapper.model, mapper.model.forward(q, False))[0] > 0.).all())

    def test_occluded_outer_thumb_needs_consistent_centres(self):
        reference = dict(self.open_observation, rgbd_fingers=dict(
            points=self.reference, gaps_m=self.open_observation["distal_surface_gaps_m"],
            traceable=[True]*3))
        hand = self.reference.copy()
        for k in range(3):
            hand[HUMAN[k]] = long_hand(k, [1.1, 1.4, 1.3])[HUMAN[k]]
        aim_finger(hand, HUMAN[3], [.075, -.012, .072])
        hidden = dict(rgbd_fingers=dict(points=hand, traceable=[False]*3, gaps_m=[None]*3,
                                        bounds_m=[[0., None]]*3),
                      distal_surface_gaps_m=[0., .002, .018], surface_depths_m=[.7]*21)
        mapper = ContinuousHand(self.model, OPEN, self.reference, reference)
        # Keep the same long fingers but disagree about the thumb.
        other = hand.copy()
        other[HUMAN[3]] = self.reference[HUMAN[3]]
        for points in (other, hand):
            q = np.array(OPEN)
            for step in range(25):
                q = mapper.step(points, hidden, q, .05, measured=q, restart=step == 0)
            caps, backs = distances(mapper.model, mapper.model.forward(q, False))
            self.assertTrue((caps > 0.).all())
            if points is other:
                np.testing.assert_allclose(q[-4:], OPEN[-4:])
            else:
                self.assertLess(abs(backs.min()), .001)

    def test_rgbd_articulation_invariant_to_wrist_rotation(self):
        def packet(hand):
            mesh = surface_observation(hand)
            return dict(mesh, rgbd_fingers=dict(points=hand, gaps_m=mesh["distal_surface_gaps_m"],
                                                traceable=[True]*3))

        left, right = [ContinuousHand(self.model, OPEN, self.reference, packet(self.reference))
                       for _ in range(2)]
        a = b = np.array(OPEN)
        for k, angle in enumerate(np.linspace(-np.pi/2, np.pi/2, 12)):
            x, y = np.cos(angle), np.sin(angle)
            turn = np.array([[x, 0., y], [0., 1., 0.], [-y, 0., x]])
            hand = opposition((k//4,))
            transformed = hand @ turn + [.04, -.03, .02]
            a = left.step(hand, packet(hand), a, .05, measured=a)
            b = right.step(transformed, packet(transformed), b, .05, measured=b)
            np.testing.assert_allclose(b, a, atol=1.e-5)

    def test_rotated_distal_cylinder_side_end_and_rim(self):
        # With the link rotated, the shaft is parallel to the palm X axis.
        frame = np.array([[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]])
        shaft = np.array([[0., 0., .020, 0., 0., 1., .012, .020]])
        samples = np.array([[.017, .020, 0.], [.045, .006, 0.], [.044, .015, 0.]])
        gap, normal = _cylinder_gap(samples, np.broadcast_to(frame, (3, 3, 3)), shaft)
        np.testing.assert_allclose(gap, [.008, .005, .005], atol=1.e-9)
        np.testing.assert_allclose(normal, [[0., 1., 0.], [1., 0., 0.], [.8, .6, 0.]], atol=1.e-9)

    def test_surface_derivatives_follow_the_controller_order(self):
        model = SurfaceModel.allegro(self.model.urdf, self.model.names[::-1],
                                     library=PROJECT / ".build/devel/lib/libfr3_arm_clearance.so")
        def solid_gap(fk):
            centres = fk[0][:, 2]+(fk[2] @ model.body_offsets[..., None])[..., 0]
            return _convex_gap(model.solids, centres, fk)

        q = .65*model.upper+.35*model.lower
        _, solid = solid_gap(model.forward(q))
        cap, shell, jc, js = distances(model, model.forward(q))
        _, reverse = _shell(model, model.forward(q), reverse=True)
        expected = self.model.kinematics(q[::-1])[0][:, 4]
        np.testing.assert_allclose(cap, np.linalg.norm(expected[-1]-expected[:-1], axis=1)
                                   -model.pad_radii[-1]-model.pad_radii[:-1], atol=1.e-9)
        def changes(fk):
            return np.array([*distances(model, fk), _shell(model, fk, reverse=True), solid_gap(fk)])

        for j, delta in enumerate(np.eye(model.n)*1.e-6):
            plus, minus = (model.forward(q+step, False) for step in (delta, -delta))
            expected = [jc[:, j], js[:, j], reverse[:, j], solid[:, j]]
            np.testing.assert_allclose((changes(plus)-changes(minus))/2.e-6, expected, atol=1.e-7)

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
